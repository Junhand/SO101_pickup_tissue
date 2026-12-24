"""
safety.py — ロボット上部の LiDAR (T-mini Plus) で、腕の作業範囲に人や物が入ったら緊急停止する。

pick.py の動作中だけ、バックグラウンドで 5Hz ほどで LiDAR を見る。
    * 前方の扇形 (sector_deg) の stop_radius_m 以内に、2 回続けて点があれば data/STOP を作る (scripts/estop.py と同じ。
      腕は次の指令でその場に止まる。解除は python scripts/estop.py --off)
    * LiDAR からデータが 3 秒来なければ、安全を確認できないので同じく停止する
LiDAR は水平 1 面しか見ない。床の大豆や腕の先は見えず、足や体など LiDAR の高さにある物だけが対象。

config.json の "lidar":
    enabled        false にすると使わない (既定 true)
    yaw_deg        LiDAR の 0 度がロボットの正面から何度ずれているか (反時計回りが正)
    sector_deg     監視する扇形 [左端, 右端] (ロボット正面 = 0、左が正)。既定 [-70, 70]
    stop_radius_m  この距離以内に点があれば停止。既定 0.5
    min_range_m    これより近い点は車体として無視。既定 0.12
    ignore_deg     車体や支柱が写る角度の範囲のリスト。例 [[170, 190]]
"""

from __future__ import annotations

import threading
import time

import numpy as np

from tissue_pickup import config, sensors

STALE_S = 3.0
CONSECUTIVE = 2


def settings() -> dict:
    return {"enabled": True, "yaw_deg": 0.0, "sector_deg": [-70.0, 70.0], "stop_radius_m": 0.5,
            "min_range_m": 0.12, "ignore_deg": [], **config.load().get("lidar", {})}


def intrusion(angle_deg: np.ndarray, range_m: np.ndarray, cfg: dict) -> tuple[float, float] | None:
    """監視範囲に入っている最も近い点の (距離 m, ロボット正面からの角度 度)。無ければ None。"""
    ang = (np.asarray(angle_deg) - cfg["yaw_deg"] + 180.0) % 360.0 - 180.0
    rng = np.asarray(range_m)
    ok = (rng >= cfg["min_range_m"]) & (rng <= cfg["stop_radius_m"]) & (ang >= cfg["sector_deg"][0]) & (ang <= cfg["sector_deg"][1])
    for lo, hi in cfg["ignore_deg"]:
        ok &= ~((ang >= lo) & (ang <= hi))
    if not ok.any():
        return None
    i = int(np.argmin(np.where(ok, rng, np.inf)))
    return float(rng[i]), float(ang[i])


class LidarGuard:
    def __init__(self, stop_file=config.STOP_FILE):
        self.cfg, self.stop_file = settings(), stop_file
        self.thread: threading.Thread | None = None
        self.running = False
        self.tripped = ""

    def start(self) -> None:
        if not self.cfg["enabled"]:
            print("LiDAR の監視は無効です (config.json の lidar.enabled)")
            return
        scan = sensors.fetch("lidar")   # 動かす前に確認。届かなければ SensorError
        print(f"LiDAR 監視を開始: 前方 {self.cfg['sector_deg']} 度・{self.cfg['stop_radius_m']}m 以内 ({len(scan['range_m'])} 点/周)")
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False

    def trip(self, why: str) -> None:
        self.tripped = why
        self.stop_file.parent.mkdir(exist_ok=True)
        self.stop_file.touch()
        print(f"\n■ LiDAR: {why}。緊急停止しました (確認後 python scripts/estop.py --off)")

    def _loop(self) -> None:
        hits, last_ok = 0, time.time()
        while self.running:
            time.sleep(0.2)
            try:
                scan = sensors.fetch("lidar", timeout_ms=1000, max_age_s=STALE_S)
            except sensors.SensorError as e:
                if time.time() - last_ok > STALE_S and not self.stop_file.exists():
                    self.trip(f"LiDAR のデータが {STALE_S:.0f} 秒来ません ({str(e)[:60]})")
                continue
            last_ok = time.time()
            found = intrusion(scan["angle_deg"], scan["range_m"], self.cfg)
            hits = hits + 1 if found else 0
            if hits >= CONSECUTIVE and not self.stop_file.exists():
                self.trip(f"作業範囲に物があります ({found[0] * 100:.0f}cm, 正面から {found[1]:+.0f} 度)")
