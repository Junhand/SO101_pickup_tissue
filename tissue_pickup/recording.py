"""
recording.py — 1 回の試行 (エピソード) を、学習用に記録する。

Pi 側 (pi/sensor_server.py のカメラ配信と、pi/lekiwi_host.py のホスト) が、それぞれ全フレームを時刻付きで保存し、
Mac 側は、腕への指令 (約 30Hz) と、区間の印 (イベント) と、結果 (成功・失敗) を保存する。終わったら、Pi の分を Mac へ
コピーして、Pi の分は消す (バックグラウンド)。時刻は、Mac と Pi の NTP が合っている前提。

    output/episodes/<名前>/
        gemini/NNNNNNN.jpg, index.csv     手首カメラ (連番、時刻)
        d435/NNNNNNN.jpg, index.csv       前面カメラ
        state.jsonl                       Pi の観測ごと: 関節の位置、負荷、電流
        actions.jsonl                     Mac の指令: 時刻、関節の指令 (arm_cmd)、グリッパーの指令
        events.jsonl                      区間の開始・終了の印
        meta.json                         結果 (success, reason など) と設定
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from tissue_pickup import config

CAMERAS = ("gemini", "d435")


def _request(addr: str, msg: bytes, timeout_ms: int = 2000) -> dict | None:
    import zmq

    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(addr)
        sock.send(msg)
        if not sock.poll(timeout_ms):
            return None
        return json.loads(sock.recv_multipart()[0])
    finally:
        sock.close()


class Episode:
    def __init__(self, arm, root: Path | None = None, enabled: bool = True, fetch: bool = True):
        self.arm, self.enabled, self.fetch = arm, enabled, fetch
        self._default_root = root is None
        self.root = Path(root) if root else config.output_dir() / "episodes"
        self.sim = bool(getattr(arm.robot, "sim", False))      # シミュレーター (tissue_pickup/sim/robot.py): Pi ではなく、SimRobot が記録する
        if self.sim and self._default_root:
            self.root = config.output_dir() / os.environ.get("SO101_SIM_ROOT", "sim_episodes")      # 集め直すときは、別のフォルダへ
        self.name: str | None = None
        self.actions: list = []
        self.events: list = []
        self.status: dict = {}
        self._threads: list[threading.Thread] = []
        if enabled and fetch and not self.sim:
            t = threading.Thread(target=self._recover_leftovers, daemon=True)      # 前回、コピーできなかった記録を、取り直す
            t.start()
            self._threads.append(t)

    # ---- 開始と終了
    def start(self, label: str = "ep", **meta) -> str | None:
        if not self.enabled:
            return None
        self.name = f"{label}_{datetime.now():%Y%m%d_%H%M%S}"
        self.actions, self.events, self.meta = [], [], dict(meta)
        self.t0 = self.arm.now()
        if self.sim:
            self.status = {"sim": {"ok": True}}
            self.arm.robot.start_recording()
            self.arm.action_log = self.actions
            return self.name
        targets = {"host": config.sensor_addr("battery"), **{c: config.sensor_addr(c) for c in CAMERAS}}
        self.status = {k: _request(a, f"rec_start:{self.name}".encode()) for k, a in targets.items()}
        bad = [k for k, v in self.status.items() if not (v and v.get("ok"))]
        if bad:
            print(f"⚠️ 記録を開始できません: {bad} (Pi を更新して、センサー配信とホストを起動し直してください)", flush=True)
        self.arm.action_log = self.actions
        return self.name

    def event(self, name: str, **info) -> None:
        if self.name is not None:
            self.events.append({"t": self.arm.now(), "name": name, **info})

    def finish(self, success: bool, **meta) -> Path | None:
        if self.name is None:
            return None
        self.arm.action_log = None
        if self.sim:
            return self._finish_sim(success, meta)
        stops = {"host": config.sensor_addr("battery"), **{c: config.sensor_addr(c) for c in CAMERAS}}
        counts = {k: _request(a, b"rec_stop") for k, a in stops.items()}
        d = self.root / self.name
        d.mkdir(parents=True, exist_ok=True)
        with (d / "actions.jsonl").open("w") as f:
            for t, q, g in self.actions:
                f.write(json.dumps({"t": t, "q": [round(float(v), 3) for v in q], "grip": round(float(g), 3)}) + "\n")
        with (d / "events.jsonl").open("w") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        info = {"name": self.name, "success": bool(success), "start": self.t0, "end": time.time(),
                "actions": len(self.actions), "pi_counts": counts, **self.meta, **meta}
        (d / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
        name, self.name = self.name, None
        if self.fetch:
            t = threading.Thread(target=self._pull, args=(name,), daemon=True)
            t.start()
            self._threads.append(t)
        return d

    def _finish_sim(self, success: bool, meta: dict) -> Path:
        """シミュレーターの記録を、実機と同じ形式で書く (手首カメラと前面カメラ。前面カメラの位置は、設計値)。"""
        rec = self.arm.robot.stop_recording()
        d = self.root / self.name
        if not success and not os.environ.get("SO101_SIM_KEEP_FAIL"):      # 失敗は、画像を残さない (容量。SO101_SIM_KEEP_FAIL=1 で残す)
            d.mkdir(parents=True, exist_ok=True)
            info = {"name": self.name, "success": False, "start": self.t0, "end": self.arm.now(), "actions": len(self.actions),
                    "frames": 0, "sim": True, **self.meta, **meta}
            (d / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
            self.name = None
            return d
        (d / "gemini").mkdir(parents=True, exist_ok=True)
        for i, jpg in enumerate(rec["frames"]):
            (d / "gemini" / f"{i:07d}.jpg").write_bytes(jpg)
        (d / "d435").mkdir(exist_ok=True)
        for i, jpg in enumerate(rec["front"]):
            (d / "d435" / f"{i:07d}.jpg").write_bytes(jpg)
        for cam in ("gemini", "d435"):
            with (d / cam / "index.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["seq", "time"])
                for i, t in enumerate(rec["t"]):
                    w.writerow([i, f"{t:.4f}"])
        with (d / "state.jsonl").open("w") as f:
            for t, o in zip(rec["t"], rec["states"]):
                f.write(json.dumps({"t": t, "pos": {k[4:-4]: round(v, 3) for k, v in o.items()}, "load": {}, "current": {}}) + "\n")
        with (d / "actions.jsonl").open("w") as f:
            for t, q, g in self.actions:
                f.write(json.dumps({"t": t, "q": [round(float(v), 3) for v in q], "grip": round(float(g), 3)}) + "\n")
        with (d / "events.jsonl").open("w") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        extra = {"sim": True, "pile": getattr(self.arm.robot, "pile_info", None)}
        gxy = self.arm.robot.last_grasp_xy
        if success and gxy is not None:
            extra["goal_xy"] = [round(gxy[0], 4), round(gxy[1], 4)]         # 真の豆の位置 (学習の目標)
        info = {"name": self.name, "success": bool(success), "start": self.t0, "end": self.arm.now(), "actions": len(self.actions),
                "frames": len(rec["frames"]), **self.meta, **extra, **meta}
        (d / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
        self.name = None
        return d

    RETRIES = 5                  # コピーのやり直しの上限 (間隔は 5, 10, 20, 40 秒)
    WAIT_S = 1800                # wait() が、コピーを待つ上限 [秒]

    def _remote_counts(self, host: str, name: str) -> tuple[int, int] | None:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host,
                            f"d=~/recordings/{name}; ls $d/gemini 2>/dev/null | grep -c jpg; ls $d/d435 2>/dev/null | grep -c jpg"],
                           capture_output=True, text=True)
        try:
            a, b = r.stdout.split()[:2]
            return int(a), int(b)
        except ValueError:
            return None

    def _pull(self, name: str) -> None:
        """Pi の記録を Mac へコピーする。rsync で、足りない分だけ取る。失敗したら、間を置いて、やり直す。
        Pi 側と、画像の枚数が一致したときだけ、Pi 側を消す (一致しなければ、残して、警告)。"""
        host = f"pi@{config.remote_ip()}"
        dst = self.root / name
        err = ""
        for attempt in range(self.RETRIES):
            if attempt:
                time.sleep(5 * 2 ** (attempt - 1))
            r = subprocess.run(["rsync", "-a", "--partial", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=8",
                                f"{host}:recordings/{name}/", f"{dst}/"], capture_output=True)
            if r.returncode != 0:
                err = r.stderr.decode()[:120]
                continue
            remote = self._remote_counts(host, name)
            local = tuple(len([f for f in (dst / c).glob("*.jpg")]) for c in CAMERAS)
            if remote is not None and remote == local and (dst / "state.jsonl").exists():
                subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"rm -rf ~/recordings/{name}"], capture_output=True)
                return
            err = f"画像の枚数が合いません (Pi {remote} / Mac {local})"
        print(f"⚠️ {name} の Pi からのコピーに失敗 ({self.RETRIES} 回): {err}。Pi 側は残してあります。次の収集の開始時に、取り直します", flush=True)

    def _recover_leftovers(self) -> None:
        """前回までに、コピーできなかった記録 (Pi に残っているもの) を、取り直す。"""
        host = f"pi@{config.remote_ip()}"
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, "ls ~/recordings"], capture_output=True, text=True)
        for name in r.stdout.split():
            if name != self.name:
                self._pull(name)

    def discard(self) -> None:
        """記録を止めて、保存しない (Pi 側の分も消す)。"""
        if self.name is None:
            return
        self.arm.action_log = None
        if self.sim:
            self.arm.robot.stop_recording()
            self.name = None
            return
        for k, addr in {"host": config.sensor_addr("battery"), **{c: config.sensor_addr(c) for c in CAMERAS}}.items():
            _request(addr, b"rec_stop")
        host = f"pi@{config.remote_ip()}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"rm -rf ~/recordings/{self.name}"], capture_output=True)
        self.name = None

    def wait(self) -> None:
        """バックグラウンドのコピーが終わるのを待つ (終了前に呼ぶ)。"""
        for t in self._threads:
            t.join(timeout=self.WAIT_S)
