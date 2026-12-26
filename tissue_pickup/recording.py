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

import json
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
        self.root = Path(root) if root else config.output_dir() / "episodes"
        self.name: str | None = None
        self.actions: list = []
        self.events: list = []
        self.status: dict = {}
        self._threads: list[threading.Thread] = []

    # ---- 開始と終了
    def start(self, label: str = "ep", **meta) -> str | None:
        if not self.enabled:
            return None
        self.name = f"{label}_{datetime.now():%Y%m%d_%H%M%S}"
        self.actions, self.events, self.meta = [], [], dict(meta)
        self.t0 = time.time()
        targets = {"host": config.sensor_addr("battery"), **{c: config.sensor_addr(c) for c in CAMERAS}}
        self.status = {k: _request(a, f"rec_start:{self.name}".encode()) for k, a in targets.items()}
        bad = [k for k, v in self.status.items() if not (v and v.get("ok"))]
        if bad:
            print(f"⚠️ 記録を開始できません: {bad} (Pi を更新して、センサー配信とホストを起動し直してください)", flush=True)
        self.arm.action_log = self.actions
        return self.name

    def event(self, name: str, **info) -> None:
        if self.name is not None:
            self.events.append({"t": time.time(), "name": name, **info})

    def finish(self, success: bool, **meta) -> Path | None:
        if self.name is None:
            return None
        self.arm.action_log = None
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

    def _pull(self, name: str) -> None:
        host = f"pi@{config.remote_ip()}"
        r = subprocess.run(["scp", "-rq", "-o", "BatchMode=yes", f"{host}:recordings/{name}", str(self.root)], capture_output=True)
        if r.returncode == 0:
            subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"rm -rf ~/recordings/{name}"], capture_output=True)
        else:
            print(f"⚠️ {name} の Pi からのコピーに失敗: {r.stderr.decode()[:120]}", flush=True)

    def discard(self) -> None:
        """記録を止めて、保存しない (Pi 側の分も消す)。"""
        if self.name is None:
            return
        self.arm.action_log = None
        for k, addr in {"host": config.sensor_addr("battery"), **{c: config.sensor_addr(c) for c in CAMERAS}}.items():
            _request(addr, b"rec_stop")
        host = f"pi@{config.remote_ip()}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"rm -rf ~/recordings/{self.name}"], capture_output=True)
        self.name = None

    def wait(self) -> None:
        """バックグラウンドのコピーが終わるのを待つ (終了前に呼ぶ)。"""
        for t in self._threads:
            t.join(timeout=300)
