"""
pi/lekiwi_host.py — lerobot の lekiwi_host に、バッテリー電圧の配信 (ZMQ REP :5603) を足して起動する。

電圧はサーボ (STS3215) の Present_Voltage (単位 0.1V) を読む。サーボはバッテリーの 12V を直接受けるので、
バッテリー電圧とほぼ同じ (配線の電圧降下分だけ低い)。ホストが腕のモーターのシリアルポートを使っているため、
別プロセスからは読めない。そこでホストの観測の読み取りに合わせて、約 2 秒に 1 回だけ読む。
"""

from __future__ import annotations

import json
import threading
import time

import zmq

PORT = 5603
READ_EVERY_S = 2.0

_latest = {"ok": False, "error": "no data yet"}


def _serve() -> None:
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(f"tcp://*:{PORT}")
    while True:
        sock.recv()
        sock.send(json.dumps(_latest).encode())


def main() -> None:
    from lerobot.robots.lekiwi import lekiwi, lekiwi_host

    original = lekiwi.LeKiwi.get_observation
    state = {"last": 0.0}

    def get_observation(self):
        obs = original(self)
        now = time.time()
        if now - state["last"] >= READ_EVERY_S:
            state["last"] = now
            try:
                raw = self.bus.read("Present_Voltage", "arm_shoulder_pan", normalize=False, num_retry=2)
                _latest.update(ok=True, voltage_v=float(raw) / 10.0, time=now)
                _latest.pop("error", None)
            except Exception as e:  # noqa: BLE001 — 読めなくても腕の制御は止めない
                _latest.update(ok=False, error=str(e)[:120])
        return obs

    lekiwi.LeKiwi.get_observation = get_observation
    threading.Thread(target=_serve, daemon=True).start()
    lekiwi_host.main()


if __name__ == "__main__":
    main()
