"""
sensors.py — Pi の pi/sensor_server.py (D435 / Gemini 360 / LiDAR) から最新データを受け取る。
"""

from __future__ import annotations

import json
import time

import numpy as np

from tissue_pickup import config


class SensorError(RuntimeError):
    pass


def fetch(name: str, addr: str | None = None, timeout_ms: int = 2000, max_age_s: float = 1.0) -> dict:
    """name: "d435" | "gemini" | "lidar"。ヘッダの項目に、各配列を名前で加えた辞書を返す。古いデータは失敗にする。"""
    import zmq

    addr = addr or config.sensor_addr(name)
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(addr)
        sock.send(b"get")
        if not sock.poll(timeout_ms):
            raise SensorError(f"{name} の配信から応答がありません ({addr})。Pi で pi/run_sensors.sh は起動していますか")
        parts = sock.recv_multipart()
    finally:
        sock.close()
    head = json.loads(parts[0])
    if not head.get("ok"):
        raise SensorError(f"{name} は未準備です: {head.get('error')}")
    age = time.time() - head["time"]   # Mac と Pi の時計が NTP で合っている前提
    if abs(age) > max_age_s:
        raise SensorError(f"{name} のデータが古い/時刻がずれています ({age:+.1f}s)。センサー停止か Pi の時計を確認")
    arrays = {s["name"]: np.frombuffer(buf, np.dtype(s["dtype"])).reshape(s["shape"]).copy()
              for s, buf in zip(head["streams"], parts[1:])}
    return {**head, **arrays}
