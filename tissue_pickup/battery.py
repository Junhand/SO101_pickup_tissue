"""
battery.py — バッテリー電圧 (サーボの Present_Voltage) を Pi の pi/lekiwi_host.py から受け取る。

サーボはバッテリーの 12V を直接受けるので、その値がバッテリー電圧にほぼ等しい。
"""

from __future__ import annotations

import json
import time

from tissue_pickup import config

_cache = {"t": 0.0, "v": None}


def read(timeout_ms: int = 1000) -> float | None:
    """電圧 [V]。読めなければ None (Pi のホストが古い、通信断など)。"""
    import zmq

    addr = config.sensor_addr("battery")
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(addr)
        sock.send(b"get")
        if not sock.poll(timeout_ms):
            return None
        head = json.loads(sock.recv())
    finally:
        sock.close()
    if not head.get("ok") or time.time() - head["time"] > 10.0:
        return None
    return float(head["voltage_v"])


def cached(max_age_s: float = 5.0) -> float | None:
    """read() を max_age_s 秒だけ使い回す (動作中に毎回通信しないため。失敗も同じ間隔で再試行)。"""
    now = time.time()
    if now - _cache["t"] >= max_age_s:
        _cache["t"], _cache["v"] = now, read()
    return _cache["v"]


def servo_status(timeout_ms: int = 1000) -> dict | None:
    """Pi のホストが配信する全情報 (電圧、温度、負荷、電流)。読めなければ None。load/current は約 10Hz、単位はサーボの生の値。"""
    import zmq

    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(config.sensor_addr("battery"))
        sock.send(b"get")
        if not sock.poll(timeout_ms):
            return None
        return json.loads(sock.recv())
    finally:
        sock.close()
