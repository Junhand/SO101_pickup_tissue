"""
wrist.py — アームに付けた Gemini 305 のカラー画像 (Pi の pi/sensor_server.py gemini)。
届かないときは、lekiwi_host の "wrist" カメラ (あれば) に切り替える。
"""

from __future__ import annotations

import numpy as np

from tissue_pickup import sensors


def frame(robot=None, depth: bool = False) -> dict | None:
    """{"color": BGR, "depth": [m] または None, "source": "gemini"|"lekiwi"}。どちらも無ければ None。
    depth=False (既定) は、カラーだけを JPEG で受け取る (速い)。深度が要るときだけ True。"""
    if getattr(robot, "sim", False):      # シミュレーターの腕 (tissue_pickup/sim/robot.py): MuJoCo で描いた画像
        return {"color": robot.render_wrist(), "depth": None, "source": "sim"}
    try:
        f = sensors.fetch("gemini", timeout_ms=1500, jpeg=not depth)
        depth = None
        if "depth" in f and f.get("depth_scale"):
            depth = f["depth"].astype(np.float32) * f["depth_scale"]
        return {"color": f["color"], "depth": depth, "source": "gemini"}
    except sensors.SensorError as e:
        if robot is None:
            return None
        obs = robot.get_observation()
        if "wrist" in obs:
            return {"color": obs["wrist"], "depth": None, "source": "lekiwi"}
        print(f"  ⚠️ 手首カメラの画像がありません: {e}")
        return None


def image(robot=None) -> np.ndarray | None:
    f = frame(robot)
    return None if f is None else f["color"]
