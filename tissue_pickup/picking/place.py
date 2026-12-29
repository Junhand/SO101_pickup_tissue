"""
place.py — 掴んだ後を、ルールで行う: 持ち上げて、右の皿へ運び、放して、少し上げる (pick_beans と同じ動き)。
学習するのは、豆を掴む部分だけ。ここから先は、台本。
"""

from __future__ import annotations

import time

from tissue_pickup.picking import wrist_grasp as wg
from tissue_pickup.robot import kinematics as kin

DROP = (0.203, -0.16, 0.02)
SPOTS = [(0.0, 0.0), (-0.03, 0.0), (0.0, 0.03), (-0.03, 0.03), (-0.015, 0.015), (0.0, 0.05), (-0.03, 0.05), (-0.05, 0.02)]   # 前 (+x) と右 (-y) は届かない


def carry_and_release(arm, count: int = 0, drop: tuple = DROP) -> tuple[float, float]:
    """いまの手先から、右の皿の (count 番目のずらした) 位置へ運んで放す。放した (x, y) を返す。"""
    ox, oy = SPOTS[count % len(SPOTS)]
    dx, dy, dz = drop[0] + ox, drop[1] + oy, drop[2]
    p = kin.pose_of(arm.measured())
    with arm.travel():
        arm.move_tip(p["x"], p["y"], max(p["z"], 0.045), wg.PITCH, p["roll"])
        try:
            arm.move_tip(dx, dy, 0.056, wg.PITCH, 0.0)
        except kin.IKError:                                     # 届かなければ、基準の位置へ
            dx, dy = drop[0], drop[1]
            arm.move_tip(dx, dy, 0.056, wg.PITCH, 0.0)
        arm.move_tip(dx, dy, dz, wg.PITCH, 0.0)
    arm.set_gripper(arm.cfg.gripper_open)
    arm.sleep(0.3)
    with arm.travel():
        arm.move_tip(dx, dy, 0.043, wg.PITCH, 0.0)
    return dx, dy
