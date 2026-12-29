#!/usr/bin/env python
"""
sim_check_fk.py — 段階 A: MuJoCo の手先位置が、kinematics.py の順運動学と一致するかを確かめる (実機は動かさない)。

    mise exec -- pixi run python scripts/sim_check_fk.py [-n 2000]

可動範囲の中でランダムな関節角を作り、両者の手先の位置 [mm] と向き [度] の差を出す。
"""

import argparse

import mujoco
import numpy as np

from tissue_pickup.robot import kinematics as kin
from tissue_pickup.sim import model as sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    m = sim.load()
    d = mujoco.MjData(m)
    print(f"読み込み: 関節 {m.njnt} / 物体 {m.nbody} / 手先 {kin.TIP_LINK}")
    rng = np.random.default_rng(args.seed)
    pos_err, ang_err = [], []
    for _ in range(args.n):
        q = {k: float(rng.uniform(*kin.LIMITS[k])) for k in sim.ARM_JOINTS[:5]}
        sim.set_joints(m, d, q)
        T_mj, T_kin = sim.tip_pose(m, d), kin.fk(q)
        pos_err.append(np.linalg.norm(T_mj[:3, 3] - T_kin[:3, 3]) * 1000)
        R = T_mj[:3, :3].T @ T_kin[:3, :3]
        ang_err.append(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    for name, e, unit in (("位置", pos_err, "mm"), ("向き", ang_err, "度")):
        e = np.array(e)
        print(f"{name}の差: 平均 {e.mean():.4f} / 最大 {e.max():.4f} / 95% {np.percentile(e, 95):.4f} {unit}")


if __name__ == "__main__":
    main()
