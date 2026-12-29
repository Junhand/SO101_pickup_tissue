#!/usr/bin/env python
"""
reach_test.py — 台座 (LeKiwi) が、前に倒れずに、どこまで奥へ手を伸ばせるかを、段階的に確かめる。腕が動く。

    mise exec -- pixi run python scripts/reach_test.py --x 0.25 --allow-motion

1 回の実行で、1 段階だけ: 手先を、いまの高さのまま、指定した x まで、ゆっくり伸ばし、--hold 秒だけ保持して、手前の探す姿勢へ戻す。
そばで、台座が浮かないか、傾かないかを、見ておく。少しでも浮いたら、その段階は、使わない (1 つ前の値を上限にする)。
config の arm.x_range の上限は、この試験の間だけ、--x まで広げる (保存はしない)。倒れない上限が分かったら、config.json の arm.x_range を、自分で書き換える。
"""

import argparse
import time

from tissue_pickup import config
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.picking import wrist_grasp as wg

SAFE = (0.20, 0.06, 0.05)         # 手前の、探す姿勢


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, required=True, help="伸ばす先の、手先の x [m]")
    ap.add_argument("--y", type=float, default=0.04)
    ap.add_argument("--z", type=float, default=round(wg.bean_center_z() + 0.002, 3), help="手先の高さ [m]。既定は、豆を掴む高さ (豆の中心の約 2mm 上。床の近く)。傾くのは、腕を床の近くへ下げたとき")
    ap.add_argument("--hold", type=float, default=6.0)
    ap.add_argument("--allow-motion", action="store_true")
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    if args.x > 0.34:
        ap.error("x が大きすぎます (0.34 m まで)")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip()))
    arm.cfg.x_range = (arm.cfg.x_range[0], max(arm.cfg.x_range[1], args.x))      # この試験の間だけ
    v = arm.battery_v()
    print(f"電圧 {v} V。手先を x={args.x:.2f} m (y={args.y:.2f}, z={args.z:.3f}) へ、ゆっくり伸ばします。台座を見ていてください (異常があれば、estop)", flush=True)
    try:
        with arm.travel(tip_speed=0.05):
            arm.move_tip(SAFE[0], SAFE[1], SAFE[2], wg.PITCH, 0.0)
            arm.move_tip(args.x, args.y, args.z, wg.PITCH, 0.0)
        p = kin.pose_of(arm.measured())
        print(f"到達: x={p['x']:.3f} y={p['y']:.3f} z={p['z']:.3f}。{args.hold:.0f} 秒、保持します...", flush=True)
        t0 = time.time()
        while time.time() - t0 < args.hold:
            arm._hold_gripper(0.5)
    finally:
        with arm.travel(tip_speed=0.05):
            arm.move_tip(SAFE[0], SAFE[1], SAFE[2], wg.PITCH, 0.0)
        print("手前の姿勢へ戻しました", flush=True)


if __name__ == "__main__":
    main()
