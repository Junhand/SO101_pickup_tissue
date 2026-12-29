#!/usr/bin/env python
"""
sim_ref_images.py — 手首カメラの基準画像を、決めた姿勢で撮る (段階 D: シミュレーターの画像との比較用)。腕が動く。

    mise exec -- pixi run python scripts/sim_ref_images.py --allow-motion

姿勢ごとに、手首カメラのカラー画像 (PNG)、前面カメラ (D435) の画像 (<名前>_front.png)、関節角・手先の位置 (JSON) を output/sim_ref/ に保存する。
左の皿に、豆を置いた状態 (孤立した豆 1〜数粒) と、豆のない状態で、2 回撮ると、比べやすい (--tag で名前を変える)。
"""

import argparse
import json
import time

import cv2

from tissue_pickup import config
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup import sensors
from tissue_pickup.vision import wrist

POSES = {
    "search": (0.20, 0.06, 0.05),
    "high": (0.20, 0.06, 0.08),
    "left": (0.20, 0.10, 0.05),
    "front": (0.24, 0.06, 0.05),
    "above": (0.2175, 0.0365, 0.041),
    "low": (0.2175, 0.0365, 0.028),
    "right_plate": (0.203, -0.14, 0.056),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("--tag", default="beans", help="保存先の名前 (output/sim_ref/<tag>/)")
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip()))
    out = config.output_dir() / "sim_ref" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    arm.go_ready()
    for name, (x, y, z) in POSES.items():
        try:
            with arm.travel():
                arm.move_tip(x, y, z, 90.0, 0.0)
        except (arm_control.ArmError, kin.IKError) as e:
            print(f"{name}: 動かせません ({e})")
            continue
        time.sleep(0.6)
        f = wrist.frame(arm.robot)
        if f is None:
            print(f"{name}: 画像が取れません")
            continue
        q = arm.measured()
        try:        # 前面カメラ (D435)。動いていなければ、手首だけ
            cv2.imwrite(str(out / f"{name}_front.png"), sensors.fetch("d435", timeout_ms=3000, jpeg=True)["color"])
        except sensors.SensorError as e:
            print(f"  {name}: 前面カメラの画像が取れません ({e})")
        cv2.imwrite(str(out / f"{name}.png"), f["color"])   # wrist.frame は BGR
        (out / f"{name}.json").write_text(json.dumps({"q": q, "tip": kin.pose_of(q), "target": [x, y, z]}, indent=1))
        print(f"{name}: 保存 (手先 x={kin.pose_of(q)['x']:.3f} y={kin.pose_of(q)['y']:.3f} z={kin.pose_of(q)['z']:.3f})", flush=True)
    with arm.travel():
        arm.move_tip(0.20, 0.06, 0.05, 90.0, 0.0)
    print(f"保存先: {out}")


if __name__ == "__main__":
    main()
