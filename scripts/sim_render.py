#!/usr/bin/env python
"""
sim_render.py — 基準画像と同じ姿勢で、シミュレーターの手首カメラの画像を描き、実機の画像と並べる (段階 D)。

    mise exec -- pixi run python scripts/sim_render.py [--dir output/sim_ref/empty] [--out tmp/sim_vs_real.png]

左が実機、右がシミュレーター。手 (カメラに固定で、どの姿勢でも同じ画素) は、実機の画像から、貼り付ける。
"""

import argparse
import glob
import json

import cv2
import mujoco
import numpy as np

from tissue_pickup import config
from tissue_pickup.sim import model as sim
from tissue_pickup.sim import scene


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(config.output_dir() / "sim_ref" / "ref2"))
    ap.add_argument("--out", default="tmp/sim_vs_real.png")
    ap.add_argument("--names", nargs="*", default=["search", "high", "left", "right_plate"])
    args = ap.parse_args()
    all_items = {jp.split("/")[-1][:-5]: (json.load(open(jp))["q"], cv2.imread(jp[:-5] + ".png")) for jp in sorted(glob.glob(f"{args.dir}/*.json"))}
    hand = scene.hand_mask()
    m = scene.build()
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, scene.IMG_H, scene.IMG_W)
    from tissue_pickup.sim.robot import SimRobot
    robot = SimRobot(beans=[])           # 前面カメラの描画 (ピンセットを含む) に使う
    rows = []
    for n in args.names:
        q, real = all_items[n]
        sim.set_joints(m, d, {k: v for k, v in q.items() if k != "gripper"})
        r.update_scene(d, camera="wrist")
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        img[hand] = real[hand]
        cols = [cv2.resize(real, (320, 240)), cv2.resize(img, (320, 240))]
        fr = cv2.imread(f"{args.dir}/{n}_front.png")
        if fr is not None:
            sim.set_joints(robot.model, robot.data, {k: v for k, v in q.items() if k != "gripper"})
            robot.gripper = q.get("gripper", 51.0)
            cols += [cv2.resize(fr, (320, 240)), cv2.resize(robot.render_front(), (320, 240))]
        pair = np.hstack(cols)
        cv2.putText(pair, n, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        rows.append(pair)
    cv2.imwrite(args.out, np.vstack(rows))
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
