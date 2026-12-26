#!/usr/bin/env python
"""
手首カメラ (Gemini) の幾何の校正。皿の上の、動かない大豆 1 粒を、いろいろな姿勢で撮り、カメラの傾きなどを求める。

    python scripts/calibrate_wrist.py --allow-motion --pixel 331 105

--pixel は、いまの腕の位置で、目標の大豆が写る画素。腕は、床から 3〜6cm の高さを、数 cm 動くだけ (掴まない)。
"""

import argparse
import json

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.picking import wrist_grasp as wg
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import beans, wrist
from tissue_pickup.vision import wrist_geometry as geo

# 開始位置 (x, y) からの相対 [m] と、手先の z。z は、大豆の中心 (約 -0.029) より 3〜6cm 上
POSES = [(0, 0, 0.029), (0, 0.010, 0.029), (0, -0.010, 0.029), (0.010, 0, 0.029), (-0.010, 0, 0.029),
         (0, 0, 0.015), (0, 0.010, 0.015), (0.010, 0, 0.015), (-0.010, 0, 0.015),
         (0, 0, 0.003), (0, 0.008, 0.003), (-0.008, 0, 0.003)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("--pixel", nargs=2, type=float, required=True, metavar=("U", "V"))
    ap.add_argument("--tip", nargs=2, type=float, metavar=("U", "V"),
                    help="ピンセットの先端 (開いた 2 本の先端の中点) の画素。省略時は、保存済みの値。カメラやピンセットが動いたときは、画像で測って指定する")
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip()))
    start = kin.pose_of(dict(zip(kin.ARM_JOINTS, arm._start())))
    arm.set_gripper(arm.cfg.gripper_open)
    obs, rows = [], []
    K = 2.2            # 腕を 1mm 動かしたときの、画像の動き [画素] (今日の実測。横も前後も、どの高さでもほぼ同じ)
    base_tip, base_px, last_z = None, tuple(args.pixel), None
    for i, (dx, dy, z) in enumerate(POSES):
        arm.move_tip(start["x"] + dx, start["y"] + dy, z, 90.0, start["roll"])
        frames = [wrist.frame(arm.robot) for _ in range(3)]
        color = frames[-1]["color"]
        tip = kin.pose_of(arm.measured())
        if last_z is None or abs(z - last_z) > 1e-6:      # 新しい高さの最初の姿勢。下ろすと、大豆は画像の下へ約 15 画素動く
            pred = (base_px[0], base_px[1] + (0 if last_z is None else 15))
            base_tip = None
        else:
            pred = (base_px[0] + K * (tip["y"] - base_tip["y"]) * 1000, base_px[1] + K * (tip["x"] - base_tip["x"]) * 1000)
        b = beans.local_bean(color, pred, radius=26.0, diam_px=18.0)
        if b is None:
            print(f"[{i}] 大豆が見つかりません (予測 {pred[0]:.0f},{pred[1]:.0f})")
            continue
        if base_tip is None:
            base_tip, base_px, last_z = tip, (b.x, b.y), z
        obs.append((np.array([tip["x"], tip["y"], tip["z"]]), (b.x, b.y)))
        rows.append({"tip": [tip["x"], tip["y"], tip["z"]], "pixel": [b.x, b.y], "diameter_px": b.diameter_px})
        cv2.imwrite(str(config.output_dir() / f"calib_{i:02d}.png"), beans.draw(color, [b], b))
        print(f"[{i}] 手先 x={tip['x']:.4f} y={tip['y']:.4f} z={tip['z']:.4f} → 大豆 ({b.x:.1f},{b.y:.1f})px (予測 {pred[0]:.0f},{pred[1]:.0f}) 直径 {b.diameter_px:.0f}")
    bean_z = config.FLOOR_Z + wg.SURFACE_H + wg.BEAN_R
    (config.DATA / "wrist_calibration_data.json").write_text(json.dumps(rows, indent=1))
    if len(obs) < 6:
        raise SystemExit("❌ 観測が足りません (6 以上)")
    base = geo.Geometry.load()
    if args.tip:
        base.tip_u, base.tip_v = args.tip
    print(f"先端の画素: ({base.tip_u:.1f}, {base.tip_v:.1f})")
    g, res, bean = geo.fit(obs, bean_z, base=base)
    print(f"\n結果: カメラの傾き {np.degrees(g.alpha):.1f}° / 回転 {np.degrees(g.beta):.1f}° / 先端の奥行き {g.zt * 100:.1f}cm / "
          f"大豆の位置 x={bean[0]:.4f} y={bean[1]:.4f}")
    print(f"残差 (画素): 平均 {np.abs(res).mean():.1f} / 最大 {np.abs(res).max():.1f}")
    g.save()
    print(f"保存: {geo.PATH}")
    arm.move_tip(start["x"], start["y"], 0.029, 90.0, start["roll"])


if __name__ == "__main__":
    main()
