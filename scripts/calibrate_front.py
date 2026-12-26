#!/usr/bin/env python
"""
前面カメラ (D435) の校正。皿の面 (先端が豆の中心の高さにあるとき) の、土台の座標 (x, y) と、前面カメラの画素の対応 (ホモグラフィ) を求める。

    python scripts/calibrate_front.py --allow-motion

腕を、皿の上の 9 か所へ下ろし、各所で「先端を上げた画像」と「下げた画像」の差から、2 本の先端の下端の画素を見つける。
先端の位置は、関節の実測から求める (指令ではなく実測)。結果は data/front_homography.json に保存する。
"""

import argparse
import json

import cv2
import numpy as np

from tissue_pickup import config, sensors
from tissue_pickup.picking import wrist_grasp as wg
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import front_tips

PATH = config.DATA / "front_homography.json"
XS, YS = (0.15, 0.19, 0.23), (0.01, 0.045, 0.08)
UP_DZ = 0.03          # 「上げた」画像の高さ (下げた高さより何 m 上か)


def front(): 
    return sensors.fetch("d435", jpeg=True, max_age_s=5)["color"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-motion", action="store_true")
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip()))
    arm.set_gripper(arm.cfg.gripper_open)
    z = wg.bean_center_z()
    rows, rows_all = [], []
    for i, (x, y) in enumerate((x, y) for x in XS for y in YS):
        try:
            arm.move_tip(x, y, z + UP_DZ, 90.0, 0.0)
            up = front()
            arm.move_tip(x, y, z + 0.005, 90.0, 0.0)
            arm.move_tip(x, y, z, 90.0, 0.0)
            down = front()
            tip = kin.pose_of(arm.measured())
        except (arm_control.ArmError, kin.IKError) as e:
            print(f"[{i}] ({x},{y}) 届きません: {e}")
            continue
        cv2.imwrite(str(config.output_dir() / f"calfront_{i:02d}_up.png"), up)
        cv2.imwrite(str(config.output_dir() / f"calfront_{i:02d}_down.png"), down)
        tips = front_tips.detect(down, up)
        cv2.imwrite(str(config.output_dir() / f"calfront_{i:02d}.png"), front_tips.draw(down, tips))
        rows_all.append({"tip": [tip["x"], tip["y"], tip["z"]]})
        print(f"[{i}] 手先 x={tip['x']:.4f} y={tip['y']:.4f} z={tip['z']:.4f} → 先端 {[(round(a), round(b)) for a, b in tips]}")
        if len(tips) == 2:
            rows.append({"tip": [tip["x"], tip["y"], tip["z"]], "px": [list(t) for t in tips]})
    arm.move_tip(0.20, 0.06, 0.05, 90.0, 0.0)
    (config.DATA / "front_cal_tips.json").write_text(json.dumps(rows_all))
    if len(rows) < 5:
        raise SystemExit(f"❌ 先端を 2 本見つけられた点が少なすぎます ({len(rows)} / 9)")
    # 2 本の先端の中点を、手先の (x, y) の真下の点とみなして、ホモグラフィを求める
    src = np.array([[r["px"][0][0] + r["px"][1][0], r["px"][0][1] + r["px"][1][1]] for r in rows], np.float32) / 2
    dst = np.array([[r["tip"][0], r["tip"][1]] for r in rows], np.float32)
    H, inl = cv2.findHomography(src, dst, 0)
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - dst, axis=1) * 1000
    print(f"\n残差 [mm] 平均 {err.mean():.1f} / 最大 {err.max():.1f} ({len(rows)} 点)")
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(json.dumps({"H": H.tolist(), "z": z, "rows": rows, "residual_mm": err.tolist()}, indent=1))
    print("保存:", PATH)


if __name__ == "__main__":
    main()
