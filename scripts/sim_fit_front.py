#!/usr/bin/env python
"""
sim_fit_front.py — 前面カメラ (D435) の位置と向きを、実機の前面画像の、皿の白い領域に、合わせる。皿の位置は、固定 (手首カメラから決めた assets/sim_scene.json)。

    mise exec -- pixi run python scripts/sim_fit_front.py [--dir output/sim_ref/ref2] [--save]

設計値 (scene.FRONT) からの小さな差 (位置 ±3 cm、向き ±8°) を、探す。--save で、assets/sim_scene.json の "front" へ保存する。
"""

import argparse
import glob
import json

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize

from tissue_pickup import config
from tissue_pickup.sim import scene

W, H = 320, 240


def white_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 75) & (hsv[..., 2] > 130)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    m[: int(bgr.shape[0] * 0.30)] = 0               # 上側 (壁・台) は、除く
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(config.output_dir() / "sim_ref" / "ref2"))
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    im = cv2.imread(f"{args.dir}/search_front.png")
    real = cv2.resize(white_mask(im), (W, H), interpolation=cv2.INTER_AREA) > 0
    design = dict(scene.FRONT)

    def front_of(p):
        dx, dy, dz, dyaw, dpitch = p
        x, y, z = design["pos"]
        return {**design, "pos": (x + dx, y + dy, z + dz), "yaw": design["yaw"] + dyaw, "pitch": design["pitch"] + dpitch}

    def render(p):
        m = scene.build(front=front_of(p))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, H, W)
        r.update_scene(d, camera="front")
        r.enable_segmentation_rendering()
        seg = r.render()[..., 0]
        r.close()
        ids = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("plate_")]
        s = np.isin(seg, ids)
        s[: int(H * 0.30)] = False
        return s

    def iou(p):
        s = render(p)
        return (s & real).sum() / max((s | real).sum(), 1)

    x0 = np.zeros(5)
    print(f"設計値の、皿の白い領域の重なり (IoU): {iou(x0):.3f}")
    bounds = [(-0.03, 0.03), (-0.03, 0.03), (-0.03, 0.03), (-8, 8), (-8, 8)]
    res = minimize(lambda p: 1 - iou(p), x0, method="Powell", bounds=bounds, options={"maxfev": 400, "xtol": 1e-3, "ftol": 1e-4})
    dx, dy, dz, dyaw, dp = res.x
    print(f"調整後: IoU {1 - res.fun:.3f} / 位置の差 x {dx * 1000:+.0f} y {dy * 1000:+.0f} z {dz * 1000:+.0f} mm / 向きの差 yaw {dyaw:+.1f}° pitch {dp:+.1f}°")
    cv2.imwrite("tmp/front_fit_real.png", cv2.resize(im, (480, 360)))
    for name, p in (("design", x0), ("fit", res.x)):
        m = scene.build(front=front_of(p))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 360, 480)
        r.update_scene(d, camera="front")
        cv2.imwrite(f"tmp/front_fit_{name}.png", cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        r.close()
    if args.save:
        f = front_of(res.x)
        d = json.loads(scene.SCENE_PATH.read_text())
        d["front"] = {"pos": [round(v, 4) for v in f["pos"]], "yaw": round(f["yaw"], 2), "pitch": round(f["pitch"], 2)}
        scene.SCENE_PATH.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        print(f"保存: {scene.SCENE_PATH}")


if __name__ == "__main__":
    main()
