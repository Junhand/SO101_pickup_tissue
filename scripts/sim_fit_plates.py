#!/usr/bin/env python
"""
sim_fit_plates.py — 皿の位置・大きさを、手首カメラの基準画像 (豆なし) から推定する (実測はしない。皿の大きさは、違っていてよい)。

    mise exec -- pixi run python scripts/sim_fit_plates.py [--dir output/sim_ref/empty]

1. 画像から、白い領域 (皿) を取る。手 (カメラに固定で、どの姿勢でも同じ画素) は、除く。
2. 白い領域を、皿の天面の平面へ逆射影し、世界の (x, y) の点にして、3 つの塊 (左の丸皿、右の楕円の皿、奥のレースの皿) に分け、楕円を当てる (初期値)。
3. MuJoCo で、同じ姿勢の画像を描き、白い領域の重なり (IoU) が最大になるように、皿のパラメータを調整する。
結果は assets/sim_scene.json に保存する (tissue_pickup/sim/scene.py が読む)。
"""

import argparse
import glob
import json

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize

from tissue_pickup import config
from tissue_pickup.picking import wrist_grasp as wg
from tissue_pickup.sim import model as sim
from tissue_pickup.sim import scene
from tissue_pickup.vision.wrist_mark import WristMarker

W, H = 160, 120          # 比較は、縮小した画像で行う (速い)


def white_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 1] < 55) & (hsv[..., 2] > 150)).astype(np.uint8)


def load(d: str):
    items = []
    for jp in sorted(glob.glob(f"{d}/*.json")):
        png = jp[:-5] + ".png"
        q = json.load(open(jp))["q"]
        items.append((q, cv2.imread(png)))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(config.output_dir() / "sim_ref" / "empty"))
    ap.add_argument("--iters", type=int, default=300)
    args = ap.parse_args()
    items = load(args.dir)
    # 手: どの姿勢でも同じ画素 → 画素ごとの時間方向のばらつきが小さい
    hand = scene.hand_mask()
    hand_s = cv2.resize(hand.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA).astype(bool)
    real = [cv2.resize(white_mask(im), (W, H), interpolation=cv2.INTER_AREA) > 0 for _, im in items]
    qs = [{k: v for k, v in q.items() if k != "gripper"} for q, _ in items]

    marker = WristMarker()
    top = config.FLOOR_Z + wg.SURFACE_H

    # ---- 初期値: 白い点を天面へ逆射影 (カメラの光線と、z = top の平面の交点)
    pts = []
    for q, im in items:
        m = white_mask(im).astype(bool) & ~hand
        ys, xs = np.nonzero(m)
        sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 4000), replace=False)
        T = sim_fk(q)
        for u, v in zip(xs[sel], ys[sel]):
            r = np.array([(u - marker.g.cx) / marker.g.f, (v - marker.g.cy) / marker.g.f, 1.0])
            d = T[:3, :3] @ marker.A_in_hand.T @ r
            c = T[:3, 3] + T[:3, :3] @ marker.cam_in_hand
            if d[2] < -1e-6:
                s = (top - c[2]) / d[2]
                p = c + s * d
                if 0.05 < p[0] < 0.45 and -0.35 < p[1] < 0.30:
                    pts.append(p[:2])
    pts = np.array(pts)
    k = 3
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, lab, cen = cv2.kmeans(pts.astype(np.float32), k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(-cen[:, 1])           # y の大きい順 = 左 (+y) から
    names = ["left", "lace", "right"]
    init = {}
    for n, ci in zip(("left", "lace", "right"), order):
        P = pts[lab[:, 0] == ci]
        (cx, cy), (w, h), ang = cv2.fitEllipse((P * 1000).astype(np.float32))
        init[n] = {"xy": [cx / 1000, cy / 1000], "ab": [max(w, h) / 2000, min(w, h) / 2000], "yaw": float(ang)}
        print(f"初期値 {n}: 中心 ({cx / 1000:.3f}, {cy / 1000:.3f}) 半軸 {init[n]['ab'][0]:.3f} x {init[n]['ab'][1]:.3f} 点数 {len(P)}")

    # ---- 調整: 白い領域の IoU を最大にする
    model_cache = {}

    def render_masks(params):
        plates = {}
        for i, n in enumerate(init):
            cx, cy, a, b, yaw = params[5 * i: 5 * i + 5]
            plates[n] = {"xy": (cx, cy), "ab": (abs(a) + 0.03, abs(b) + 0.03), "yaw": yaw}
        m = scene.build(plates=plates)
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, H, W)
        out = []
        for q in qs:
            sim.set_joints(m, d, q)
            r.update_scene(d, camera="wrist")
            r.enable_segmentation_rendering()
            seg = r.render()[..., 0]
            r.disable_segmentation_rendering()
            ids = [m.geom(f"plate_{n}").id for n in plates]
            out.append(np.isin(seg, ids))
        r.close()
        return out

    def loss(params):
        masks = render_masks(params)
        iou = []
        for s, r_ in zip(masks, real):
            ok = ~hand_s
            inter = (s & r_ & ok).sum()
            union = ((s | r_) & ok).sum()
            iou.append(inter / max(union, 1))
        return 1.0 - float(np.mean(iou))

    x0 = []
    for n in init:
        cx, cy = init[n]["xy"]
        a, b = init[n]["ab"]
        x0 += [cx, cy, a - 0.03, b - 0.03, init[n]["yaw"]]
    print(f"IoU (初期値): {1 - loss(x0):.3f}")
    res = minimize(loss, x0, method="Powell", options={"maxfev": args.iters * 15, "xtol": 1e-3, "ftol": 1e-4})
    print(f"IoU (調整後): {1 - res.fun:.3f}  (評価 {res.nfev} 回)")
    fit = {}
    for i, n in enumerate(init):
        cx, cy, a, b, yaw = res.x[5 * i: 5 * i + 5]
        fit[n] = {"xy": [round(float(cx), 4), round(float(cy), 4)], "ab": [round(abs(a) + 0.03, 4), round(abs(b) + 0.03, 4)], "yaw": round(float(yaw) % 180, 1)}
        print(f"{n}: 中心 ({cx:.3f}, {cy:.3f}) 半軸 {abs(a) + 0.03:.3f} x {abs(b) + 0.03:.3f} 向き {yaw % 180:.0f}度")
    scene.SCENE_PATH.write_text(json.dumps({"plates": fit}, indent=1, ensure_ascii=False))
    print(f"保存: {scene.SCENE_PATH}")


def sim_fk(q):
    from tissue_pickup.robot import kinematics as kin
    return kin.fk(q)


if __name__ == "__main__":
    main()
