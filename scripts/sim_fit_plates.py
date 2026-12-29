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


def white_mask(bgr: np.ndarray, front: bool = False) -> np.ndarray:
    """白い領域 (皿)。皿の上の豆の穴は、閉じて埋める。前面カメラは、画像の上側 (壁・台) を除く。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < (75 if front else 55)) & (hsv[..., 2] > (130 if front else 150))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41 if front else 21,) * 2, np.uint8))
    if front:
        m[: int(bgr.shape[0] * 0.30)] = 0
    return m


def load(d: str):
    items = []
    for jp in sorted(glob.glob(f"{d}/*.json")):
        png = jp[:-5] + ".png"
        q = json.load(open(jp))["q"]
        items.append((q, cv2.imread(png)))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(config.output_dir() / "sim_ref" / "ref2"))
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--free-size", action="store_true", help="皿の大きさも合わせる (既定は、現実的な値で固定して、位置と向きだけ合わせる。自由にすると、皿がゆがむ)")
    ap.add_argument("--front-weight", type=float, default=0.0, help="前面カメラの皿の形の重み (0〜1)。前面カメラの位置は設計値なので、既定は 0 (手首カメラだけで合わせる)")
    args = ap.parse_args()
    items = load(args.dir)
    front_img = cv2.imread(f"{args.dir}/search_front.png")        # 前面カメラは固定なので、1 枚で足りる
    # 手: どの姿勢でも同じ画素 → 画素ごとの時間方向のばらつきが小さい
    hand = scene.hand_mask()
    hand_s = cv2.resize(hand.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA).astype(bool)
    real = [cv2.resize(white_mask(im), (W, H), interpolation=cv2.INTER_AREA) > 0 for _, im in items]
    qs = [{k: v for k, v in q.items() if k != "gripper"} for q, _ in items]
    real_front = None if front_img is None else cv2.resize(white_mask(front_img, True), (W, H), interpolation=cv2.INTER_AREA) > 0

    marker = WristMarker()
    top = config.FLOOR_Z + wg.SURFACE_H

    # ---- 初期値: 皿ごとの、おおよその位置 (実機の豆の位置 x 0.19〜0.22、y 0.03〜0.06 が、左の皿の上。右の皿は、右 (y 負))。
    # 画像から自動で分けようとすると、見えている部分の重心で、皿が入れ替わった。
    init = {"left": {"xy": [0.22, 0.04], "yaw": 0.0}, "lace": {"xy": [0.33, 0.12], "yaw": 100.0}, "right": {"xy": [0.24, -0.17], "yaw": 130.0}}

    # ---- 調整: 白い領域の IoU を最大にする
    model_cache = {}

    DESIGN = scene.FRONT

    # 皿の位置・大きさ・向きを合わせる。範囲を設ける (範囲がないと、前面カメラの画像に合わせて、巨大な皿を遠くへ置く)。
    # 大きさを固定する試みは、皿が遠くへ逃げたので、やめた (README)。
    SIZES = {"left": (0.105, 0.105), "lace": (0.09, 0.09), "right": (0.115, 0.085)}      # 半軸 (固定。--free-size で、初期値)
    NP = 5 if args.free_size else 3                                                    # 皿 1 枚あたりの変数の数
    RANGES = {"left": ((0.15, 0.30), (-0.03, 0.12)), "lace": ((0.24, 0.42), (0.03, 0.25)), "right": ((0.12, 0.34), (-0.26, -0.06))}

    def render_masks(params):
        plates = {}
        for i, n in enumerate(init):
            if args.free_size:
                cx, cy, a, b, yaw = params[NP * i: NP * i + NP]
            else:
                (cx, cy, yaw), (a, b) = params[NP * i: NP * i + NP], SIZES[n]
            plates[n] = {"xy": (cx, cy), "ab": (a, b), "yaw": yaw}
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
            ids = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("plate_")]
            out.append(np.isin(seg, ids))
        front = None
        if real_front is not None:
            sim.set_joints(m, d, qs[0])
            r.update_scene(d, camera="front")
            r.enable_segmentation_rendering()
            seg = r.render()[..., 0]
            r.disable_segmentation_rendering()
            front = np.isin(seg, [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("plate_")])
            front[: int(H * 0.30)] = False
        r.close()
        return out, front

    def loss(params):
        masks, front = render_masks(params)
        iou = []
        for s, r_ in zip(masks, real):
            ok = ~hand_s
            inter = (s & r_ & ok).sum()
            union = ((s | r_) & ok).sum()
            iou.append(inter / max(union, 1))
        if front is not None:                       # 前面カメラ (設計値で固定) の皿の形も、同じ重みで使う
            f_iou = (front & real_front).sum() / max((front | real_front).sum(), 1)
            wf = args.front_weight
            return 1.0 - (1 - wf) * float(np.mean(iou)) - wf * float(f_iou)
        return 1.0 - float(np.mean(iou))

    x0, bounds = [], []
    for n in init:
        (xlo, xhi), (ylo, yhi) = RANGES[n]
        cx, cy = init[n]["xy"]
        if args.free_size:
            x0 += [float(np.clip(cx, xlo, xhi)), float(np.clip(cy, ylo, yhi)), SIZES[n][0], SIZES[n][1], init[n]["yaw"]]
            bounds += [(xlo, xhi), (ylo, yhi), (0.04, 0.16), (0.04, 0.16), (None, None)]
        else:
            x0 += [float(np.clip(cx, xlo, xhi)), float(np.clip(cy, ylo, yhi)), init[n]["yaw"]]
            bounds += [(xlo, xhi), (ylo, yhi), (None, None)]
    print(f"IoU (初期値): {1 - loss(x0):.3f}")
    res = minimize(loss, x0, method="Powell", bounds=bounds, options={"maxfev": args.iters * 12, "xtol": 1e-3, "ftol": 1e-4})
    print(f"IoU (調整後): {1 - res.fun:.3f}  (評価 {res.nfev} 回)")
    fit = {}
    for i, n in enumerate(init):
        if args.free_size:
            cx, cy, a, b, yaw = res.x[NP * i: NP * i + NP]
        else:
            (cx, cy, yaw), (a, b) = res.x[NP * i: NP * i + NP], SIZES[n]
        fit[n] = {"xy": [round(float(cx), 4), round(float(cy), 4)], "ab": [round(float(a), 4), round(float(b), 4)], "yaw": round(float(yaw) % 180, 1)}
        print(f"{n}: 中心 ({cx:.3f}, {cy:.3f}) 半軸 {a:.3f} x {b:.3f} 向き {yaw % 180:.0f}度")
    scene.SCENE_PATH.write_text(json.dumps({"plates": fit}, indent=1, ensure_ascii=False))
    print(f"保存: {scene.SCENE_PATH}")


def sim_fk(q):
    from tissue_pickup.robot import kinematics as kin
    return kin.fk(q)


if __name__ == "__main__":
    main()
