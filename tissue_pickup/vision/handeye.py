"""
handeye.py — 固定カメラ (D435) の座標と腕の土台座標の対応を求めて使う。

モデル: 爪に挟んだティッシュの測定点 c_i (カメラ座標) と、関節角から計算した手先の姿勢 T_i (土台座標) について
    R @ c_i + t = p_i + R_i @ o
R, t = カメラ → 土台の変換、o = 手先から見たティッシュの位置 (一定・未知)。9 変数を同時に推定する。
o を決めるには、手先の向き (pitch / roll) が姿勢ごとに十分違う必要がある。
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.vision import camera

RESULT_PATH = config.DATA / "handeye.json"
REFERENCE_IR_PATH = config.DATA / "handeye_reference_ir.png"
OFFSET_PRIOR_M = 0.05     # ティッシュは手先から数 cm 以内という弱い事前知識
OUTLIER_M = 0.03
HOLDOUT_EVERY = 4         # 4 点ごとに 1 点は計算に使わず、確認に使う
MIN_SAMPLES = 8
PASS_RMS_M = 0.015        # 確認用の点の誤差がこれ以下なら合格 (目標は 0.01)
CHANGED_M = 0.03          # 静止時の深度よりこれ以上手前なら「現れた物」
HELD_ROI = config.CALIBRATION_ROI  # 腕が動く画像上の範囲 (x1, y1, x2, y2)。人や家具の変化を除く
HELD_MIN_SCORE = 0.15     # 「新しく現れた部分との重なり」の条件と併用するので低め
HELD_MIN_OVERLAP = 0.6    # 検出のうち、静止時より手前になった画素の割合の下限
HELD_PROMPTS = ("crumpled white paper", "white cloth", "crumpled tissue")  # 実機画像で比較して選んだ順
HELD_MAX_DEPTH_M = 1.5    # これより遠い画素は腕ではない (遠方の深度の揺れを除く)
HELD_NEAR_PX = 80         # 最大の変化領域 (腕) からこの画素以内の領域だけを使う
HELD_UPSCALE = 3          # 切り出しを拡大して渡す (拡大した方が検出スコアが高かった)
HELD_SIZE_M = (0.015, 0.16)


class CalibrationError(RuntimeError):
    pass


# ------------------------------------------------------------------ 推定
def _rodrigues(rvec: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))[0]


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """b ≈ R a + t となる回転と並進。"""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, cb - R @ ca


def _fit(cam: np.ndarray, tips: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.optimize import least_squares

    P, Rt = tips[:, :3, 3], tips[:, :3, :3]

    def residual(v):
        R, t, o = _rodrigues(v[:3]), v[3:6], v[6:]
        r = cam @ R.T + t - (P + Rt @ o)
        return np.concatenate([r.ravel(), o / OFFSET_PRIOR_M * 0.005])

    R0, t0 = _kabsch(cam, P)
    v0 = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), t0, np.zeros(3)])
    sol = least_squares(residual, v0, loss="soft_l1", f_scale=0.01)
    return _rodrigues(sol.x[:3]), sol.x[3:6], sol.x[6:]


def _errors(cam, tips, R, t, o) -> np.ndarray:
    return cam @ R.T + t - (tips[:, :3, 3] + tips[:, :3, :3] @ o)


def solve(cam_points, tip_poses) -> dict:
    """cam_points: (N,3) カメラ座標 [m]。tip_poses: (N,4,4) 手先の姿勢。戻り値は変換と誤差。"""
    cam, tips = np.asarray(cam_points, float), np.asarray(tip_poses, float)
    n = len(cam)
    if n < MIN_SAMPLES:
        raise CalibrationError(f"測定点が足りません ({n} 点。{MIN_SAMPLES} 点以上必要)")
    spread = np.linalg.svd(tips[:, :3, 3] - tips[:, :3, 3].mean(0), compute_uv=False) / np.sqrt(n)
    if spread[2] < 0.01:
        raise CalibrationError("手先の位置が平面や直線に偏っています。高さ・前後・左右を変えてください")
    keep = np.ones(n, bool)
    for _ in range(2):  # 外れ値 (誤検出) を除いて当て直す。除くのは全体の 1/4 まで
        R, t, o = _fit(cam[keep], tips[keep])
        err = np.linalg.norm(_errors(cam, tips, R, t, o), axis=1)
        bad = np.argsort(err)[::-1][: n // 4]
        new = np.ones(n, bool)
        new[[i for i in bad if err[i] > OUTLIER_M]] = False
        if np.array_equal(new, keep):
            break
        keep = new
    used = np.flatnonzero(keep)
    if len(used) < MIN_SAMPLES:
        raise CalibrationError(f"外れ値を除くと測定点が足りません ({len(used)} 点)")
    # 確認: 一部の点を使わずに推定し、その点で誤差を測る (全ての点が一度ずつ確認側になる)
    held = []
    for k in range(HOLDOUT_EVERY):
        test = used[k::HOLDOUT_EVERY]
        train = np.setdiff1d(used, test)
        r2, t2, o2 = _fit(cam[train], tips[train])
        held.append(_errors(cam[test], tips[test], r2, t2, o2))
    held = np.vstack(held)
    R, t, o = _fit(cam[used], tips[used])
    err = _errors(cam, tips, R, t, o)
    return {
        "R": R.tolist(), "t": t.tolist(), "offset": o.tolist(), "n": n, "used": len(used),
        "outliers": [int(i) for i in range(n) if not keep[i]],
        "fit_rms_m": float(np.sqrt(np.mean(np.sum(err[used] ** 2, axis=1)))),
        "holdout_rms_m": float(np.sqrt(np.mean(np.sum(held ** 2, axis=1)))),
        "holdout_max_m": float(np.linalg.norm(held, axis=1).max()),
        "holdout_rms_xyz_m": [float(v) for v in np.sqrt(np.mean(held ** 2, axis=0))],
        "residual_m": [round(float(v), 4) for v in np.linalg.norm(err, axis=1)],
    }


# ------------------------------------------------------------------ 利用
def save(result: dict, serial: str, reference_ir: np.ndarray) -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REFERENCE_IR_PATH), reference_ir)
    tmp = RESULT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({**result, "serial": serial, "time": time.strftime("%F %T")}, indent=1))
    tmp.replace(RESULT_PATH)


def load() -> dict:
    if not RESULT_PATH.exists():
        raise CalibrationError("カメラと腕の位置合わせがまだです (scripts/calibrate.py)")
    return json.loads(RESULT_PATH.read_text())


def camera_to_base(xyz, calib: dict | None = None) -> list[float]:
    calib = calib or load()
    return [round(float(v), 4) for v in np.array(calib["R"]) @ np.asarray(xyz, float) + np.array(calib["t"])]


def floor_point_camera(u: float, v: float, intr: dict, calib: dict, height_m: float | None = None) -> list[float] | None:
    """画素 (u, v) の視線が、床から height_m の高さの面と交わる点 (カメラ座標)。大豆のように小さく、
    自分の深度が信用できない物の位置に使う。位置合わせ前や視線が床に向かないときは None。"""
    height_m = config.TARGET["height_m"] / 2 if height_m is None else height_m
    R, t = np.array(calib["R"]), np.array(calib["t"])
    ray = np.array([(u - intr["ppx"]) / intr["fx"], (v - intr["ppy"]) / intr["fy"], 1.0])
    denom = float(R[2] @ ray)
    if abs(denom) < 1e-6:
        return None
    s = (config.FLOOR_Z + height_m - t[2]) / denom
    return None if s <= 0 else [float(c) for c in s * ray]


FLOOR_Z = config.FLOOR_Z           # 土台座標の床の高さ [m] (config.json に定規で測った値を書く)
ON_FLOOR_Z_MAX = round(FLOOR_Z + 0.06, 4)  # これより低ければ床の上の物 (背面の箱の中はもっと高い)
ON_FLOOR_X_MIN = 0.10              # 土台より前方


def on_floor(base_xyz) -> bool:
    return bool(base_xyz[2] < ON_FLOOR_Z_MAX and base_xyz[0] > ON_FLOOR_X_MIN)


def check_camera(ir: np.ndarray, serial: str, calib: dict | None = None) -> float:
    """カメラの個体違い/位置ずれを調べる。ずれ [px] を返し、大きければ失敗。"""
    calib = calib or load()
    if calib.get("serial") != serial:
        raise CalibrationError("位置合わせしたカメラと違う個体です")
    ref = cv2.imread(str(REFERENCE_IR_PATH), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise CalibrationError("基準画像がありません。位置合わせをやり直してください")
    window = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float32), ir.astype(np.float32), window)
    shift = float(np.hypot(dx, dy))
    if shift > camera.CAMERA_MOVE_PX:
        raise CalibrationError(f"カメラ(三脚)が動いた可能性があります ({shift:.1f}px)。位置合わせをやり直してください")
    return shift


# ------------------------------------------------------- 爪に挟んだ物の検出
def median_depth(frames: list[dict]) -> np.ndarray:
    stack = np.stack([f["depth"] for f in frames]).astype(np.float32)
    count = (stack > 0).sum(axis=0)
    stack[stack <= 0] = np.nan
    stack[:, count == 0] = 0
    med = np.nanmedian(stack, axis=0)
    med[count <= len(frames) // 2] = 0
    return med


def appeared_region(frames: list[dict], baseline: np.ndarray, roi: tuple = HELD_ROI):
    """静止時 (baseline) より手前に現れた画素のうち、腕とその近くのもの。
    戻り値: (bool 画像, 重ね合わせ画像, 切り出し範囲 (x1, y1, x2, y2))。何も現れていなければ LocalizeError。"""
    ir, intr = frames[-1]["ir"], frames[-1]
    depths = np.stack([f["depth"] for f in frames])
    now = median_depth(frames)
    changed = ((now > 0) & (now < HELD_MAX_DEPTH_M) & (baseline > 0)
               & (baseline - now > CHANGED_M)).astype(np.uint8)
    inside = np.zeros_like(changed)
    inside[roi[1]:roi[3], roi[0]:roi[2]] = 1
    changed &= inside
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 80]
    if not big:
        raise camera.LocalizeError("腕や物が写っていません (静止時との差がありません)")
    main = max(big, key=lambda i: stats[i, cv2.CC_STAT_AREA])   # 腕

    def gap(i):  # 腕の外接矩形との距離 [px]
        ax, ay, aw, ah = stats[main, :4]
        bx, by, bw, bh = stats[i, :4]
        return max(ax - (bx + bw), bx - (ax + aw), ay - (by + bh), by - (ay + ah), 0)

    changed = np.isin(labels, [i for i in big if gap(i) <= HELD_NEAR_PX])
    vis = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    vis[changed] = (vis[changed] * 0.6 + np.array([0, 80, 160]) * 0.4).astype(np.uint8)  # 静止時より手前の部分
    ys, xs = np.nonzero(changed)
    h, w = ir.shape
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    cw, ch = max(int(xs.max() - xs.min()) + 40, 200), max(int(ys.max() - ys.min()) + 40, 150)
    x1, y1 = int(np.clip(cx - cw // 2, 0, max(w - cw, 0))), int(np.clip(cy - ch // 2, 0, max(h - ch, 0)))
    box = (x1, y1, min(x1 + cw, w), min(y1 + ch, h))
    cv2.rectangle(vis, roi[:2], roi[2:], (128, 64, 0), 1)      # 腕の範囲 (HELD_ROI)
    cv2.rectangle(vis, box[:2], box[2:], (255, 128, 0), 1)     # 検出する範囲
    return changed, vis, box


def detect_held(predictor, frames: list[dict], baseline: np.ndarray, prompts: tuple = HELD_PROMPTS,
                roi: tuple = HELD_ROI):
    """静止時 (baseline) より手前に現れた領域の中からティッシュを検出する。
    戻り値: (結果 {"xyz","score","pixel",...}, 重ね合わせ画像)。見つからなければ camera.LocalizeError。"""
    from PIL import Image

    ir, intr = frames[-1]["ir"], frames[-1]
    depths = np.stack([f["depth"] for f in frames])
    changed, vis, (x1, y1, x2, y2) = appeared_region(frames, baseline, roi)
    crop = cv2.resize(ir[y1:y2, x1:x2], None, fx=HELD_UPSCALE, fy=HELD_UPSCALE, interpolation=cv2.INTER_CUBIC)
    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB))
    found = []  # (score, box [元画像の画素, 切り出し原点基準], mask [切り出し大] | None)
    for prompt in prompts:
        res = predictor.predict(image, text_prompt=prompt)
        masks = getattr(res, "masks", None)
        for k, (score, box) in enumerate(zip(res.scores, res.boxes)):
            mask = None
            if masks is not None and len(masks) > k and np.asarray(masks[k]).shape == crop.shape:
                mask = cv2.resize((np.asarray(masks[k]) > 0).astype(np.uint8), (x2 - x1, y2 - y1),
                                  interpolation=cv2.INTER_NEAREST) > 0
            found.append((float(score), [float(v) / HELD_UPSCALE for v in box], mask))
    candidates, rejected = [], []

    def reject(box, score, why):
        a, b = (int(box[0]) + x1, int(box[1]) + y1), (int(box[2]) + x1, int(box[3]) + y1)
        cv2.rectangle(vis, a, b, (0, 0, 255), 1)
        cv2.putText(vis, f"{len(rejected) + 1}:{float(score):.2f}", (a[0], max(a[1] - 3, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        rejected.append(f"#{len(rejected) + 1} score={float(score):.2f} {why}")

    for score, box, mask in sorted(found, key=lambda f: -f[0]):
        if score < HELD_MIN_SCORE:
            reject(box, score, f"スコアが低い (<{HELD_MIN_SCORE})")
            continue
        region = np.zeros(ir.shape, bool)
        if mask is not None:
            region[y1:y2, x1:x2] = mask
        else:
            region[int(box[1]) + y1:int(box[3]) + y1, int(box[0]) + x1:int(box[2]) + x1] = True
        area = int(region.sum())
        if area == 0 or (region & changed).sum() < HELD_MIN_OVERLAP * area:
            reject(box, score, f"静止時からあった物 (新しく現れた部分との重なりが {HELD_MIN_OVERLAP:.0%} 未満)")
            continue
        try:
            point = camera.point_from_region(depths, region & changed, intr)
        except camera.LocalizeError as e:
            reject(box, score, str(e))
            continue
        size = max(box[2] - box[0], box[3] - box[1]) * point["xyz"][2] / intr["fx"]
        if HELD_SIZE_M[0] <= size <= HELD_SIZE_M[1]:
            candidates.append({"score": round(float(score), 3), "size_m": round(float(size), 3),
                               "bbox": [int(box[0]) + x1, int(box[1]) + y1, int(box[2]) + x1, int(box[3]) + y1], **point})
        else:
            reject(box, score, f"大きさ {size * 100:.0f}cm が範囲外")
    if not candidates:
        error = camera.LocalizeError("爪に挟んだティッシュを検出できません: "
                                   + ("; ".join(rejected[:5]) if rejected else "検出が 0 件 (隠れている/小さすぎる/挟めていない)"))
        error.vis = vis
        raise error
    best = max(candidates, key=lambda c: c["score"])
    cv2.rectangle(vis, tuple(best["bbox"][:2]), tuple(best["bbox"][2:]), (0, 255, 0), 2)
    cv2.circle(vis, (int(best["pixel"][0]), int(best["pixel"][1])), 4, (0, 0, 255), -1)
    return best, vis
