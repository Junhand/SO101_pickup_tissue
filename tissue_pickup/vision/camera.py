"""
camera.py — Pi の D435 (ロボット前面) の画像を受け取り、SAM3.1 で大豆を検出して 3D 座標を求める。

座標はカメラ座標系 [m]: x=右, y=下, z=前方。
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np

from tissue_pickup import config, sensors

PROMPTS = tuple(config.TARGET["prompts"])
MIN_SCORE = 0.3          # 床の切り出し + 実寸チェックと併用する前提の下限
ROI = config.DETECT_ROI      # 大豆を置く床の範囲 (x1, y1, x2, y2)。ここだけを切り出して検出する
SIZE_RANGE_M = tuple(config.TARGET["size_m"])  # 実寸 (bbox の長辺) がこの範囲外の候補は除外 (ごみ・床の模様など)
DETECT_TRIES = 3             # 候補が無いとき、別のフレームで検出し直す回数
N_DEPTH_FRAMES = 10
Z_RANGE = (0.12, 2.0)    # [m]  D435 を床の近くに付けるので、近距離 (640x480 で約 0.1m から測れる) も使う
MIN_VALID_PIXELS = 30
MIN_MASK_PIXELS = 6       # 大豆は小さいので、深度の有効画素の下限とは別に、検出の最小画素数を持つ
MAX_FRAME_AGE_S = 1.0
CAMERA_MOVE_PX = 4.0     # 基準 IR 画像からのずれがこれを超えたら三脚が動いたとみなす


class LocalizeError(RuntimeError):
    pass


# ------------------------------------------------------------------ frames
def fetch_frame(addr: str | None = None, timeout_ms: int = 2000) -> dict:
    """最新の IR 画像 (uint8)、カラー (BGR)、深度 [m] を取得する。古いフレームは失敗にする。"""
    try:
        f = sensors.fetch("d435", addr, timeout_ms, MAX_FRAME_AGE_S)
    except sensors.SensorError as e:
        raise LocalizeError(str(e)) from None
    f["depth"] = f["depth"].astype(np.float32) * f["depth_scale"]
    return f


def fetch_frames(n: int, addr: str | None = None, timeout_s: float = 6.0) -> list[dict]:
    """互いに異なる n フレームを集める。"""
    frames: dict[int, dict] = {}
    t_end = time.time() + timeout_s
    while len(frames) < n:
        if time.time() > t_end:
            raise LocalizeError(f"新しいフレームが {n} 枚集まりません ({len(frames)} 枚)")
        f = fetch_frame(addr)
        frames[f["seq"]] = f
        time.sleep(0.04)
    return list(frames.values())


def deproject(u: float, v: float, z: float, intr: dict) -> list[float]:
    """画素 (u, v) と深度 z [m] をカメラ座標に変換 (D435 の深度ストリームは歪み補正済みのピンホール)。"""
    return [(u - intr["ppx"]) / intr["fx"] * z, (v - intr["ppy"]) / intr["fy"] * z, z]


def point_from_region(depths: np.ndarray, region: np.ndarray, intr: dict, min_pixels: int = MIN_VALID_PIXELS) -> dict:
    """region (bool, HxW) 内の複数フレーム深度の中央値と重心から 3D 点を求める。depths: (N, H, W) [m]。"""
    stack = np.where((depths > Z_RANGE[0]) & (depths < Z_RANGE[1]), depths, np.nan)[:, region]  # (N, P)
    if stack.size == 0:
        raise LocalizeError("検出領域が空です")
    valid_ratio = float(np.mean(~np.isnan(stack)))
    values = stack[~np.isnan(stack)]
    if valid_ratio < 0.5 or values.size < min_pixels:
        raise LocalizeError(f"有効な深度が不足 (有効率 {valid_ratio:.0%}, {values.size} 画素)")
    z = float(np.median(values))
    spread = float(np.percentile(values, 75) - np.percentile(values, 25))
    if spread > 0.08:
        raise LocalizeError(f"検出領域の深度がばらつきすぎ ({spread * 100:.1f}cm)。背景が混ざっている可能性")
    vs, us = np.nonzero(region)
    u, v = float(us.mean()), float(vs.mean())
    return {"xyz": [round(c, 4) for c in deproject(u, v, z, intr)], "pixel": [round(u, 1), round(v, 1)],
            "depth_valid_ratio": round(valid_ratio, 2), "depth_iqr_m": round(spread, 4)}


def to_rgb(image: np.ndarray):
    from PIL import Image

    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB))


# ------------------------------------------------------------ detection
def detect_candidates(predictor, image: np.ndarray, depths: np.ndarray, intr: dict,
                      roi: tuple[int, int, int, int], floor_point=None) -> tuple[list[dict], list[str]]:
    """roi を切り出して全プロンプトで検出し、位置と実寸が妥当な候補を返す (座標は元画像の画素)。
    image: カラー (BGR) か IR (GRAY)。D435 のカラーは深度の画素に合わせてある。
    floor_point(u, v) -> カメラ座標 | None: 大豆は小さく深度が取れないことが多いので、
    深度が使えないときは「画素の視線と床の交点」で位置を出す (位置合わせ後だけ)。"""
    rx1, ry1, rx2, ry2 = roi
    crop = to_rgb(image[ry1:ry2, rx1:rx2])
    candidates, rejected = [], []
    for prompt in PROMPTS:
        res = predictor.predict(crop, text_prompt=prompt)
        for k, (score, box) in enumerate(zip(res.scores, res.boxes)):
            if float(score) < MIN_SCORE:
                continue
            x1, y1 = max(int(box[0]), 0) + rx1, max(int(box[1]), 0) + ry1
            x2, y2 = min(int(box[2]) + rx1, rx2), min(int(box[3]) + ry1, ry2)
            region = np.zeros(image.shape[:2], bool)
            masks = getattr(res, "masks", None)
            if masks is not None and len(masks) > k and np.asarray(masks[k]).shape == (ry2 - ry1, rx2 - rx1):
                region[ry1:ry2, rx1:rx2] = np.asarray(masks[k]) > 0
            if region.sum() < MIN_MASK_PIXELS:   # マスクが使えなければ bbox 全体 (小さい物なので縮めない)
                region = np.zeros(image.shape[:2], bool)
                region[y1:y2, x1:x2] = True
            if region.sum() < MIN_MASK_PIXELS:
                rejected.append(f"score={float(score):.2f}: 小さすぎる検出")
                continue
            try:
                point = point_from_region(depths, region, intr, min_pixels=min(MIN_VALID_PIXELS, int(region.sum() // 2)))
                point["xyz_source"] = "depth"
            except LocalizeError as e:
                vs, us = np.nonzero(region)
                u, v = float(us.mean()), float(vs.mean())
                xyz = floor_point(u, v) if floor_point else None
                if xyz is None:
                    rejected.append(f"score={float(score):.2f}: {e}")
                    continue
                point = {"xyz": [round(float(c), 4) for c in xyz], "pixel": [round(u, 1), round(v, 1)],
                         "xyz_source": "floor_ray"}
            size = max(x2 - x1, y2 - y1) * point["xyz"][2] / intr["fx"]
            if not SIZE_RANGE_M[0] <= size <= SIZE_RANGE_M[1]:
                rejected.append(f"score={float(score):.2f}: 実寸 {size * 1000:.0f}mm は{config.TARGET['name']}ではない")
                continue
            candidates.append({"score": round(float(score), 3), "bbox": [x1, y1, x2, y2], "size_m": round(size, 4),
                               "prompt": prompt, **point})
    return candidates, rejected


def localize(predictor, addr: str | None = None, roi: tuple[int, int, int, int] = ROI,
             accept=None, floor_point=None) -> tuple[dict, np.ndarray]:
    """大豆 (床に 1 個だけある前提) の 3D 座標を返す。戻り値: (結果, 重ね合わせ画像 BGR)。
    妥当な候補が複数あればスコア最大を選ぶ。無ければ LocalizeError。"""
    raw_dir = config.output_dir()
    rejected: list[str] = []
    for _ in range(DETECT_TRIES):
        frames = fetch_frames(N_DEPTH_FRAMES, addr)
        ir, intr = frames[-1]["ir"], frames[-1]
        image = frames[-1].get("color", ir)   # 大豆はカラーの方が見分けやすい
        cv2.imwrite(str(raw_dir / "localize_ir.png"), image)  # 調整用の生画像 (枠なし)
        depths = np.stack([f["depth"] for f in frames])
        candidates, why = detect_candidates(predictor, image, depths, intr, roi, floor_point)
        rejected += why
        if candidates:
            break
    else:
        raise LocalizeError(f"大豆を特定できません (score>={MIN_SCORE} で大きさの妥当な候補なし"
                            + (f"; {rejected[:4]}" if rejected else "") + "。ROI 内に置かれているか確認)")

    if accept is not None:  # 呼び出し側の条件 (例: 床の上だけ) に合う候補に絞る
        kept = [c for c in candidates if accept(c)]
        if not kept:
            where = ", ".join(f"カメラ座標 {c['xyz']} score={c['score']}" for c in candidates[:3])
            raise LocalizeError(f"条件に合う大豆がありません (床の上には無い。検出: {where})")
        candidates = kept
    best = max(candidates, key=lambda c: c["score"])

    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, roi[:2], roi[2:], (255, 128, 0), 1)
    cv2.rectangle(vis, tuple(best["bbox"][:2]), tuple(best["bbox"][2:]), (0, 255, 0), 2)
    cv2.circle(vis, (int(best["pixel"][0]), int(best["pixel"][1])), 4, (0, 0, 255), -1)
    cv2.putText(vis, "x={:.3f} y={:.3f} z={:.3f}".format(*best["xyz"]), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    best["serial"] = intr["serial"]
    return best, vis
