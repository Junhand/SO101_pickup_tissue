"""
camera.py — scripts/camera_server.py から D435 の画像を受け取り、SAM3.1 でティッシュを検出して 3D 座標を求める。

座標はカメラ座標系 [m]: x=右, y=下, z=前方。
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np

from tissue_pickup import config

DEFAULT_ADDR = "tcp://127.0.0.1:5600"

PROMPTS = ("crumpled tissue", "crumpled white paper")
MIN_SCORE = 0.3          # 床の切り出し + 実寸チェックと併用する前提の下限
ROI = config.DETECT_ROI      # ティッシュを置く床の範囲 (x1, y1, x2, y2)。ここだけを切り出して検出する
SIZE_RANGE_M = (0.02, 0.18)  # 実寸 (bbox の長辺) がこの範囲外の候補は除外 (ラグの縁・家具など)
DETECT_TRIES = 3             # 候補が無いとき、別のフレームで検出し直す回数
N_DEPTH_FRAMES = 10
Z_RANGE = (0.25, 2.0)    # [m]
MIN_VALID_PIXELS = 30
MAX_FRAME_AGE_S = 1.0
CAMERA_MOVE_PX = 4.0     # 基準 IR 画像からのずれがこれを超えたら三脚が動いたとみなす


class LocalizeError(RuntimeError):
    pass


# ------------------------------------------------------------------ frames
def fetch_frame(addr: str = DEFAULT_ADDR, timeout_ms: int = 2000) -> dict:
    """最新の IR 画像 (uint8) と深度 [m] を取得する。古いフレームは失敗にする。"""
    import zmq

    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(addr)
        sock.send(b"get")
        if not sock.poll(timeout_ms):
            raise LocalizeError("RealSense サーバーから応答がありません (scripts/camera_server.py は起動していますか)")
        parts = sock.recv_multipart()
    finally:
        sock.close()
    head = json.loads(parts[0])
    if not head.get("ok"):
        raise LocalizeError(f"カメラ未準備: {head.get('error')}")
    h, w = head["height"], head["width"]
    age = time.time() - head["time"]
    if age > MAX_FRAME_AGE_S:
        raise LocalizeError(f"フレームが古い ({age:.1f}s)。カメラが停止している可能性があります")
    return {
        **head,
        "ir": np.frombuffer(parts[1], np.uint8).reshape(h, w).copy(),
        "depth": np.frombuffer(parts[2], np.uint16).reshape(h, w).astype(np.float32) * head["depth_scale"],
    }


def fetch_frames(n: int, addr: str = DEFAULT_ADDR, timeout_s: float = 6.0) -> list[dict]:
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


def point_from_region(depths: np.ndarray, region: np.ndarray, intr: dict) -> dict:
    """region (bool, HxW) 内の複数フレーム深度の中央値と重心から 3D 点を求める。depths: (N, H, W) [m]。"""
    stack = np.where((depths > Z_RANGE[0]) & (depths < Z_RANGE[1]), depths, np.nan)[:, region]  # (N, P)
    if stack.size == 0:
        raise LocalizeError("検出領域が空です")
    valid_ratio = float(np.mean(~np.isnan(stack)))
    values = stack[~np.isnan(stack)]
    if valid_ratio < 0.5 or values.size < MIN_VALID_PIXELS:
        raise LocalizeError(f"有効な深度が不足 (有効率 {valid_ratio:.0%}, {values.size} 画素)")
    z = float(np.median(values))
    spread = float(np.percentile(values, 75) - np.percentile(values, 25))
    if spread > 0.08:
        raise LocalizeError(f"検出領域の深度がばらつきすぎ ({spread * 100:.1f}cm)。背景が混ざっている可能性")
    vs, us = np.nonzero(region)
    u, v = float(us.mean()), float(vs.mean())
    return {"xyz": [round(c, 4) for c in deproject(u, v, z, intr)], "pixel": [round(u, 1), round(v, 1)],
            "depth_valid_ratio": round(valid_ratio, 2), "depth_iqr_m": round(spread, 4)}


# ------------------------------------------------------------ detection
def detect_candidates(predictor, ir: np.ndarray, depths: np.ndarray, intr: dict,
                      roi: tuple[int, int, int, int]) -> tuple[list[dict], list[str]]:
    """roi を切り出して全プロンプトで検出し、深度と実寸が妥当な候補を返す (座標は元画像の画素)。"""
    from PIL import Image

    rx1, ry1, rx2, ry2 = roi
    crop = Image.fromarray(cv2.cvtColor(ir[ry1:ry2, rx1:rx2], cv2.COLOR_GRAY2RGB))
    candidates, rejected = [], []
    for prompt in PROMPTS:
        res = predictor.predict(crop, text_prompt=prompt)
        for k, (score, box) in enumerate(zip(res.scores, res.boxes)):
            if float(score) < MIN_SCORE:
                continue
            x1, y1 = max(int(box[0]), 0) + rx1, max(int(box[1]), 0) + ry1
            x2, y2 = min(int(box[2]) + rx1, rx2), min(int(box[3]) + ry1, ry2)
            region = np.zeros(ir.shape, bool)
            masks = getattr(res, "masks", None)
            if masks is not None and len(masks) > k and np.asarray(masks[k]).shape == (ry2 - ry1, rx2 - rx1):
                region[ry1:ry2, rx1:rx2] = np.asarray(masks[k]) > 0
            if region.sum() < MIN_VALID_PIXELS:  # マスクが使えなければ bbox の中央 60% (床の混入を減らす)
                mx, my = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
                region = np.zeros(ir.shape, bool)
                region[y1 + my:y2 - my, x1 + mx:x2 - mx] = True
            try:
                point = point_from_region(depths, region, intr)
            except LocalizeError as e:
                rejected.append(f"score={float(score):.2f}: {e}")
                continue
            size = max(x2 - x1, y2 - y1) * point["xyz"][2] / intr["fx"]
            if not SIZE_RANGE_M[0] <= size <= SIZE_RANGE_M[1]:
                rejected.append(f"score={float(score):.2f}: 実寸 {size * 100:.0f}cm はティッシュではない")
                continue
            candidates.append({"score": round(float(score), 3), "bbox": [x1, y1, x2, y2], "size_m": round(size, 3),
                               "prompt": prompt, **point})
    return candidates, rejected


def localize(predictor, addr: str = DEFAULT_ADDR, roi: tuple[int, int, int, int] = ROI,
             accept=None) -> tuple[dict, np.ndarray]:
    """ティッシュ (床に 1 個だけある前提) の 3D 座標を返す。戻り値: (結果, 重ね合わせ画像 BGR)。
    妥当な候補が複数あればスコア最大を選ぶ。無ければ LocalizeError。"""
    raw_dir = config.output_dir()
    rejected: list[str] = []
    for _ in range(DETECT_TRIES):
        frames = fetch_frames(N_DEPTH_FRAMES, addr)
        ir, intr = frames[-1]["ir"], frames[-1]
        cv2.imwrite(str(raw_dir / "localize_ir.png"), ir)  # 調整用の生画像 (枠なし)
        depths = np.stack([f["depth"] for f in frames])
        candidates, why = detect_candidates(predictor, ir, depths, intr, roi)
        rejected += why
        if candidates:
            break
    else:
        raise LocalizeError(f"ティッシュを特定できません (score>={MIN_SCORE} で大きさの妥当な候補なし"
                            + (f"; {rejected[:4]}" if rejected else "") + "。ROI 内に置かれているか確認)")

    if accept is not None:  # 呼び出し側の条件 (例: 床の上だけ) に合う候補に絞る
        kept = [c for c in candidates if accept(c)]
        if not kept:
            where = ", ".join(f"カメラ座標 {c['xyz']} score={c['score']}" for c in candidates[:3])
            raise LocalizeError(f"条件に合うティッシュがありません (床の上には無い。検出: {where})")
        candidates = kept
    best = max(candidates, key=lambda c: c["score"])

    vis = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, roi[:2], roi[2:], (255, 128, 0), 1)
    cv2.rectangle(vis, tuple(best["bbox"][:2]), tuple(best["bbox"][2:]), (0, 255, 0), 2)
    cv2.circle(vis, (int(best["pixel"][0]), int(best["pixel"][1])), 4, (0, 0, 255), -1)
    cv2.putText(vis, "x={:.3f} y={:.3f} z={:.3f}".format(*best["xyz"]), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    best["serial"] = intr["serial"]
    return best, vis
