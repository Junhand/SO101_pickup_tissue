"""
correction.py — 掴めた実績から「D435 の測定位置 → 実際に掴む手先の位置」を学ぶ。

位置合わせの誤差と爪の形によるずれをまとめて吸収する。床の上の (x, y) [m, 土台座標] だけを扱う。
記録は data/grasp_points.json。位置合わせ (handeye.json) をやり直すと、以前の記録は使わない。

    記録 0 点      : 補正なし
    1〜2 点        : ずれの平均を足す
    3 点以上       : 回転・縮尺・ずれを同時に当てはめる (相似変換)
"""

from __future__ import annotations

import json
import time

import numpy as np

from tissue_pickup import config
from tissue_pickup.vision import handeye

POINTS_PATH = config.DATA / "grasp_points.json"
MAX_CORRECTION_M = 0.07        # これより大きい補正は異常とみなす
SCALE_RANGE = (0.6, 1.4)
FAR_M = 0.08                   # 記録した測定位置からこれより離れたら警告
SAME_PLACE_M = 0.015           # この距離以内の記録は新しいもので置き換える


class CorrectionError(RuntimeError):
    pass


def _calibration_id() -> str:
    return str(handeye.load().get("time", ""))


def load() -> list[dict]:
    """今の位置合わせで有効な記録。"""
    if not POINTS_PATH.exists():
        return []
    cid = _calibration_id()
    return [p for p in json.loads(POINTS_PATH.read_text())["points"] if p.get("handeye") == cid]


def _write(points: list[dict]) -> None:
    others = []
    if POINTS_PATH.exists():
        cid = _calibration_id()
        others = [p for p in json.loads(POINTS_PATH.read_text())["points"] if p.get("handeye") != cid]
    POINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = POINTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"points": others + points}, indent=1))
    tmp.replace(POINTS_PATH)


def add(find_xy, grasp_xy, note: str = "") -> int:
    find_xy, grasp_xy = [round(float(v), 4) for v in find_xy], [round(float(v), 4) for v in grasp_xy]
    size = float(np.linalg.norm(np.subtract(grasp_xy, find_xy)))
    if not np.isfinite(size) or size > MAX_CORRECTION_M:
        raise CorrectionError(f"補正が {size * 100:.1f}cm と大きすぎるので記録しません (測定か位置が違う可能性)")
    points = [p for p in load() if np.linalg.norm(np.subtract(p["find"], find_xy)) >= SAME_PLACE_M]
    points.append({"find": find_xy, "grasp": grasp_xy, "time": time.strftime("%F %T"),
                   "handeye": _calibration_id(), "note": note})
    _write(points)
    return len(points)


def remove_last() -> dict | None:
    points = load()
    if not points:
        return None
    last = points.pop()
    _write(points)
    return last


def _fit(F: np.ndarray, G: np.ndarray):
    """g ≈ f(find)。戻り値 (関数, 説明)。"""
    if len(F) < 3:
        shift = (G - F).mean(axis=0)
        return (lambda p: p + shift), f"ずれの平均 ({len(F)} 点)"
    # 相似変換: [gx, gy] = [[a, -b], [b, a]] @ f + [tx, ty]
    A = np.zeros((2 * len(F), 4))
    A[0::2] = np.column_stack([F[:, 0], -F[:, 1], np.ones(len(F)), np.zeros(len(F))])
    A[1::2] = np.column_stack([F[:, 1], F[:, 0], np.zeros(len(F)), np.ones(len(F))])
    a, b, tx, ty = np.linalg.lstsq(A, G.ravel(), rcond=None)[0]
    scale = float(np.hypot(a, b))
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
        raise CorrectionError(f"当てはめた縮尺 {scale:.2f} が異常です。記録を確認してください (points)")
    M = np.array([[a, -b], [b, a]])
    return (lambda p: p @ M.T + np.array([tx, ty])), \
        f"回転 {np.degrees(np.arctan2(b, a)):+.0f}度・縮尺 {scale:.2f}・ずれ ({len(F)} 点)"


def fit_errors(points: list[dict]) -> dict:
    """当てはめの残り誤差と、4 点以上なら 1 点ずつ除いた予測誤差 [m]。"""
    F, G = np.array([p["find"] for p in points]), np.array([p["grasp"] for p in points])
    if len(F) < 3:
        return {}
    f, _ = _fit(F, G)
    out = {"residual_rms_m": float(np.sqrt(np.mean(np.sum((f(F) - G) ** 2, axis=1))))}
    if len(F) >= 4:
        errs = []
        for i in range(len(F)):
            try:
                g, _ = _fit(np.delete(F, i, 0), np.delete(G, i, 0))
            except CorrectionError:
                continue
            errs.append(float(np.linalg.norm(g(F[i:i + 1])[0] - G[i])))
        if errs:
            out["predict_rms_m"] = float(np.sqrt(np.mean(np.square(errs))))
    return out


def predict(find_xy) -> dict:
    """測定位置 → 掴みに行く位置。{"x","y","method","points","nearest_m","warnings"}。"""
    q = np.array(find_xy, dtype=float)
    points = load()
    if not points:
        return {"x": float(q[0]), "y": float(q[1]), "method": "補正なし (記録がありません)", "points": 0,
                "nearest_m": None, "warnings": ["記録が無いので、真上で必ず位置を合わせてください"]}
    F, G = np.array([p["find"] for p in points]), np.array([p["grasp"] for p in points])
    f, method = _fit(F, G)
    out = f(q[None, :])[0]
    size = float(np.linalg.norm(out - q))
    if size > MAX_CORRECTION_M:
        raise CorrectionError(f"予測した補正が {size * 100:.1f}cm と大きすぎます。記録した範囲の外かもしれません")
    nearest = float(np.linalg.norm(F - q, axis=1).min())
    warnings = []
    if nearest > FAR_M:
        warnings.append(f"記録した場所から {nearest * 100:.0f}cm 離れています。ずれる可能性があります")
    if len(points) < 3:
        warnings.append("記録が少ないので、真上でよく確認してください")
    return {"x": float(out[0]), "y": float(out[1]), "method": method, "points": len(points),
            "nearest_m": round(nearest, 3), "warnings": warnings}
