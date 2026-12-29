"""
audit.py — 学習に入れるエピソードが、本当に「掴めた」データかを、記録から確かめる (失敗データが 1 件でも混ざると、学習が崩れるため)。

確かめること (どれか 1 つでも外れたら、学習に入れない):
  1. 「掴んだ」判定が出る (グリッパーの隙間が、豆の大きさ分で止まり、手先が上がる。grasp_detect)。
  2. 掴んでから、放す (爪が開く) まで、**グリッパーが、空で閉じた値に戻らない** (途中で豆を落としていない)。
     空で閉じた実測は 2.0〜2.1、豆を挟むと 2.7 以上 (実機のスクリプトの成功 16 件で確認)。
  3. 掴んでいた時間が、短すぎず (2 秒以上)、長すぎない (15 秒以下)。短いのは、すぐに落とした / 放した。長いのは、記録の異常。
"""

from __future__ import annotations

import numpy as np

from tissue_pickup.picking.grasp_detect import find_grasp_index

RELEASE_G = 9.0        # これより開いたら、放した
HOLD_MIN_S, HOLD_MAX_S = 2.0, 15.0


def audit_hold(cfg, t: np.ndarray, g: np.ndarray, z: np.ndarray) -> dict:
    """t: 時刻、g: グリッパーの実測、z: 手先の高さ。戻り値: {"ok": bool, "reasons": [...], "hold_s": ..., "gmin": ..., "gmax": ...}"""
    lo = cfg.gripper_empty_closed + cfg.grasp_margin - 0.05        # 空で閉じた値 (2.3) + 余裕。これを下回ったら、空
    out = {"ok": False, "reasons": [], "hold_s": None, "gmin": None, "gmax": None}
    i0 = find_grasp_index(cfg, t, g, z)
    if i0 is None:
        out["reasons"].append("掴んだ判定が出ない")
        return out
    rel = np.nonzero(g[i0:] > RELEASE_G)[0]
    i1 = i0 + (int(rel[0]) if len(rel) else len(g) - i0 - 1)
    seg = g[i0:i1 + 1]
    out.update(hold_s=float(t[i1] - t[i0]), gmin=float(seg.min()), gmax=float(seg[:-1].max()) if len(seg) > 1 else float(seg.max()))
    if out["gmin"] < lo:
        out["reasons"].append(f"掴んでいる間に、空で閉じた値 ({out['gmin']:.1f} < {lo:.2f}) に戻った (豆を落とした)")
    if out["hold_s"] < HOLD_MIN_S:
        out["reasons"].append(f"掴んでいた時間が短い ({out['hold_s']:.1f} 秒)")
    if out["hold_s"] > HOLD_MAX_S:
        out["reasons"].append(f"掴んでいた時間が長すぎる ({out['hold_s']:.1f} 秒)")
    out["ok"] = not out["reasons"]
    return out
