#!/usr/bin/env python
"""
real_distribution.py — 実機のスクリプトのデータ (成功) の、分布を見る (読み取りだけ)。

    mise exec -- pixi run python scripts/real_distribution.py

目標の豆の位置、時間帯ごとの件数、成功率と豆の位置の関係、掴む部分の長さ、掴んだ瞬間の関節、画像の撮影条件。
図は tmp/real_dist.png (豆の位置の散布図と、x のヒストグラム、成功率)。
"""

import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import to_lerobot as t  # noqa: E402
from tissue_pickup import config
from tissue_pickup.picking import exclude  # noqa: E402
from tissue_pickup.robot import kinematics as kin  # noqa: E402
from tissue_pickup.sim import scene  # noqa: E402

SINCE = "20261226_085000"


def main() -> None:
    allep, succ = [], []
    for d in sorted(glob.glob(str(config.output_dir() / "episodes" / "bean_*"))):
        n = os.path.basename(d).split("bean_")[-1]
        if n < SINCE:
            continue
        if exclude.is_excluded(os.path.basename(d)):
            continue
        try:
            m = json.loads(Path(d, "meta.json").read_text())
        except (OSError, ValueError):
            continue
        b = m.get("bean_xy")
        allep.append((n, m.get("success", False), b, m.get("free"), m.get("reason")))
        if m.get("success"):
            e = t.load(Path(d), front=False)
            if e is None:
                continue
            tgt = t.grasp_target(e)
            if tgt is None:
                continue
            e["target"] = tgt
            w = t.grasp_window(e)
            q = e["state"][int(np.searchsorted(e["t_state"], e["close_t"]))]
            succ.append({"n": n, "xy": tgt, "bean_xy": b, "free": m.get("free"), "dur": (w[1] - w[0]) if w else None, "q": q,
                         "close_err": 1000 * float(np.hypot(tgt[0] - b[0], tgt[1] - b[1])) if b else None})
    print(f"全 {len(allep)} 件 / 成功 {sum(a[1] for a in allep)} 件 (読み込めた成功 {len(succ)} 件)\n")
    # ---- 時間帯 (セッション) ごと
    print("■ 時間帯ごと (成功 / 試行 = 成功率)")
    by = defaultdict(lambda: [0, 0])
    for n, ok, *_ in allep:
        k = n[:11]                      # 日付 + 時
        by[k][1] += 1
        by[k][0] += bool(ok)
    for k in sorted(by):
        print(f"  {k[:8]} {k[9:11]}時台: {by[k][0]:3d} / {by[k][1]:3d} = {100 * by[k][0] / by[k][1]:3.0f}%")
    # ---- 豆の位置
    X = np.array([s["xy"][0] for s in succ])
    Y = np.array([s["xy"][1] for s in succ])
    print(f"\n■ 掴んだ豆の位置 (閉じた瞬間の手先、土台座標 [m])  n={len(succ)}")
    print(f"  x: 平均 {X.mean():.3f} 標準偏差 {X.std() * 1000:.0f} mm 範囲 {X.min():.3f}〜{X.max():.3f}  (四分位 {np.percentile(X, 25):.3f}〜{np.percentile(X, 75):.3f})")
    print(f"  y: 平均 {Y.mean():.3f} 標準偏差 {Y.std() * 1000:.0f} mm 範囲 {Y.min():.3f}〜{Y.max():.3f}  (四分位 {np.percentile(Y, 25):.3f}〜{np.percentile(Y, 75):.3f})")
    xb = np.arange(0.14, 0.30, 0.02)
    print("  x の分布 (掴めた件数):", "  ".join(f"{a:.2f}〜{a + 0.02:.2f}: {int(((X >= a) & (X < a + 0.02)).sum())}" for a in xb))
    yb = np.arange(-0.08, 0.12, 0.04)
    print("  y の分布 (掴めた件数):", "  ".join(f"{a:+.2f}〜{a + 0.04:+.2f}: {int(((Y >= a) & (Y < a + 0.04)).sum())}" for a in yb))
    # ---- 成功率と x (全試行、豆の位置が分かるもの)
    print("\n■ 豆の x と、成功率 (全試行。台本が選んだ豆の位置)")
    ax = np.array([a[2][0] for a in allep if a[2]])
    ok = np.array([bool(a[1]) for a in allep if a[2]])
    for a in xb:
        sel = (ax >= a) & (ax < a + 0.02)
        if sel.sum():
            print(f"  x {a:.2f}〜{a + 0.02:.2f}: 成功 {int(ok[sel].sum()):3d} / {int(sel.sum()):3d} = {100 * ok[sel].mean():3.0f}%")
    # ---- 失敗の理由
    r = Counter(a[4] for a in allep if not a[1])
    print("\n■ 失敗の理由:", dict(r.most_common(6)))
    # ---- 孤立度、掴む部分の長さ、掴んだ瞬間の関節
    fr = np.array([s["free"] for s in succ if s["free"] is not None], float)
    du = np.array([s["dur"] for s in succ if s["dur"] is not None], float)
    print(f"\n■ 孤立度 (周りの豆までの距離 / 直径): 平均 {fr.mean():.1f} 中央値 {np.median(fr):.1f} 範囲 {fr.min():.1f}〜{fr.max():.1f}  (1.2 未満は、選ばれない設計)")
    print(f"■ 掴む部分の長さ [秒]: 平均 {du.mean():.1f} 標準偏差 {du.std():.1f} 範囲 {du.min():.1f}〜{du.max():.1f}")
    ce = np.array([s["close_err"] for s in succ if s["close_err"] is not None], float)
    print(f"■ 台本が選んだ豆と、実際に掴んだ位置の差: 平均 {ce.mean():.0f} mm 最大 {ce.max():.0f} mm (大きいと、別の豆を、掴んだ可能性)")
    Q = np.array([s["q"][:5] for s in succ])
    print("■ 掴んだ瞬間の関節 [度]: " + "  ".join(f"{j} {Q[:, i].mean():.0f}±{Q[:, i].std():.0f}" for i, j in enumerate(["pan", "lift", "elbow", "wflex", "roll"])))
    # ---- 図
    W, H = 900, 520
    img = np.full((H, W, 3), 255, np.uint8)
    sc, ox, oy = 1700.0, 60, 20          # x [m] → 縦 (奥が上)、y [m] → 横 (左 (+y) が左)
    def P(x, y):
        return int(ox + 430 - y * sc * 1.0), int(H - 40 - (x - 0.10) * sc)
    for name, p in scene.PLATES.items():
        col = (200, 200, 200) if name != "left" else (170, 170, 170)
        cv2.ellipse(img, P(*p["xy"]), (int(p["ab"][1] * sc), int(p["ab"][0] * sc)), 0, 0, 360, col, 2)
    cv2.line(img, P(0.28, -0.2), P(0.28, 0.2), (0, 0, 255), 1)
    cv2.putText(img, "x=0.28 (limit)", P(0.28, -0.19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cols = {"20261226": (200, 120, 0), "20261229": (0, 140, 0), "20261230": (0, 0, 200)}
    for s in succ:
        cv2.circle(img, P(*s["xy"]), 4, cols.get(s["n"][:8], (80, 80, 80)), -1)
    for a in allep:
        if not a[1] and a[2]:
            cv2.drawMarker(img, P(*a[2]), (150, 150, 150), cv2.MARKER_TILTED_CROSS, 7, 1)
    cv2.circle(img, P(0.0, 0.0) if False else (ox + 430, H - 40 + int(0.10 * sc)), 3, (0, 0, 0), -1)
    for i, (k, c) in enumerate(cols.items()):
        cv2.circle(img, (700, 30 + 22 * i), 5, c, -1)
        cv2.putText(img, k + f" ({sum(1 for s in succ if s['n'].startswith(k))})", (712, 35 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "o = success, x = fail. up = far (x). left = +y", (500, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite("tmp/real_dist.png", img)
    print("\n図: tmp/real_dist.png")


if __name__ == "__main__":
    main()
