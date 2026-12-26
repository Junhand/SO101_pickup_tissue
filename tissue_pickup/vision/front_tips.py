"""
front_tips.py — 前面カメラ (D435) の画像から、ピンセットの 2 本の先端の下端を見つける。

先端は画像で細い縦の線 (幅 2〜4 画素) で、皿や豆の背景では、フィルタだけで見分けにくい。そこで、
「先端が高い位置にある画像 (up)」と「低い位置にある画像 (down)」の差を使う。差に残るのは、先端が下りて新しく現れた
線の部分だけで、その下端が、いまの先端。皿や豆は動かないので、消える。
"""

from __future__ import annotations

import cv2
import numpy as np


def _lineness(gray: np.ndarray) -> np.ndarray:
    """縦の細い線 (明るくても暗くても) への反応。横は 2 階微分 (細さ)、縦は短くぼかす (端を残す)。"""
    g = gray.astype(np.float32)
    xs = np.arange(-5, 6, dtype=np.float32)
    sig = 1.4
    g2 = (xs ** 2 / sig ** 4 - 1 / sig ** 2) * np.exp(-xs ** 2 / (2 * sig ** 2))
    g2 -= g2.mean()
    ky = cv2.getGaussianKernel(15, 4).astype(np.float32)
    return np.abs(cv2.sepFilter2D(g, cv2.CV_32F, g2.reshape(1, -1), ky.reshape(-1, 1)))


def detect(down: np.ndarray, up: np.ndarray, thr: int = 12, line_thr: float = 5.0, min_len: int = 14) -> list[tuple[float, float]]:
    """2 本の先端の下端 [(x, y), ...] を左から。「変化した」かつ「縦の細い線らしい」画素の、下端。"""
    a = cv2.GaussianBlur(cv2.cvtColor(down, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    b = cv2.GaussianBlur(cv2.cvtColor(up, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    changed = (np.abs(a.astype(np.int16) - b.astype(np.int16)) > thr).astype(np.uint8)
    changed = cv2.dilate(changed, np.ones((3, 3), np.uint8))
    mask = ((_lineness(a) > line_thr) & (changed > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h >= min_len and w <= 10 and h > 3 * w:
            ys, xs = np.nonzero(lab == i)
            yb = int(ys.max())
            comps.append((float(h), float(xs.mean()), float(yb), float(xs[ys >= yb - 3].mean())))
    groups: list[list] = []
    for c in sorted(comps, key=lambda c: -c[0]):
        for g in groups:
            if abs(g[0][1] - c[1]) < 14:
                g.append(c)
                break
        else:
            groups.append([c])
    best = sorted(groups, key=lambda g: -sum(c[0] for c in g))[:2]
    return sorted((max(g, key=lambda c: c[2])[3], max(g, key=lambda c: c[2])[2]) for g in best)


def draw(image: np.ndarray, tips: list[tuple[float, float]]) -> np.ndarray:
    vis = image.copy()
    for x, y in tips:
        cv2.circle(vis, (round(x), round(y)), 6, (0, 0, 255), 2)
    return vis
