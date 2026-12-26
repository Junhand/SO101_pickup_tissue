"""
beans.py — 手首カメラ (Gemini) のカラー画像から、白い皿の上の大豆を 1 粒ずつ見つける。

淡い黄色の塊のうち、白い皿の内側にあるものを取り出し、くっついた粒は距離変換で分割する。
木の床は大豆と色が近いので、皿の内側 (周りを白に囲まれた所) だけを対象にする。皿の外の床の大豆は見つけない。
座標は画像の画素。大きさ (直径) から、大豆 (約 8mm) を基準に、画素/mm を求められる。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BEAN_MM = 8.0
GRIPPER_TOP_Y = 222     # これより下は、グリッパー本体 (手首カメラに固定) が写る
HUE = (12, 42)          # OpenCV の色相 (0〜180)。大豆は約 17〜22 (橙)、白い皿は約 96 (青みの白)、影の皿は約 8 (床の色が映る)。皿の上では色相が最も強い手がかり
SAT_MIN = 18            # 艶で白く飛んだ部分は拾わない (後で、穴埋めでつなぐ)。露出で彩度が変わるので、色相で見分ける
VAL_MIN = 100
DIAM_PX = 24.0          # 大豆 1 粒の直径の目安 [画素] (先端の高さ 1〜2cm で約 22〜28)


@dataclass
class Bean:
    x: float
    y: float
    diameter_px: float
    free: float = 0.0    # 周りの大豆までの余裕 (直径の何倍か)。大きいほど孤立している
    lat_free: float = 0.0  # 左右 (画像の横、ピンセットの爪が開閉する向き) の余裕 (直径の何倍か)。前後の豆は数えない


def masks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(大豆らしい画素, 皿の内側) の 2 値画像。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bean = ((h >= HUE[0]) & (h <= HUE[1]) & (s >= SAT_MIN) & (v >= VAL_MIN)).astype(np.uint8)
    white = ((s < 75) & (v > 120)).astype(np.uint8)   # 影になった皿 (S 約 50, V 約 150) も含める。床は S 130 以上
    white[GRIPPER_TOP_Y:] = 0   # 白いグリッパー本体が皿とつながって、凸包が床へ広がるのを防ぐ (この下の大豆は、使わない)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # 皿の内側 = 大きな白い領域を、凸包で埋めたもの (中の大豆も含む)。周りの床は、白に囲まれないので入らない
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inside = np.zeros_like(white)
    for c in contours:
        if cv2.contourArea(c) > 4000:
            cv2.drawContours(inside, [cv2.convexHull(c)], -1, 1, -1)
    return bean, inside


def local_bean(image: np.ndarray, near: tuple[float, float], radius: float = 60.0, diam_px: float = DIAM_PX) -> Bean | None:
    """画素 near に最も近い大豆 1 粒を探す (半径 radius 画素の中だけ)。山にくっついた粒は、距離変換の山で分ける。
    大豆の中心は、山の近くの塊の重心。直径は、内接円の直径 (短い方の幅)。見つからなければ None。"""
    bean, inside = masks(image)
    m = (bean & inside).astype(np.uint8)
    m[GRIPPER_TOP_Y:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))   # 艶の穴をつなぐ
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dist = cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), 1.2)
    k = int(0.8 * diam_px / 2) | 1
    peaks = (dist >= cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist > 0.30 * diam_px / 2)
    ys, xs = np.nonzero(peaks)
    if xs.size == 0:
        return None
    d = np.hypot(xs - near[0], ys - near[1])
    ok = d <= radius
    if not ok.any():
        return None
    i = int(np.argmin(np.where(ok, d, np.inf)))
    px, py = float(xs[i]), float(ys[i])
    r = float(dist[int(py), int(px)])
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    disk = ((xx - px) ** 2 + (yy - py) ** 2 <= (1.25 * r) ** 2) & (m > 0)   # 山のまわり (隣の粒は含めない大きさ)
    cy, cx = np.nonzero(disk)
    others = np.hypot(xs - px, ys - py)
    others = others[others > 0.5]
    free = float(others.min() / diam_px) if others.size else 9.9
    near_disk = ((xx - px) ** 2 + (yy - py) ** 2 <= (0.6 * diam_px) ** 2) & (m > 0)   # 面積から求めた直径 (山の近くだけ)
    eq = float(np.sqrt(4 * near_disk.sum() / np.pi))
    return Bean(float(cx.mean()), float(cy.mean()), max(2.0 * r, eq), free)


def all_beans(image: np.ndarray, diam_px: float = DIAM_PX) -> list[Bean]:
    """画像の中の大豆を全部。free は、いちばん近い別の大豆までの距離 (直径の何倍か)。大きいほど孤立している。"""
    bean, inside = masks(image)
    m = (bean & inside).astype(np.uint8)
    m[GRIPPER_TOP_Y:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dist = cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), 1.2)
    k = int(0.8 * diam_px / 2) | 1
    peaks = ((dist >= cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist > 0.30 * diam_px / 2)).astype(np.uint8)
    n, _, _, cent = cv2.connectedComponentsWithStats(peaks)    # 平らな頂上は、1 つにまとめる
    pts = cent[1:]
    out = []
    for i, (x, y) in enumerate(pts):
        others = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        others = np.delete(others, i)
        r = float(dist[int(round(y)), int(round(x))])
        dx = np.delete(pts[:, 0] - x, i)
        dy = np.delete(pts[:, 1] - y, i)
        row = np.abs(dy) < 0.8 * diam_px        # 爪の高さ (前後) が重なる豆だけ
        lat = float(np.abs(dx[row]).min() / diam_px) if row.any() else 9.9
        out.append(Bean(float(x), float(y), 2 * r, float(others.min() / diam_px) if others.size else 9.9, lat))
    return out


def draw(image: np.ndarray, beans: list[Bean], target: Bean | None = None) -> np.ndarray:
    vis = image.copy()
    for b in beans:
        cv2.circle(vis, (round(b.x), round(b.y)), round(b.diameter_px / 2), (0, 255, 0), 1)
    if target is not None:
        cv2.circle(vis, (round(target.x), round(target.y)), round(target.diameter_px / 2) + 3, (0, 0, 255), 2)
    return vis
