"""
wrist_mark.py — 世界 (土台座標) の点が、手首カメラの画像の、どの画素に見えるかを、関節角から計算する。
(目標の豆に、印を描くため。人のデモのように、姿勢 (pitch・roll・pan) が変わっても使える。)

wrist_geometry.Geometry は、基準の姿勢 (pan=0, pitch=90°, roll=0) の、先端に対するカメラの位置・向きを表す。
カメラは、爪 (手先) に固定なので、手先の向き R(q) と一緒に回る: 向き = R(q) @ R(基準)^-1 @ (基準のカメラの向き)。
"""

from __future__ import annotations

import numpy as np

from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision.wrist_geometry import Geometry


class WristMarker:
    def __init__(self, geo: Geometry | None = None):
        self.g = geo or Geometry.load()
        q0 = kin.ik(0.20, 0.0, 0.05, 90.0, 0.0)
        T0 = kin.fk({**q0, "wrist_roll": 0.0})
        self.R0 = T0[:3, :3]                                   # 基準の姿勢での、手先の向き
        A = self.g.axes()                                      # 行 = カメラ軸 (世界の座標)。カメラ座標 = A @ 世界の差 + 先端の位置
        self.cam_rel_tip = -A.T @ self.g.tip_cam()             # 基準の姿勢で、先端から見たカメラ中心 (世界の座標)
        self.cam_in_hand = self.R0.T @ self.cam_rel_tip        # 手先の座標で
        self.A_in_hand = A @ self.R0                           # 手先の座標の差 → カメラ座標

    def project(self, q: dict, point: np.ndarray) -> tuple[float, float, float]:
        """関節角 q [度] のとき、世界の点 point (x, y, z) の画素 (u, v) と、カメラ座標の奥行き [m]。"""
        T = kin.fk(q)
        R, tip = T[:3, :3], T[:3, 3]
        rel = R.T @ (np.asarray(point, float) - tip)           # 手先の座標での、先端からの差
        p = self.g.tip_cam() + self.A_in_hand @ rel            # 基準と同じ式 (axes @ rel + tip_cam) で、手先の座標に直したもの
        return float(self.g.cx + self.g.f * p[0] / p[2]), float(self.g.cy + self.g.f * p[1] / p[2]), float(p[2])


# 豆の位置 = 閉じた瞬間の手先 (x, y)。印は、その豆の上に描く。
# 台本の検出した位置は、閉じた瞬間の手先に対して、平均 (-3.3, +9.5) mm ずれていたが (11 件、y ±3mm、x ±9mm)、
# 実機で、その補正を足すと、円が、豆から遠ざかった。補正は使わない (0)。実測は、テレオペの a/d/w/x で、円を豆に合わせた量 (meta の detect_xy と goal_xy の差) で決める。
BEAN_FROM_TIP = (0.0, 0.0)
DETECT_TO_BEAN = (0.0, 0.0)

MARK_RGB = (0, 120, 255)        # 印の色 (青)。豆 (薄い茶)・皿 (白)・床 (木) と、混ざらない色
MARK_R = 4                      # 印 (青い点) の半径 [画素]。点なので、豆を隠さない


def draw_mark(img_rgb: np.ndarray, marker: WristMarker, q: dict, goal_xy: tuple[float, float], z: float) -> np.ndarray:
    """手首カメラの画像 (RGB, uint8, HxWx3) に、目標の豆の位置の印 (青い点) を描いて返す。カメラの後ろ・画像の外なら、描かない。"""
    import cv2
    u, v, depth = marker.project(q, np.array([goal_xy[0], goal_xy[1], z]))
    h, w = img_rgb.shape[:2]
    if depth <= 0 or not (-MARK_R <= u < w + MARK_R and -MARK_R <= v < h + MARK_R):
        return img_rgb
    out = np.ascontiguousarray(img_rgb.copy())
    cv2.circle(out, (round(u), round(v)), MARK_R, MARK_RGB, -1, cv2.LINE_AA)
    return out


def draw_ring(img_rgb: np.ndarray, uv: tuple[float, float]) -> np.ndarray:
    """画素 (u, v) に、印 (青い輪) を描いて返す。"""
    import cv2
    h, w = img_rgb.shape[:2]
    u, v = uv
    if not (-MARK_R <= u < w + MARK_R and -MARK_R <= v < h + MARK_R):
        return img_rgb
    out = np.ascontiguousarray(img_rgb.copy())
    cv2.circle(out, (round(u), round(v)), MARK_R, MARK_RGB, -1, cv2.LINE_AA)
    return out

