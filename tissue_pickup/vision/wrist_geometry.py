"""
wrist_geometry.py — 手首カメラ (Gemini) と、ピンセットの先端の幾何。画像の画素から、先端に対する大豆の位置 [前, 左] を求める。

世界の座標は、腕の土台基準で x=前、y=左、z=上。ピンセットの軸は、手先 (pitch=90° のとき) の真下。
カメラは腕に固定で、ピンセットの軸に対して傾いている。カメラの軸 (世界の座標での向き):
    x0 = (0, -1, 0)                      画像の右 = 世界の右 (-y)
    y0 = (-cos a, 0, -sin a)             画像の下 = 世界の後ろ (-x) を、a だけ傾けたもの
    z0 = ( sin a, 0, -cos a)             光軸 (a = 0 なら真下)
さらに、光軸まわりの回転 b を加える。先端のカメラ座標は T0 = Zt * ((u-cx)/f, (v-cy)/f, 1) (先端の画素 (u, v)、奥行き Zt)。
先端から (dx, dy, dz) [前, 左, 上] にある点の画素 = 射影( T0 + M @ (dx, dy, dz) )。M の行はカメラの軸。
校正 (scripts/calibrate_wrist.py) で a, b, Zt を求め、data/wrist_geometry.json に保存する。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np

from tissue_pickup import config

PATH = config.DATA / "wrist_geometry.json"


@dataclass
class Geometry:
    f: float = 502.0
    cx: float = 320.0
    cy: float = 240.0
    tip_u: float = 359.0
    tip_v: float = 150.0
    zt: float = 0.14        # 先端のカメラ座標の奥行き [m]
    alpha: float = 0.0      # 傾き [rad]
    beta: float = 0.0       # 光軸まわりの回転 [rad]

    # ---- 軸
    def axes(self) -> np.ndarray:
        a, b = self.alpha, self.beta
        x0 = np.array([0.0, -1.0, 0.0])
        y0 = np.array([-np.cos(a), 0.0, -np.sin(a)])
        z0 = np.array([np.sin(a), 0.0, -np.cos(a)])
        x = np.cos(b) * x0 + np.sin(b) * y0
        y = -np.sin(b) * x0 + np.cos(b) * y0
        return np.vstack([x, y, z0])

    def tip_cam(self) -> np.ndarray:
        return self.zt * np.array([(self.tip_u - self.cx) / self.f, (self.tip_v - self.cy) / self.f, 1.0])

    # ---- 射影と逆射影
    def project(self, rel: np.ndarray) -> np.ndarray:
        """先端から rel = (前, 左, 上) [m] にある点の画素 (u, v)。"""
        p = self.tip_cam() + self.axes() @ np.asarray(rel, float)
        return np.array([self.cx + self.f * p[0] / p[2], self.cy + self.f * p[1] / p[2]])

    def locate(self, u: float, v: float, dz: float) -> tuple[float, float]:
        """画素 (u, v) の点が、先端より dz [m] (上が正) の水平面にあるとき、先端から見た位置 (前 m, 左 m)。"""
        r = np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0])
        m, t0 = self.axes(), self.tip_cam()
        # rel = m.T @ (s*r - t0) で、rel.z = dz となる s を求める
        mz = m[:, 2]                   # m.T の 3 行目 = 各カメラ軸の z 成分
        s = (dz + mz @ t0) / (mz @ r)
        rel = m.T @ (s * r - t0)
        return float(rel[0]), float(rel[1])

    # ---- 保存
    def save(self) -> None:
        PATH.parent.mkdir(exist_ok=True)
        PATH.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls) -> "Geometry":
        if not PATH.exists():
            return cls()
        return cls(**json.loads(PATH.read_text()))


def fit(observations: list[tuple[np.ndarray, tuple[float, float]]], bean_z: float, base: Geometry | None = None,
        bean0: tuple[float, float] | None = None, free_beta: bool = True) -> tuple[Geometry, np.ndarray, tuple[float, float]]:
    """observations: [(手先の位置 (x, y, z) [m], 大豆の画素 (u, v))]。大豆は世界で動かない (高さは bean_z)。
    未知数: カメラの傾き a、回転 b、先端の奥行き zt、大豆の位置 (bx, by)。戻り値 (Geometry, 残差 [画素]、大豆の位置)。"""
    from scipy.optimize import least_squares

    g0 = base or Geometry()
    tips = np.array([o[0] for o in observations], float)
    pix = np.array([o[1] for o in observations], float)
    if bean0 is None:
        bean0 = (float(tips[0][0]), float(tips[0][1]))

    def model(q):
        g = Geometry(g0.f, g0.cx, g0.cy, g0.tip_u, g0.tip_v, q[2], q[0], q[1] if free_beta else 0.0)
        out = [g.project(np.array([q[3], q[4], bean_z]) - t) for t in tips]
        return g, np.array(out)

    def resid(q):
        return (model(q)[1] - pix).ravel()

    best = None
    for a0 in np.radians([-60, -40, -20, 0, 20, 40]):     # 傾きの初期値を振って、局所解を避ける
        q0 = np.array([a0, 0.0, 0.14, bean0[0], bean0[1]])
        try:
            r = least_squares(resid, q0, bounds=([-1.4, -0.6, 0.05, -1, -1], [1.4, 0.6, 0.4, 1, 1]))
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    g, proj = model(best.x)
    return g, (proj - pix), (float(best.x[3]), float(best.x[4]))
