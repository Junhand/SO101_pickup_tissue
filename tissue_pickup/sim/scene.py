"""
scene.py — 場面 (床、皿、豆) と、手首カメラを足した MuJoCo のモデル。

座標は腕の土台基準 [m]: x=前、y=左、z=上。床の高さは config の floor_z。
皿の位置・大きさは、実測せず、実機の手首カメラの基準画像 (output/sim_ref/) から推定した値 (scripts/sim_fit_plates.py)。
手首カメラは、爪 (手先) に固定。位置と向きは、既存の校正 (data/wrist_geometry.json) と WristMarker から。
"""

from __future__ import annotations

import json

import cv2
import mujoco
import numpy as np

from tissue_pickup import config
from tissue_pickup.picking import wrist_grasp as wg
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.sim import model as sim
from tissue_pickup.vision.wrist_mark import WristMarker

IMG_W, IMG_H = 640, 480
FLOOR_RGBA = (0.55, 0.38, 0.22, 1.0)       # 木目の床 (平均の色)
WALL_RGBA = (0.42, 0.30, 0.19, 1.0)        # 背景の壁 (前面カメラの上側。実機は、木の壁と、台)
TINE_RGBA = (0.62, 0.64, 0.66, 1.0)        # ピンセット (金属)
TINE_R, TINE_LEN = 0.0006, 0.14           # ピンセットの 2 本の脚: 半径 [m]、先端から上へ伸びる長さ [m] (見た目だけ。衝突なし)
TINE_SEP_CLOSED, TINE_SEP_HOLD, TINE_SEP_OPEN = 0.0013, 0.0071, 0.013      # 2 本の脚の、中心どうしの間隔 [m]: 閉じた (脚が接する)、豆を挟んだ (実機の写真: 19 画素 = 約 7.1mm)、開いた (13mm)
TINE_OPEN_HALF = 0.0065                   # 開いたとき (隙間 13mm)、2 本は、手先の基準点の、左右 6.5mm (実機の校正で、基準点は、開いた 2 本の中間)。固定の脚は、左 (-)、動く脚は、右 (+) から、左へ閉じる
TINE_GROUP = 2                            # 前面カメラにだけ描く (手首カメラの画像には、実機の手と爪を貼るので、重ねない)
RIM_BASE = 0.78                           # 皿の底 (平ら) の半軸 / 外側の半軸
RIM_PROFILE = tuple((r, 0.0085 + 0.0075 * ((r - RIM_BASE) / (1.0 - RIM_BASE)) ** 2) for r in np.linspace(RIM_BASE, 1.0, 14)[1:])   # 縁の立ち上がり: 皿の底 (8.5mm、半径は RIM_BASE) から、外縁 (16mm) まで、なだらかに (2 次曲線)。以前は 21mm の厚い壁に見えた
RIM_N, RIM_R = 64, 0.0042                  # 輪を作る円柱の数と半径 (薄く)
PLATE_RGBA = (0.97, 0.97, 0.97, 1.0)
BEAN_RGBA = (0.78, 0.66, 0.44, 1.0)
BEAN_AXES = (0.0045, 0.0038, 0.0033)       # 大豆の半軸 [m] (長さ 約 9mm、幅 7.6mm、厚み 6.6mm。BEAN_MM=8 に合わせた)

SCENE_PATH = config.ROOT / "assets" / "sim_scene.json"      # scripts/sim_fit_plates.py が書く

# 皿: 中心 (x, y)、半軸 (a: x 方向, b: y 方向)、向き yaw [度]。天面の高さ = 床 + SURFACE_H
PLATES = {
    "left": {"xy": (0.215, 0.085), "ab": (0.135, 0.135), "yaw": 0.0},
    "right": {"xy": (0.20, -0.17), "ab": (0.14, 0.10), "yaw": 0.0},
}
# 前面カメラ (RealSense D435、15° の下向きマウント) の、カラーレンズの位置と向き。**3D モデルの設計値で、実測ではない**
# (取り付けの資料 camera_mounting.md): 資料の座標は、腕の土台の回転軸の真下の床が原点 (x=前、y=左、z=上) → こちらの base_link へ変換する。
#   x = 回転軸の x (URDF の shoulder_pan の origin: 0.0388) + 資料の X、y = 資料の Y、z = floor_z + 資料の Z。
PAN_AXIS_X = 0.0388
FRONT = {"pos": (PAN_AXIS_X + 0.075, 0.0325, config.FLOOR_Z + 0.0505), "yaw": 0.0, "pitch": -15.0, "f": 607.0}
if SCENE_PATH.exists():
    _d = json.loads(SCENE_PATH.read_text())
    PLATES = {k: {"xy": tuple(v["xy"]), "ab": tuple(v["ab"]), "yaw": v["yaw"]} for k, v in _d["plates"].items()}
    FRONT = {**FRONT, **_d.get("front", {})}


# 手 (カメラに固定で、どの姿勢でも、同じ画素) の領域 (640x480 の画素)。爪を開いた状態の画像から、手で作った多角形。
HAND_POLYS = [
    [(128, 480), (160, 400), (268, 218), (290, 205), (352, 205), (376, 228), (396, 300), (402, 336), (430, 352), (445, 420), (440, 480)],   # 手の白い箱
    [(396, 305), (430, 318), (498, 328), (492, 448), (420, 456), (405, 400)],                                                         # 黒いサーボと配線
]
HAND_LINES = [[(342, 125), (346, 165), (351, 208)], [(376, 125), (380, 200), (392, 262), (400, 332)]]                                 # ピンセットの 2 本の爪
HAND_LINE_W = 9


def hand_mask(shape: tuple = (480, 640), tines: bool = True) -> np.ndarray:
    """手 (箱) と爪の領域。tines=False なら、爪 (2 本) を含めない (シミュレーターが、細い線で、描き直すため)。"""
    m = np.zeros(shape, np.uint8)
    for poly in HAND_POLYS:
        cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    if tines:
        for line in HAND_LINES:
            cv2.polylines(m, [np.array(line, np.int32)], False, 1, HAND_LINE_W)
    return m.astype(bool)


def camera_pose() -> tuple[np.ndarray, np.ndarray]:
    """手先の座標での、手首カメラの位置と、MuJoCo のカメラ (x=右、y=上、-z=前) の向き (3x3、列 = 軸)。"""
    m = WristMarker()
    A = m.A_in_hand                                          # 行 = カメラ軸 (x=右、y=下、z=光軸) を、手先の座標で
    R = np.stack([A[0], -A[1], -A[2]], axis=1)
    return m.cam_in_hand, R


def scatter_beans(rng: np.random.Generator, n: int, center: tuple[float, float], sigma: float, min_gap: float = 0.0075,
                  plate: str = "left") -> list[tuple[float, float, float]]:
    """皿の上に、豆を n 粒、ガウス分布の山で置く (豆どうしは min_gap [m] より近づけない)。[(x, y, 向き [度])]。"""
    p = PLATES[plate]
    out: list[tuple[float, float, float]] = []
    for _ in range(n * 200):
        if len(out) >= n:
            break
        x, y = rng.normal(center[0], sigma), rng.normal(center[1], sigma)
        c, s_ = np.cos(np.radians(p["yaw"])), np.sin(np.radians(p["yaw"]))
        dx, dy = x - p["xy"][0], y - p["xy"][1]
        if (((c * dx + s_ * dy) / (p["ab"][0] * RIM_BASE)) ** 2 + ((-s_ * dx + c * dy) / (p["ab"][1] * RIM_BASE)) ** 2) > 1:
            continue                                         # 皿の底 (平らな部分) の外
        if any(np.hypot(x - ox, y - oy) < min_gap for ox, oy, _ in out):
            continue
        out.append((float(x), float(y), float(rng.uniform(0, 180))))
    return out


def front_pose(p) -> tuple[np.ndarray, np.ndarray]:
    """前面カメラの位置と、MuJoCo のカメラの向き (3x3、列 = x 右、y 上、-z 前)。p = (x, y, z, yaw [rad], pitch [rad])。"""
    x, y, z, yaw, pitch = p
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return np.array([x, y, z]), np.stack([right, up, -f], axis=1)


SEARCH_VIEW = (0.20, 0.06, 0.05)                     # pick_beans の探す姿勢
VIEW_PX = ((130, 520), (45, 175))                    # 探す姿勢の手首カメラの画像で、豆の山の中心が入る範囲 (u, v)。端は検出で捨てられる


def jitter_plates(rng: np.random.Generator, plates: dict | None = None, amount: float = 0.01) -> tuple[dict, dict]:
    """皿の位置を、皿ごとに、水平方向 ±amount [m] ずらす (実機の皿の位置の、不確かさと、置き直しの幅)。(ずらした皿, ずれ量 [m])。"""
    plates = plates or PLATES
    out, shift = {}, {}
    for name, p in plates.items():
        d = rng.uniform(-amount, amount, 2)
        out[name] = {**p, "xy": (p["xy"][0] + float(d[0]), p["xy"][1] + float(d[1]))}
        shift[name] = [round(float(d[0]), 4), round(float(d[1]), 4)]
    return out, shift


def random_pile(rng: np.random.Generator, plate: str = "left", plates: dict | None = None, reach_x: tuple = (0.15, 0.34), reach_y: tuple = (-0.12, 0.15)) -> tuple[list[tuple[float, float, float]], dict]:
    """左の皿の上の、探す姿勢のカメラに写り、腕が届く範囲に、豆の山を作る。(豆 [(x, y, 向き)], 山の情報)。
    山の位置・広がり・粒数は、ランダム。4 割は、密な山 (豆がほぼ接する。粒数が多く、狭い)。実機の山は、豆が接して、重なる。
    シミュレーターの豆は、1 層だけ (重なって積もらない)。"""
    p = (plates or PLATES)[plate]
    marker = WristMarker()
    q = kin.ik(*SEARCH_VIEW, 90.0, 0.0)
    z = config.FLOOR_Z + wg.SURFACE_H + BEAN_AXES[2]
    c, s_ = np.cos(np.radians(p["yaw"])), np.sin(np.radians(p["yaw"]))
    for _ in range(1000):
        x, y = rng.uniform(*reach_x), rng.uniform(*reach_y)
        dx, dy = x - p["xy"][0], y - p["xy"][1]
        u, v, _ = marker.project(q, np.array([x, y, z]))
        in_view = VIEW_PX[0][0] <= u <= VIEW_PX[0][1] and VIEW_PX[1][0] <= v <= VIEW_PX[1][1]
        if in_view and ((c * dx + s_ * dy) / (p["ab"][0] * RIM_BASE * 0.9)) ** 2 + ((-s_ * dx + c * dy) / (p["ab"][1] * RIM_BASE * 0.9)) ** 2 <= 1:
            dense = bool(rng.random() < 0.4)
            n = int(rng.integers(40, 71)) if dense else int(rng.integers(10, 46))
            sigma = float(rng.uniform(0.008, 0.015)) if dense else float(rng.uniform(0.012, 0.035))
            gap = float(rng.uniform(0.0070, 0.0078)) if dense else float(rng.uniform(0.0075, 0.0105))
            beans = scatter_beans(rng, n, (x, y), sigma, min_gap=gap, plate=plate)
            return beans, {"dense": dense, "n_target": n, "n": len(beans), "sigma": round(sigma, 4), "min_gap": round(gap, 4), "center": [round(float(x), 3), round(float(y), 3)]}
    raise RuntimeError("皿の上の、腕が届く範囲に、豆を置けません (皿の位置を確認してください)")


def build(plates: dict | None = PLATES, beans: list[tuple[float, ...]] = (), servo: tuple[float, float] | None = None,
          front: dict | None = None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_string(sim._urdf_xml())
    spec.compiler.discardvisual = False
    spec.visual.headlight.ambient = [0.70, 0.70, 0.70]     # 影の少ない、均一な明るさ (実機の室内の画像に近づける)
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    world = spec.worldbody
    floor_z = config.FLOOR_Z
    g = world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.0, 1.0, 0.01], pos=[0.3, 0.0, floor_z - 0.01], rgba=FLOOR_RGBA)
    g.contype = g.conaffinity = 0
    wall = world.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 2.0, 0.6], pos=[1.0, 0.0, floor_z + 0.5], rgba=WALL_RGBA)
    wall.contype = wall.conaffinity = 0
    top = floor_z + wg.SURFACE_H
    for name, p in (plates or {}).items():
        a, b = p["ab"]
        yaw = np.radians(p["yaw"])
        cy_, sy_ = np.cos(yaw), np.sin(yaw)
        h = top - floor_z
        # 皿の底: 平らな楕円 (半軸 = 外側の 0.78 倍)。上面が、豆が乗る高さ (床 + SURFACE_H)
        base = world.add_geom(name=f"plate_{name}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[a * RIM_BASE, b * RIM_BASE, h / 2],
                              pos=[*p["xy"], floor_z + h / 2], rgba=PLATE_RGBA)
        base.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        base.contype = base.conaffinity = 0
        # 縁の立ち上がり: 3 重の輪 (細い円柱の列)。外へ行くほど高い (皿の断面は、浅い鉢)
        for ri, (rf, hh) in enumerate(RIM_PROFILE):
            pts = []
            for k in range(RIM_N + 1):
                th = 2 * np.pi * k / RIM_N
                ex, ey = a * rf * np.cos(th), b * rf * np.sin(th)
                pts.append((p["xy"][0] + cy_ * ex - sy_ * ey, p["xy"][1] + sy_ * ex + cy_ * ey, floor_z + hh))
            for k in range(RIM_N):
                seg = world.add_geom(name=f"plate_{name}_r{ri}_{k}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[RIM_R, 0, 0],
                                     fromto=[*pts[k], *pts[k + 1]], rgba=PLATE_RGBA)
                seg.contype = seg.conaffinity = 0
    for i, b in enumerate(beans):
        x, y = b[0], b[1]
        yaw = np.radians(b[2]) if len(b) > 2 else 0.0
        bg = world.add_geom(name=f"bean_{i}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=list(BEAN_AXES),
                            pos=[x, y, top + BEAN_AXES[2]], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], rgba=BEAN_RGBA)
        bg.contype = bg.conaffinity = 0
    tip = [b for b in spec.bodies if b.name == kin.TIP_LINK][0]
    for name in ("tine_fixed", "tine_move"):
        t = tip.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TINE_R, TINE_LEN / 2, 0], pos=[0, 0, -TINE_LEN / 2], rgba=TINE_RGBA)
        t.group = TINE_GROUP
        t.contype = t.conaffinity = 0
    pos, R = camera_pose()
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.reshape(-1))
    cam = tip.add_camera(name="wrist", pos=list(pos), quat=list(quat))
    cam.fovy = float(np.degrees(2 * np.arctan(IMG_H / 2 / WristMarker().g.f)))
    fp = front or FRONT
    pos_f, R_f = front_pose((*fp["pos"], np.radians(fp["yaw"]), np.radians(fp["pitch"])))
    fq = np.zeros(4)
    mujoco.mju_mat2Quat(fq, R_f.reshape(-1))
    fc = world.add_camera(name="front", pos=list(pos_f), quat=list(fq))
    fc.fovy = float(np.degrees(2 * np.arctan(IMG_H / 2 / fp["f"])))
    if servo is not None:
        sim.add_actuators(spec, {j: servo[0] for j in kin.ARM_JOINTS}, {j: servo[1] for j in kin.ARM_JOINTS})
    return spec.compile()
