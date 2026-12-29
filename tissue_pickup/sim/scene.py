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
TINE_GROUP = 2                            # 前面カメラにだけ描く (手首カメラの画像には、実機の手と爪を貼るので、重ねない)
PLATE_RGBA = (0.80, 0.81, 0.82, 1.0)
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


def hand_mask(shape: tuple = (480, 640)) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for poly in HAND_POLYS:
        cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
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
        if (((c * dx + s_ * dy) / (p["ab"][0] - 0.02)) ** 2 + ((-s_ * dx + c * dy) / (p["ab"][1] - 0.02)) ** 2) > 1:
            continue                                         # 皿の縁の外 (縁から 2cm 内側まで)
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


def build(plates: dict | None = PLATES, beans: list[tuple[float, ...]] = (), servo: tuple[float, float] | None = None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_string(sim._urdf_xml())
    spec.compiler.discardvisual = False
    spec.visual.headlight.ambient = [0.55, 0.55, 0.55]     # 影の少ない、均一な明るさ (実機の室内の画像に近づける)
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
        pl = world.add_geom(name=f"plate_{name}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[1.0, (top - floor_z) / 2, 0],
                            pos=[*p["xy"], floor_z + (top - floor_z) / 2], rgba=PLATE_RGBA)
        pl.size = [1.0, (top - floor_z) / 2, 0.0]
        # 楕円は、円柱を x, y 方向に伸ばして作る (MuJoCo の geom は、伸ばせないので、mesh の代わりに、楕円体を平らにして使う)
        pl.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
        pl.size = [a, b, (top - floor_z) / 2]
        pl.quat = [np.cos(np.radians(p["yaw"]) / 2), 0, 0, np.sin(np.radians(p["yaw"]) / 2)]
        pl.contype = pl.conaffinity = 0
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
    pos_f, R_f = front_pose((*FRONT["pos"], np.radians(FRONT["yaw"]), np.radians(FRONT["pitch"])))
    fq = np.zeros(4)
    mujoco.mju_mat2Quat(fq, R_f.reshape(-1))
    fc = world.add_camera(name="front", pos=list(pos_f), quat=list(fq))
    fc.fovy = float(np.degrees(2 * np.arctan(IMG_H / 2 / FRONT["f"])))
    if servo is not None:
        sim.add_actuators(spec, {j: servo[0] for j in kin.ARM_JOINTS}, {j: servo[1] for j in kin.ARM_JOINTS})
    return spec.compile()
