"""
model.py — SO-101 の URDF を MuJoCo に読み込む。

メッシュ (STL) は、リポジトリに入っていない。段階 A (手先位置の照合) は形が要らないので、
メッシュを参照する <visual> / <collision> を取り除いて読む。形が要る段階 (カメラの描画、衝突確認) で、STL を足す。
関節の角度は、実機と同じ LeRobot の度 (可動範囲の中央が 0)。URDF のラジアンと同じ向き・原点。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from tissue_pickup.robot import kinematics as kin

ARM_JOINTS = kin.ARM_JOINTS + ("gripper",)


def load(strip_meshes: bool = True) -> mujoco.MjModel:
    root = ET.parse(kin.URDF_PATH).getroot()
    if strip_meshes:
        for link in root.findall("link"):
            for tag in ("visual", "collision"):
                for e in link.findall(tag):
                    if e.find("geometry/mesh") is not None:
                        link.remove(e)
    ext = ET.SubElement(root, "mujoco")
    ET.SubElement(ext, "compiler", {"fusestatic": "false", "discardvisual": "false", "balanceinertia": "true"})
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def set_joints(model: mujoco.MjModel, data: mujoco.MjData, q_deg: dict) -> None:
    for name, deg in q_deg.items():
        data.qpos[model.joint(name).qposadr[0]] = np.radians(float(deg))
    mujoco.mj_forward(model, data)


def tip_pose(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """手先 (gripper_frame_link) の、土台基準の 4x4 同次変換。"""
    b = model.body(kin.TIP_LINK)
    T = np.eye(4)
    T[:3, :3] = data.xmat[b.id].reshape(3, 3)
    T[:3, 3] = data.xpos[b.id]
    base = model.body("base_link")
    Tb = np.eye(4)
    Tb[:3, :3] = data.xmat[base.id].reshape(3, 3)
    Tb[:3, 3] = data.xpos[base.id]
    return np.linalg.inv(Tb) @ T
