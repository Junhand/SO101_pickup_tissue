"""
kinematics.py — SO-101 の順運動学と逆運動学 (NumPy のみ)。

関節値は LeRobot の度 (use_degrees=True: 可動範囲の中央が 0)。URDF so101_new_calib の定義と同じ考え方なので
そのまま使うが、個体の校正誤差 (数度・約 1cm の可能性) は補正していない。

座標は腕の土台 (URDF base_link) 基準 [m]: x=前, y=左, z=上。手先は URDF の gripper_frame_link
(固定側の爪の先端付近)。pitch は爪の向きの下向き角度 (90 = 真下)。roll は wrist_roll の関節値 [度]。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET


import numpy as np

from tissue_pickup import config

URDF_PATH = config.ROOT / "assets" / "so101_new_calib.urdf"
TIP_LINK = "gripper_frame_link"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
IK_JOINTS = ARM_JOINTS[:4]  # wrist_roll は指定値を使う


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _load_chain(path: Path) -> list[dict]:
    joints = {}
    for j in ET.parse(path).getroot().findall("joint"):
        origin, axis, limit = j.find("origin"), j.find("axis"), j.find("limit")
        T = np.eye(4)
        T[:3, :3] = _rpy(*(float(v) for v in origin.get("rpy").split()))
        T[:3, 3] = [float(v) for v in origin.get("xyz").split()]
        joints[j.find("child").get("link")] = {
            "name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"), "origin": T,
            "axis": np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else None,
            "limit": (np.degrees(float(limit.get("lower"))), np.degrees(float(limit.get("upper"))))
            if limit is not None else None,
        }
    chain, link = [], TIP_LINK
    while link in joints:
        chain.append(joints[link])
        link = joints[link]["parent"]
    return chain[::-1]


_CHAIN = _load_chain(URDF_PATH)
LIMITS = {j["name"]: j["limit"] for j in _CHAIN if j["type"] == "revolute"}


def fk(q_deg: dict) -> np.ndarray:
    """関節角 [度] → 手先の 4x4 同次変換。"""
    T = np.eye(4)
    for j in _CHAIN:
        T = T @ j["origin"]
        if j["type"] == "revolute":
            th = np.radians(float(q_deg[j["name"]]))
            x, y, z = j["axis"]
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            M = np.eye(4)
            M[:3, :3] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
            T = T @ M
    return T


def pitch_of(T: np.ndarray, pan_deg: float) -> float:
    """爪の向き (手先 z 軸) の下向き角度。腕の鉛直面内で測るので、真下を超える (>90) 向きも区別する。"""
    approach = T[:3, 2]
    forward = np.array([np.cos(np.radians(-pan_deg)), np.sin(np.radians(-pan_deg)), 0.0])  # +pan は -y 側を向く
    return float(np.degrees(np.arctan2(-approach[2], approach @ forward)))


def pose_of(q_deg: dict) -> dict:
    T = fk(q_deg)
    return {"x": float(T[0, 3]), "y": float(T[1, 3]), "z": float(T[2, 3]),
            "pitch": pitch_of(T, float(q_deg["shoulder_pan"])), "roll": float(q_deg["wrist_roll"])}


class IKError(ValueError):
    pass


def ik(x: float, y: float, z: float, pitch: float = 85.0, roll: float = 0.0, q_seed: dict | None = None,
       pos_tol: float = 0.001, pitch_tol: float = 1.0) -> dict:
    """手先位置と下向き角度 → 関節角 [度]。可動範囲内の解が無ければ IKError。
    q_seed があれば、それに近い解を優先する。"""
    target = np.array([x, y, z], dtype=float)
    if not np.all(np.isfinite([x, y, z, pitch, roll])):
        raise IKError("目標が数値ではありません")
    if not LIMITS["wrist_roll"][0] <= roll <= LIMITS["wrist_roll"][1]:
        raise IKError(f"roll={roll} が可動範囲外です")
    lo = np.array([LIMITS[j][0] for j in IK_JOINTS])
    hi = np.array([LIMITS[j][1] for j in IK_JOINTS])
    pan0 = -np.degrees(np.arctan2(y, max(x - 0.039, 1e-6)))  # 肩の回転軸は土台原点の少し前
    seeds = []
    if q_seed:
        seeds.append(np.array([q_seed[j] for j in IK_JOINTS], dtype=float))
    seeds += [np.array([pan0, a, b, c], dtype=float) for a in (-30.0, 20.0, 60.0)
              for b in (-60.0, 0.0, 60.0) for c in (20.0, 75.0)]

    def residual(v):
        q = dict(zip(IK_JOINTS, v), wrist_roll=roll)
        T = fk(q)
        dp = (pitch_of(T, v[0]) - pitch + 180.0) % 360.0 - 180.0
        return np.append(T[:3, 3] - target, np.radians(dp) * 0.1)  # 10cm の腕で角度を長さに換算

    solutions = []
    for seed in seeds:
        v = np.clip(seed, lo, hi)
        r, damping = residual(v), 1e-3
        for _ in range(60):
            jac = np.stack([(residual(v + np.eye(4)[i] * 0.01) - r) / 0.01 for i in range(4)], axis=1)
            step = np.linalg.solve(jac.T @ jac + damping * np.eye(4) * 1e-4, -jac.T @ r)
            v_new = np.clip(v + np.clip(step, -15, 15), lo, hi)
            r_new = residual(v_new)
            if np.linalg.norm(r_new) < np.linalg.norm(r):
                v, r, damping = v_new, r_new, damping * 0.5
            else:
                damping *= 4.0
            if np.linalg.norm(r) < 2e-4 or damping > 1e6:
                break
        if np.linalg.norm(r[:3]) <= pos_tol and abs(np.degrees(r[3] / 0.1)) <= pitch_tol:
            solutions.append(v)
            if q_seed is not None and len(solutions) == 1 and np.max(np.abs(v - seeds[0])) < 25:
                break
    if not solutions:
        raise IKError(f"届きません: x={x:.3f} y={y:.3f} z={z:.3f} pitch={pitch:.0f} (可動範囲内の解なし)")
    ref = seeds[0]
    best = min(solutions, key=lambda v: float(np.sum((v - ref) ** 2)))
    return {**{j: float(val) for j, val in zip(IK_JOINTS, best)}, "wrist_roll": float(roll)}
