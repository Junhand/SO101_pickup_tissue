"""
ロボット・カメラ・LLM を偽物にして、掴む手順が最後まで進むかを確かめる。

    python tests/test_offline.py
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from tissue_pickup.llm import client
from tissue_pickup.picking import correction, runner
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import camera, detect
from tissue_pickup.vision import wrist


class FakeRobot:
    """指令どおりに動く腕。爪は 10 より閉じられない (物を挟んでいる)。"""

    def __init__(self, rest: dict):
        self.q = {**rest, "gripper": 2.0}
        self.lowest = 1.0

    def get_observation(self) -> dict:
        image = np.zeros((480, 640, 3), np.uint8)
        return {**{f"arm_{j}.pos": v for j, v in self.q.items()}, "wrist": image, "front": image}

    def send_action(self, action: dict) -> None:
        for j in self.q:
            self.q[j] = action[f"arm_{j}.pos"]
        self.q["gripper"] = max(self.q["gripper"], 10.0) if self.q["gripper"] < 10 else self.q["gripper"]
        self.lowest = min(self.lowest, kin.pose_of(self.q)["z"])


def test_new_sensors() -> None:
    """LiDAR の侵入判定、床との交点、Pi の配信形式。"""
    import json
    import sys

    from tissue_pickup import safety
    from tissue_pickup.vision import handeye

    cfg = {**safety.settings(), "yaw_deg": 0.0, "sector_deg": [-70, 70], "stop_radius_m": 0.5, "min_range_m": 0.12, "ignore_deg": [[40, 50]]}
    ang, rng = np.array([0.0, 45.0, 120.0, -30.0]), np.array([0.4, 0.3, 0.2, 0.9])
    assert safety.intrusion(ang, rng, cfg) == (0.4, 0.0)      # 45 度は無視範囲、120 度は範囲外、-30 度は遠い
    assert safety.intrusion(ang, np.array([0.05, 0.3, 0.2, 0.9]), cfg) is None   # 0.05m は車体として無視

    # カメラ座標 = 土台座標 (x 前, y 左, z 上) を (右, 下, 前) に並べ替えた配置で、真下 0.3m・高さ 0.3m の所から見下ろす
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float).tolist()  # base = R @ cam + t
    calib = {"R": R, "t": [0.2, 0.0, handeye.FLOOR_Z + 0.3]}
    intr = {"ppx": 320, "ppy": 240, "fx": 600, "fy": 600}
    xyz = handeye.floor_point_camera(320, 240, intr, calib, 0.004)  # 光軸 (前方) は床に向かない → None
    assert xyz is None
    calib["R"] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float).tolist()  # 真下を向くカメラ (光軸 = 下)
    xyz = handeye.floor_point_camera(320, 240, intr, calib, 0.004)
    base = handeye.camera_to_base(xyz, calib)
    assert abs(base[2] - (handeye.FLOOR_Z + 0.004)) < 1e-3 and abs(base[0] - 0.2) < 1e-3, base

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pi"))
    import sensor_server

    parts = sensor_server.pack({"ok": True}, {"color": np.zeros((2, 3, 3), np.uint8), "depth": np.ones((2, 3), np.uint16)})
    head = json.loads(parts[0])
    assert [s["name"] for s in head["streams"]] == ["color", "depth"] and len(parts) == 3
    print("✅ センサーの単体テスト成功")


def main() -> None:
    test_new_sensors()
    tmp = Path(tempfile.mkdtemp())
    cfg = arm_control.ArmConfig()
    cfg.stop_file = str(tmp / "STOP")
    lifted = kin.ik(0.22, 0.0, runner.HOVER_Z, runner.PITCH, 0.0)
    motion = [{"t": i / 30, "joints": {**{f"{j}.pos": lifted[j] + (cfg.rest[j] - lifted[j]) * i / 90
                                          for j in kin.ARM_JOINTS},
                                       "gripper.pos": 2.0 if i < 45 else 50.0}} for i in range(91)]
    (tmp / "drop.json").write_text(json.dumps(motion))
    cfg.motion_path = str(tmp / "drop.json")
    correction.POINTS_PATH = tmp / "points.json"

    robot, clock = FakeRobot(cfg.rest), [0.0]
    arm = arm_control.Arm(robot, cfg, clock=lambda: clock[0],
                          sleep=lambda s: clock.__setitem__(0, clock[0] + max(s, 1e-3)))
    spot = [0.22, 0.0, round(runner.GRASP_Z, 3)]
    wrist.image = lambda robot=None: np.zeros((480, 640, 3), np.uint8)
    image = np.zeros((480, 640, 3), np.uint8)
    detect.localize_tissue = lambda *a, **k: ({"detected": True, "base_xyz": spot, "base_error": None}, image)
    detect.floor_status = lambda *a, **k: ("clear", "掴んだ場所に大豆は検出されません")
    camera.fetch_frame = lambda *a, **k: {"ir": np.zeros((480, 640), np.uint8)}
    answers = [{"ok": True}, {"action": "descend"}, {"holding": True}]
    client.ask_json = lambda *a, **k: answers.pop(0)

    pick = runner.Runner(arm, "", "", auto=True)
    pick.fast = True
    result = pick.pick_one()
    assert result == "success", result
    assert not answers, answers
    assert robot.lowest >= cfg.z_min - 0.01, robot.lowest
    assert arm._folded(arm._vec(arm.measured()))
    print("\n✅ テスト成功: 測定 → 確認 → 掴む → 箱へ落とす → 静止姿勢")


if __name__ == "__main__":
    main()
