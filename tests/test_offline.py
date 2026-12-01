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


def main() -> None:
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
    image = np.zeros((480, 640, 3), np.uint8)
    detect.localize_tissue = lambda: ({"detected": True, "base_xyz": spot, "base_error": None}, image)
    detect.floor_status = lambda: ("clear", "床の上にティッシュは検出されません")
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
