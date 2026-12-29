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


def test_wrist_grasp() -> None:
    """手首カメラの画像を擬似的に作り、大豆の近くから、合わせ → 下ろす → 閉じる → 持ち上げる、が収束するかを確かめる。"""
    from tissue_pickup import config as cfgmod
    from tissue_pickup.picking import wrist_grasp as wg
    from tissue_pickup.vision import wrist as wrist_mod

    tmp = Path(tempfile.mkdtemp())
    cfg = arm_control.ArmConfig()
    cfg.battery_check = False
    cfg.stop_file = str(tmp / "STOP")
    robot, clock = FakeRobot(cfg.rest), [0.0]
    arm = arm_control.Arm(robot, cfg, clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + max(s, 1e-3)))
    arm.go_ready()
    surface = cfgmod.FLOOR_Z + 0.008            # 皿の面
    center_z = surface + wg.BEAN_R              # 大豆の中心
    start = kin.pose_of(arm.measured())
    arm.move_tip(0.20, 0.0, cfgmod.FLOOR_Z + 0.07, wg.PITCH, 0.0)
    tip0 = kin.pose_of(arm.measured())
    bean = (tip0["x"] - 0.012, tip0["y"] + 0.008)     # 先端から、後ろ 12mm、左 8mm

    from tissue_pickup.vision import wrist_geometry as geo

    geom = geo.Geometry(zt=0.20, alpha=-0.54, beta=0.12)   # 校正の実測に近い値 (傾き -31°)

    def frame(robot_=None):
        q = arm.measured()
        t = kin.pose_of(q)
        phi = -np.radians(q["shoulder_pan"])
        wx, wy = bean[0] - t["x"], bean[1] - t["y"]          # 世界での、先端からの差
        front, left = wx * np.cos(phi) + wy * np.sin(phi), -wx * np.sin(phi) + wy * np.cos(phi)
        dz = center_z - t["z"]
        px, py = geom.project((front, left, dz))
        s = float(np.hypot(*(geom.project((0, -0.001, dz)) - geom.project((0, 0, dz)))))
        img = np.full((480, 640, 3), 240, np.uint8)
        cv2.ellipse(img, (round(px), round(py)), (round(wg.BEAN_MM * s * 0.5), round(wg.BEAN_MM * s * 0.37)), 0, 0, 360, (150, 190, 215), -1)
        return {"color": img, "depth": None, "source": "fake"}

    import cv2

    wrist_mod.frame = frame
    wg.AIM_FRONT_MM = wg.AIM_LEFT_MM = 0.0                 # 擬似画像には、実機の狙いのずれがない
    wg.GRIP_PX = tuple(geom.project((0.0, 0.0, -wg.CLOSE_ABOVE)))   # 擬似画像では、閉じる点 = 先端の真下
    g = wg.WristGrasp(arm, log=lambda *a: None, save_dir=tmp, geometry=geom)
    arm.cfg.grasp_max, arm.cfg.stall_below = 100.0, 100.0   # 擬似の腕は、物があると 10 で止まる (実機は約 2.5〜3)
    assert g.grasp(), "合わせて掴む流れが完了しませんでした"
    end = kin.pose_of(arm.measured())
    assert end["z"] > center_z + 0.02, end      # 持ち上げた後
    assert robot.q["gripper"] >= 10, robot.q["gripper"]   # 閉じている (擬似の腕は、物があると 10 以下に閉じない)
    # 閉じた位置 (持ち上げ前) は、大豆の真上にあったはず: 持ち上げ後の xy が大豆の位置に近い
    assert abs(end["x"] - bean[0]) < 0.0025 and abs(end["y"] - bean[1]) < 0.0025, (end, bean)
    print("✅ 手首カメラだけの掴み (擬似画像): 合わせて、下ろして、閉じて、持ち上げる")


def test_sim_robot() -> None:
    """MuJoCo の腕 (SimRobot) を、Arm へ渡して、実機と同じ手順で動かせる。"""
    from tissue_pickup.sim.robot import SimRobot

    cfg = arm_control.ArmConfig()
    cfg.stop_file = str(Path(tempfile.mkdtemp()) / "STOP")
    robot = SimRobot(cfg=cfg)
    arm = arm_control.Arm(robot, cfg)
    assert arm.battery_v() is None
    with arm.travel():
        arm.move_tip(0.20, 0.06, 0.05, 90.0, 0.0)
    tip = kin.pose_of(arm.measured())
    assert abs(tip["x"] - 0.20) < 0.01 and abs(tip["y"] - 0.06) < 0.01 and abs(tip["z"] - 0.05) < 0.01, tip   # travel() は仕上げの許容が緩い
    assert arm.set_gripper(cfg.gripper_open)["holding"] is None
    closed = arm.set_gripper(0.0)
    assert closed["holding"] is False and closed["measured"] <= cfg.gripper_empty_closed + 0.5, closed   # 空で閉じる
    assert robot.sim_clock() > 1.0
    print("✅ シミュレーターの腕: Arm の move_tip と set_gripper が、実機と同じコードで動く")


def main() -> None:
    test_new_sensors()
    test_wrist_grasp()
    test_sim_robot()
    tmp = Path(tempfile.mkdtemp())
    cfg = arm_control.ArmConfig()
    cfg.battery_check = False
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
