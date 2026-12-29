"""
robot.py — 実機 (LeRobot の LeKiwiClient) の代わりに、MuJoCo の腕を動かす。

Arm (tissue_pickup/robot/arm.py) へ、robot として渡す。Arm の経路計画・IK・安全の検査は、実機と同じコードが動く。
- 時間は、シミュレーターの時間 (sim_clock / sim_sleep)。待つ (sleep) と、その分だけ物理が進む。実時間は、かからない。
- サーボは、位置アクチュエータ + 指令の遅れ。値は、実機の記録 (scripts/sim_replay.py --tune) に合わせた。
- グリッパーは、1 次遅れ。何も挟まない下限は、arm.gripper_empty_closed。豆を挟む接触は、まだない。
- 衝突 (床、皿、自己) は、まだない (メッシュを足したあと、段階 E で入れる)。
使うには、環境変数 SO101_SIM=1 を付けて、ふだんのスクリプトを動かす (connection.connect が、これを返す)。
"""

from __future__ import annotations

import numpy as np

import mujoco

from tissue_pickup.robot import kinematics as kin
from tissue_pickup.robot.arm import ArmConfig
from tissue_pickup.sim import model as sim

SERVO_KP, SERVO_KV, SERVO_DELAY = 16.0, 0.4, 0.18   # 実機の記録 6 本で RMS 1.3 度 (README の「シミュレーションの実装」)
GRIPPER_DELAY, GRIPPER_TAU = 0.10, 0.10              # グリッパーの指令の遅れと、1 次遅れの時定数 [s] (実機の bean_* 記録 27 本で RMS 0.54)


class SimRobot:
    sim = True

    def __init__(self, kp: float = SERVO_KP, kv: float = SERVO_KV, delay: float = SERVO_DELAY, cfg: ArmConfig | None = None):
        cfg = cfg or ArmConfig.load()
        self.cfg, self.delay = cfg, delay
        self.model = sim.load_actuated({j: kp for j in kin.ARM_JOINTS}, {j: kv for j in kin.ARM_JOINTS})
        self.data = mujoco.MjData(self.model)
        self.adr = [self.model.joint(j).qposadr[0] for j in kin.ARM_JOINTS]
        q0 = {j: float(cfg.rest[j]) for j in kin.ARM_JOINTS}
        sim.set_joints(self.model, self.data, q0)
        self.t = 0.0
        self.gripper = float(cfg.gripper_empty_closed)   # 静止姿勢では、爪は閉じている (実機: 約 3.6)
        self._cmds: list[tuple[float, np.ndarray, float]] = [(-1e9, np.radians([q0[j] for j in kin.ARM_JOINTS]), self.gripper)]
        self.data.ctrl[:] = self._cmds[0][1]

    # Arm が使う時計。待つと、その分だけ物理が進む
    def sim_clock(self) -> float:
        return self.t

    def sim_sleep(self, seconds: float) -> None:
        dt, end = self.model.opt.timestep, self.t + max(float(seconds), 0.0)
        while self.t < end - 1e-12:
            step = min(dt, end - self.t)
            active = [c for c in self._cmds if c[0] <= self.t - self.delay][-1]
            self.data.ctrl[:] = active[1]
            grip_cmd = [c for c in self._cmds if c[0] <= self.t - GRIPPER_DELAY][-1][2]
            mujoco.mj_step(self.model, self.data)
            floor = float(self.cfg.gripper_empty_closed)
            target = max(grip_cmd, floor)
            self.gripper += (target - self.gripper) * (1 - np.exp(-step / GRIPPER_TAU))
            self.t += step
        # 古い指令を捨てる。いま有効な指令 (遅れの分だけ前の最後のもの) は残す
        n = sum(1 for c in self._cmds if c[0] <= self.t - self.delay)
        self._cmds = self._cmds[max(n - 1, 0):]   # (グリッパーの遅れは、腕より短いので、同じ長さだけ残せば足りる)

    # LeRobot のロボットと同じ窓口
    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def get_observation(self) -> dict:
        obs = {f"arm_{j}.pos": float(np.degrees(self.data.qpos[a])) for j, a in zip(kin.ARM_JOINTS, self.adr)}
        obs["arm_gripper.pos"] = float(self.gripper)
        return obs

    def send_action(self, action: dict) -> dict:
        ctrl = np.radians([float(action[f"arm_{j}.pos"]) for j in kin.ARM_JOINTS])
        self._cmds.append((self.t, ctrl, float(action["arm_gripper.pos"])))
        return action

    def tip(self) -> dict:
        return kin.pose_of({j: float(np.degrees(self.data.qpos[a])) for j, a in zip(kin.ARM_JOINTS, self.adr)})
