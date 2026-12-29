"""
arm.py — LeKiwi の腕を、手先の目標で安全に動かす (Mac 側のみ。Pi は変更しない)。

* 経路は動く前にすべて逆運動学と検査にかけ、通らなければ何も動かさない。
* Pi のサーボは P=16 で数度のずれが残るので、停止時に「指令 = 目標 + 積分補正 (±6度まで)」でずれを詰める。
* 追従のずれが大きい、床の下限を割る場合は止めて、実測姿勢を保持する。
* 力や負荷は Pi から届かないので、接触の検出は位置のずれだけに頼る簡易なもの。

録画した動作 (data/drop_motion.json) は「持ち上げた後、背面の箱へ落とす」区間 (drop_to_box) だけで使う。
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from tissue_pickup import battery, config
from tissue_pickup.robot import kinematics as kin

ALL_JOINTS = (*kin.ARM_JOINTS, "gripper")


@dataclass
class ArmConfig:
    # 静止 (折りたたみ) 姿勢 [度]
    rest: dict = field(default_factory=lambda: {
        "shoulder_pan": -9.1, "shoulder_lift": -102.2, "elbow_flex": 96.4, "wrist_flex": 73.9, "wrist_roll": 3.2})
    ready: dict = field(default_factory=lambda: {"x": 0.22, "y": 0.0, "z": 0.08, "pitch": 80.0, "roll": 0.0})
    # 展開・収納の中間姿勢 (自分自身への衝突を避ける。出典: robotics-antigravity-plugin の so101-bringup)
    pre_park: dict = field(default_factory=lambda: {
        "shoulder_pan": -9.1, "shoulder_lift": -48.0, "elbow_flex": 48.0, "wrist_flex": 20.0, "wrist_roll": 0.0})
    gripper_open: float = 51.0
    gripper_closed: float = 0.0        # 閉じる指令。ピンセットは先端が合った後も、さらに閉じる指令を出して、確実に合わせる
    gripper_min: float = 0.0           # 爪への指令の下限
    gripper_empty_closed: float = 1.5  # 何も挟まず閉じたときの実測値 (config.json で設定する)
    grasp_margin: float = 1.5          # 空閉じの値よりこれ以上開いて止まれば「何か挟んでいる可能性」(実測で調整)
    squeeze: float = 2.0               # 接触位置からさらに閉じる量 (押し込み)。全閉まで締め続けない
    lost_drop: float = 2.0             # 持ち上げ後、接触時よりこれ以上閉じていたら「落とした/潰れた」
    stall_below: float = 100.0         # グリッパーの実測がこれ未満のときだけ、接触 (止まった) と判定する。速く閉じると、動き出しの遅れを接触と誤る
    grasp_max: float = 100.0           # 挟んでいるときの実測の上限 (これ以上開いていれば、閉じ切れていない)
    close_rate: float = 25.0           # 閉じる速さ [値/s]
    z_min: float = round(config.FLOOR_Z + 0.003, 4)  # 手先 (ピンセットの先) の下限 [m, 土台基準]。既定は床の 3mm 上
    x_range: tuple = (0.15, 0.34)      # move_tip で指定できる範囲 [m]
    y_range: tuple = (-0.15, 0.15)
    z_max: float = 0.30
    pitch_range: tuple = (30.0, 110.0)
    tip_speed: float = 0.07            # 手先の最高速度の目安 [m/s]
    joint_speed: float = 30.0          # 関節の最高速度の目安 [度/s]
    hz: float = 30.0
    ki: float = 1.5                    # 積分補正のゲイン [1/s]
    integ_max: float = 6.0             # 積分補正の上限 [度]
    min_move_s: float = 0.6            # 1 回の移動の最短時間 [s]
    grip_hold_s: float = 0.6           # グリッパーを動かした後の保持時間 [s]
    settle_s: float = 2.5
    settle_tol: float = 0.8            # [度]
    abort_error: float = 18.0          # 移動中の追従ずれがこれを超えたら中止 [度]
    contact_error: float = 4.0         # 補正が上限でもこれ以上残れば接触の疑い [度]
    replay_abort_error: float = 45.0   # drop_to_box 再生中の追従ずれがこれを 0.7 秒超えたら中止 [度] (録画は速いので大きめ)
    lift_clearance: float = 0.06       # drop_to_box の開始に必要な床からの持ち上げ量 [m]
    drop_start_t: float = 0.0          # 録画のこの時刻 [秒] 以降だけを再生する
    replay_speed: float = 1.0     # 録画動作の再生速度の倍率
    battery_check: bool = True         # バッテリー電圧を監視する (Pi の pi/lekiwi_host.py が必要。読めなければ警告だけ)
    battery_warn_v: float = 11.0       # これ以下で警告 [V]
    battery_stop_v: float = 10.5       # これ以下で動作を打ち切る [V] (3 セルのリチウム電池の放電終止に近い)
    stop_file: str = str(config.STOP_FILE)  # このファイルがある間は緊急停止 (scripts/estop.py)
    motion_path: str = str(config.DROP_MOTION)

    @classmethod
    def load(cls) -> "ArmConfig":
        """既定値に config.json の "arm" の項目を上書きする。"""
        cfg = cls()
        for k, v in config.load().get("arm", {}).items():
            if k not in asdict(cfg):
                raise ValueError(f'config.json の "arm" に未知の項目があります: {k}')
            setattr(cfg, k, v)
        return cfg


class ArmError(RuntimeError):
    pass


def _smooth(a: np.ndarray) -> np.ndarray:
    return a * a * a * (10 - 15 * a + 6 * a * a)  # 始点と終点で速度・加速度 0


class Arm:
    def __init__(self, robot, cfg: ArmConfig | None = None, clock=time.perf_counter, sleep=time.sleep):
        self.robot, self.cfg = robot, cfg or ArmConfig.load()
        # シミュレーターの腕 (tissue_pickup/sim/robot.py) は、自分の時間を持つ
        self.clock, self.sleep = getattr(robot, "sim_clock", clock), getattr(robot, "sim_sleep", sleep)
        self.now = getattr(robot, "sim_time", time.time)      # 記録用の時刻 (実機は、実時間)
        self.integ = np.zeros(len(kin.ARM_JOINTS))
        self.plan: np.ndarray | None = None     # 最後に目標にした関節角
        self.grip_cmd: float | None = None
        self._warned_battery = False
        self.grasp: dict | None = None          # 直近の把持 {"contact": 値, "hold": 指令}
        self.action_log: list | None = None     # 記録中は、指令のたびに (時刻, 関節の指令, グリッパーの指令) を足す (tissue_pickup/recording.py)

    # ------------------------------------------------------------ 状態と通信
    def measured(self) -> dict:
        obs = self.robot.get_observation()
        missing = [j for j in ALL_JOINTS if f"arm_{j}.pos" not in obs]
        if missing:
            raise ArmError(f"関節値が取得できません: {missing} (Pi の lekiwi_host を確認)")
        return {j: float(obs[f"arm_{j}.pos"]) for j in ALL_JOINTS}

    def state(self) -> dict:
        q = self.measured()
        return {"joints": {k: round(v, 1) for k, v in q.items()},
                "tip": {k: round(v, 3 if k in "xyz" else 1) for k, v in kin.pose_of(q).items()},
                "gripper": round(q["gripper"], 1), "z_min": self.cfg.z_min,
                "battery_v": self.battery_v()}

    def battery_v(self) -> float | None:
        return battery.cached() if self.cfg.battery_check and not getattr(self.robot, "sim", False) else None

    def _check_battery(self) -> None:
        v = self.battery_v()
        if v is None:
            return
        if v <= self.cfg.battery_stop_v:
            raise ArmError(f"バッテリー電圧が低下しています ({v:.1f}V ≤ {self.cfg.battery_stop_v}V)。充電してください")
        if v <= self.cfg.battery_warn_v and not self._warned_battery:
            self._warned_battery = True
            print(f"⚠️ バッテリー電圧が低めです ({v:.1f}V)。{self.cfg.battery_stop_v}V で動作を止めます", flush=True)

    def _send(self, arm_cmd: np.ndarray, grip: float, check_battery: bool = True) -> None:
        if check_battery:
            self._check_battery()
        if Path(self.cfg.stop_file).exists():
            # 実測姿勢で止めて (グリッパーの指令は保持)、動作を打ち切る
            q = self.measured()
            self.plan, self.integ = self._vec(q), np.zeros(len(kin.ARM_JOINTS))
            self._write(self.plan, grip if self.grip_cmd is None else self.grip_cmd)
            raise ArmError("緊急停止中です (STOP)。人が安全を確認して解除するまで動かしません")
        self._write(arm_cmd, grip)

    def _write(self, arm_cmd: np.ndarray, grip: float) -> None:
        action = {f"arm_{j}.pos": float(v) for j, v in zip(kin.ARM_JOINTS, arm_cmd)}
        action |= {"arm_gripper.pos": float(grip), "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        if self.action_log is not None:
            self.action_log.append((self.now(), np.array(arm_cmd, float), float(grip)))
        self.robot.send_action(action)

    def _vec(self, q: dict) -> np.ndarray:
        return np.array([q[j] for j in kin.ARM_JOINTS], dtype=float)

    def _start(self) -> np.ndarray:
        """次の軌道の始点。直前の指令が実測と近ければ指令から続け (段差を防ぐ)、離れていれば実測から始める。"""
        q = self.measured()
        now = self._vec(q)
        if self.grip_cmd is None:
            self.grip_cmd = q["gripper"]
        if self.plan is None or np.max(np.abs(self.plan - now)) > self.cfg.integ_max + 3:
            self.plan, self.integ = now, np.zeros(len(now))
        return self.plan.copy()

    def stop(self) -> dict:
        """実測姿勢を指令にして止める (台車も停止)。"""
        q = self.measured()
        self.plan, self.integ = self._vec(q), np.zeros(len(kin.ARM_JOINTS))
        self.grip_cmd = q["gripper"] if self.grip_cmd is None else self.grip_cmd
        self._send(self.plan, self.grip_cmd, check_battery=False)
        return self.state()

    # ------------------------------------------------------------ 検査
    def _z(self, arm_q: np.ndarray) -> float:
        return float(kin.fk(dict(zip(kin.ARM_JOINTS, arm_q)))[2, 3])

    def _check_path(self, path: list[np.ndarray], what: str) -> None:
        """床の下限を割る経路は断る。始点がすでに下限より低い場合は、そこより下がらなければ通す。"""
        floor = min(self.cfg.z_min, self._z(path[0])) - 0.002
        for i, q in enumerate(path):
            z = self._z(q)
            if z < floor:
                raise ArmError(f"{what}: 経路の途中で手先が下限より低くなります (z={z:.3f} < {self.cfg.z_min})。動かしません")
            if i and np.max(np.abs(q - path[i - 1])) > 20:
                raise ArmError(f"{what}: 経路の関節角が急に飛びます。動かしません")

    def _check_target(self, x, y, z, pitch) -> None:
        c = self.cfg
        for name, v, (lo, hi) in (("x", x, c.x_range), ("y", y, c.y_range), ("z", z, (c.z_min, c.z_max)),
                                  ("pitch", pitch, c.pitch_range)):
            if not (np.isfinite(v) and lo - 1e-9 <= v <= hi + 1e-9):
                raise ArmError(f"{name}={v} は許可範囲 {lo}..{hi} の外です。動かしません")

    # ------------------------------------------------------------ 経路
    def _joint_path(self, a: np.ndarray, b: np.ndarray, grid_deg: float = 2.0) -> list[np.ndarray]:
        n = max(int(np.ceil(np.max(np.abs(b - a)) / grid_deg)), 1)
        return [a + (b - a) * s for s in np.linspace(0, 1, n + 1)]

    def plan_tip(self, x, y, z, pitch, roll) -> tuple[list[np.ndarray], float]:
        """現在の指令姿勢から目標まで、手先がほぼ直線で動く関節経路と所要時間。現在地が作業範囲外
        (折りたたみ姿勢など) の場合は ready を経由する。何も動かさない。"""
        self._check_target(x, y, z, pitch)
        start = self._start()
        p0 = kin.pose_of(dict(zip(kin.ARM_JOINTS, start)))
        # 折りたたみ (静止姿勢の近く) や作業範囲の外からは直線で動けないので、ready を経由する
        folded = self._folded(start)
        in_work = (not folded and self.cfg.x_range[0] - 0.03 <= p0["x"] <= self.cfg.x_range[1] + 0.03
                   and self.cfg.pitch_range[0] - 5 <= p0["pitch"] <= self.cfg.pitch_range[1] + 5)
        prefix: list[np.ndarray] = []
        if not in_work:
            ready = self._vec(kin.ik(**self.cfg.ready))
            via = [start, self._vec(self.cfg.pre_park), ready] if folded else [start, ready]
            prefix = self._via(via)
            start, p0 = ready, kin.pose_of(dict(zip(kin.ARM_JOINTS, ready)))
        dist = float(np.linalg.norm([x - p0["x"], y - p0["y"], z - p0["z"]]))
        n = max(int(np.ceil(dist / 0.01)), int(np.ceil(max(abs(pitch - p0["pitch"]), abs(roll - p0["roll"])) / 4)), 1)
        path, seed = [start], dict(zip(kin.ARM_JOINTS, start))
        for s in np.linspace(0, 1, n + 1)[1:]:
            point = {k: p0[k] + (v - p0[k]) * s for k, v in zip(("x", "y", "z", "pitch", "roll"), (x, y, z, pitch, roll))}
            try:
                seed = kin.ik(**point, q_seed=seed)
            except kin.IKError as e:
                raise ArmError(f"経路の途中で{e}。動かしません") from None
            path.append(self._vec(seed))
        full = prefix + path[1:] if prefix else path
        self._check_path(full, "move_tip")
        joint_len = sum(float(np.max(np.abs(b - a))) for a, b in zip(full, full[1:]))
        return full, max(dist / self.cfg.tip_speed, joint_len / self.cfg.joint_speed, self.cfg.min_move_s) * 1.2

    def _folded(self, q: np.ndarray) -> bool:
        """中間姿勢より折りたたまれた側にいるか (肩が後ろに倒れ、肘が畳まれている)。"""
        lift, elbow = q[1], q[2]
        pre = self.cfg.pre_park
        return bool(lift < pre["shoulder_lift"] + 10 and elbow > pre["elbow_flex"] - 10)

    def _via(self, points: list[np.ndarray]) -> list[np.ndarray]:
        """複数の姿勢を順に通る関節経路。"""
        path = [points[0]]
        for a, b in zip(points, points[1:]):
            path += self._joint_path(a, b)[1:]
        return path

    # ------------------------------------------------------------ 実行
    def _follow(self, path: list[np.ndarray], duration: float, grip: float) -> None:
        P = np.stack(path)
        knots = np.linspace(0, 1, len(P))
        t0 = self.clock()
        bad = 0
        while True:
            a = min((self.clock() - t0) / duration, 1.0)
            s = float(_smooth(np.array(a)))
            self.plan = np.array([np.interp(s, knots, P[:, i]) for i in range(P.shape[1])])
            self._send(self.plan + self.integ, grip)
            self.sleep(1.0 / self.cfg.hz)
            err = np.abs(self.plan - self._vec(self.measured()))
            bad = bad + 1 if np.max(err) > self.cfg.abort_error else 0
            if bad >= int(self.cfg.hz * 0.5):
                joint = kin.ARM_JOINTS[int(np.argmax(err))]
                self.stop()
                raise ArmError(f"追従ずれが大きいので中止しました ({joint}: {np.max(err):.0f}度)。何かに当たった可能性があります")
            if a >= 1.0:
                return

    def _settle(self, grip: float) -> dict:
        """目標で静止し、積分補正で残りのずれを詰める。"""
        c = self.cfg
        t0 = last = self.clock()
        ok_since = None
        while True:
            now = self.clock()
            dt, last = min(now - last, 0.1), now
            err = self.plan - self._vec(self.measured())
            self.integ = np.clip(self.integ + c.ki * err * dt, -c.integ_max, c.integ_max)
            self._send(self.plan + self.integ, grip)
            if np.max(np.abs(err)) <= c.settle_tol:
                ok_since = ok_since if ok_since is not None else now
                if now - ok_since > 0.25:
                    break
            else:
                ok_since = None
            if now - t0 > c.settle_s:
                break
            if self._z(self._vec(self.measured())) < c.z_min - 0.015:
                self.stop()
                raise ArmError("手先が床の下限を下回ったので止めました")
            self.sleep(1.0 / c.hz)
        q = self._vec(self.measured())
        err = self.plan - q
        stuck = [j for j, e, i in zip(kin.ARM_JOINTS, err, self.integ)
                 if abs(e) > c.contact_error and abs(i) >= c.integ_max - 0.1]
        report = {"joint_error_deg": {j: round(float(e), 1) for j, e in zip(kin.ARM_JOINTS, err)},
                  "contact_suspected": stuck}
        if stuck:
            self.stop()  # 押し付けを解く
        return report

    def move_tip(self, x: float, y: float, z: float, pitch: float = 85.0, roll: float = 0.0) -> dict:
        path, duration = self.plan_tip(x, y, z, pitch, roll)
        self._follow(path, duration, self.grip_cmd)
        report = self._settle(self.grip_cmd)
        tip = kin.pose_of(self.measured())
        error = float(np.linalg.norm([tip["x"] - x, tip["y"] - y, tip["z"] - z]))
        return {"target": {"x": x, "y": y, "z": z, "pitch": pitch, "roll": roll},
                "tip_error_m": round(error, 4), **report, **self.state()}

    def move_joints_to(self, target: np.ndarray, what: str, via: list[np.ndarray] | None = None,
                       settle: bool = True) -> dict:
        start = self._start()
        points = [start, *(via or []), target]
        path = self._via(points)
        self._check_path(path, what)
        length = sum(float(np.max(np.abs(b - a))) for a, b in zip(points, points[1:]))
        duration = max(length / self.cfg.joint_speed * 1.9, 0.8)
        self._follow(path, duration, self.grip_cmd)
        if not settle:   # 次の動きに続く中間点は静定を待たない
            return self.state()
        return {**self._settle(self.grip_cmd), **self.state()}

    def go_ready(self, settle: bool = True) -> dict:
        via = [self._vec(self.cfg.pre_park)] if self._folded(self._start()) else None
        return self.move_joints_to(self._vec(kin.ik(**self.cfg.ready)), "go_ready", via, settle)

    def go_rest(self) -> dict:
        """折りたたみ側にいなければ、必ず中間姿勢を通ってから静止姿勢へ畳む。"""
        via = None if self._folded(self._start()) else [self._vec(self.cfg.pre_park)]
        return self.move_joints_to(self._vec(self.cfg.rest), "go_rest", via)

    @contextmanager
    def travel(self, tip_speed: float = 0.20, joint_speed: float = 60.0, settle_tol: float = 1.5, settle_s: float = 1.5):
        """精度が要らない移動 (探す、運ぶ、放す) を、速く行う。抜けると、元の設定に戻す。"""
        c = self.cfg
        keep = (c.tip_speed, c.joint_speed, c.settle_tol, c.settle_s)
        c.tip_speed, c.joint_speed, c.settle_tol, c.settle_s = tip_speed, joint_speed, max(settle_tol, c.settle_tol), min(settle_s, c.settle_s)
        try:
            yield
        finally:
            c.tip_speed, c.joint_speed, c.settle_tol, c.settle_s = keep

    def _hold_gripper(self, seconds: float) -> None:
        for _ in range(max(int(seconds * self.cfg.hz), 1)):
            self._send(self.plan + self.integ, self.grip_cmd)
            self.sleep(1.0 / self.cfg.hz)

    def set_gripper(self, value: float) -> dict:
        """グリッパーだけを動かす。閉じる向きでは実測を見ながら少しずつ閉じ、途中で止まったら接触とみなして
        「接触位置 - squeeze」を保持する (全閉まで締め続けない)。holding は 1 回目の確認で、持ち上げた後に
        verify_grasp でもう一度確認する。"""
        c = self.cfg
        value = float(np.clip(value, c.gripper_min, c.gripper_open + 5))
        self._start()
        start = self.measured()["gripper"]
        self.grasp = None
        # 閉じる指示は「今より閉じる」か「全閉付近」。それ以外 (開いた爪への open を含む) は開く動き
        if not (value < start - 0.5 or value <= c.gripper_empty_closed + 0.5):
            n = max(int(abs(value - self.grip_cmd) / (c.close_rate * 2) * c.hz), 1)
            begin = self.grip_cmd
            for i in range(1, n + 1):
                self.grip_cmd = begin + (value - begin) * i / n
                self._send(self.plan + self.integ, self.grip_cmd)
                self.sleep(1.0 / c.hz)
            self._hold_gripper(c.grip_hold_s)
            return {"command": round(value, 1), "measured": round(self.measured()["gripper"], 1), "holding": None}
        goal, previous, stalls, contact = max(start, value), start, 0, None
        self.grip_cmd = goal
        step = c.close_rate / c.hz
        while goal > value:
            goal = max(goal - step, value)
            self.grip_cmd = goal
            self._send(self.plan + self.integ, goal)
            self.sleep(1.0 / c.hz)
            now = self.measured()["gripper"]
            # 指令より明らかに遅れていて、ほとんど進まない状態が続けば接触
            stalls = stalls + 1 if (now < c.stall_below and now - goal > c.grasp_margin and previous - now < step * 0.3) else 0
            previous = now
            if stalls >= 6:
                contact = now
                break
        if contact is not None:
            self.grip_cmd = max(contact - c.squeeze, value)
        self._hold_gripper(c.grip_hold_s)
        measured = self.measured()["gripper"]
        holding = c.grasp_margin < measured - c.gripper_empty_closed and measured < c.grasp_max
        if holding:
            self.grasp = {"contact": measured, "hold": self.grip_cmd}
        return {"command": round(self.grip_cmd, 1), "measured": round(measured, 1),
                "contact_detected": contact is not None, "holding": bool(holding)}

    def verify_grasp(self) -> dict:
        """持ち上げた後の 2 回目の確認 (何も動かさない)。status: holding / lost_or_compressed / empty / no_grasp。"""
        c = self.cfg
        if self.grip_cmd is not None:
            self._start()
            self._hold_gripper(0.3)
        measured = self.measured()["gripper"]
        if self.grasp is None:
            status = "no_grasp"
        elif measured - c.gripper_empty_closed <= c.grasp_margin:
            status = "empty"
        elif self.grasp["contact"] - measured > c.lost_drop:
            status = "lost_or_compressed"
        else:
            status = "holding"
        return {"status": status, "measured": round(measured, 1),
                "contact": None if self.grasp is None else round(self.grasp["contact"], 1)}

    # ------------------------------------------------------------ 背面の箱へ落とす (録画の一部)
    def drop_to_box(self) -> dict:
        """持ち上げた状態から、録画した動作 の drop_start_t 以降 (運搬 → 背面で放す → 静止姿勢) を再生する。"""
        c = self.cfg
        start = self._start()
        z = self._z(start)
        if z < c.z_min + c.lift_clearance:
            raise ArmError(f"先に持ち上げてください (手先 z={z:.3f} m、{c.z_min + c.lift_clearance:.3f} m 以上が必要)")
        if not Path(c.motion_path).exists():
            raise ArmError(f"落とす動作の録画がありません: {c.motion_path} (scripts/record_drop.py で録画してください)")
        frames = [f for f in json.loads(Path(c.motion_path).read_text()) if f["t"] >= c.drop_start_t]
        if len(frames) < 2:
            raise ArmError("録画動作に再生する区間がありません")
        arm = [np.array([f["joints"][f"{j}.pos"] for j in kin.ARM_JOINTS]) for f in frames]
        transition = self._joint_path(start, arm[0])
        self._check_path(transition, "drop_to_box (録画の開始姿勢へ)")
        duration = max(float(np.max(np.abs(arm[0] - start))) / c.joint_speed * 1.9, 0.8)
        self._follow(transition, duration, self.grip_cmd)
        t0, integ0 = self.clock(), self.integ.copy()
        bad_since = None
        for f, q in zip(frames, arm):
            wait = t0 + (f["t"] - frames[0]["t"]) / c.replay_speed - self.clock()
            if wait > 0:
                self.sleep(wait)
            self.integ = integ0 * max(1.0 - (self.clock() - t0), 0.0)  # 補正は最初の 1 秒で 0 に戻す
            grip = float(f["joints"]["gripper.pos"])
            if self.grasp is not None:
                if grip > self.grasp["hold"] + 5:   # 録画が放すところまで来た
                    self.grasp = None
                else:                                # 運搬中は録画の全閉ではなく、掴んだときの力で保持する
                    grip = max(grip, self.grasp["hold"])
            self.plan, self.grip_cmd = q, grip
            self._send(self.plan + self.integ, self.grip_cmd)
            if np.max(np.abs(self.plan - self._vec(self.measured()))) > c.replay_abort_error:
                bad_since = bad_since if bad_since is not None else self.clock()
                if self.clock() - bad_since > 0.7:
                    self.stop()
                    raise ArmError("落とす動作の途中で追従ずれが大きいので中止しました。何かに当たった可能性があります")
            else:
                bad_since = None
        self.integ = np.zeros(len(self.integ))
        return {"replayed_from_t": c.drop_start_t, "frames": len(frames), **self._settle(self.grip_cmd), **self.state()}
