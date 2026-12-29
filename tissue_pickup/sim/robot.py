"""
robot.py — 実機 (LeRobot の LeKiwiClient) の代わりに、MuJoCo の腕と場面 (床、皿、豆) を動かす。

Arm (tissue_pickup/robot/arm.py) へ、robot として渡す。Arm の経路計画・IK・安全の検査は、実機と同じコードが動く。
- 時間は、シミュレーターの時間 (sim_clock / sim_sleep)。待つ (sleep) と、その分だけ物理が進む。実時間は、かからない。
- サーボは、位置アクチュエータ + 指令の遅れ。値は、実機の記録 (scripts/sim_replay.py --tune) に合わせた。
- グリッパーは、遅れ + 1 次遅れ。何も挟まない下限は、arm.gripper_empty_closed。
- 手首カメラの画像: render_wrist() (tissue_pickup/vision/wrist.py が、シミュレーターのときに、これを使う)。
- 豆を挟む接触は、物理ではなく、簡易モデル: 爪が閉じるとき、先端の真下 (爪の間 ± 許容、前後 ± 許容、高さ ± 許容) の豆を、
  つかんだことにする。つかんだ豆は、先端に付いてくる。爪が開くと落ちる。つかんでいる間、グリッパーの測定値は HOLD_GRIPPER で止まる。
- 衝突 (床、皿、自己) は、まだない (段階 E で入れる)。
使うには、環境変数 SO101_SIM=1 を付けて、ふだんのスクリプトを動かす (connection.connect が、これを返す)。
"""

from __future__ import annotations

import os
import time

import cv2
import mujoco
import numpy as np

from tissue_pickup import config
from tissue_pickup.picking import wrist_grasp as wg
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.robot.arm import ArmConfig
from tissue_pickup.sim import model as sim
from tissue_pickup.sim import scene
from tissue_pickup.vision.wrist_mark import WristMarker

SERVO_KP, SERVO_KV, SERVO_DELAY = 16.0, 0.4, 0.18   # 実機の記録 6 本で RMS 1.3 度 (README の「シミュレーションの実装」)
GRIPPER_DELAY, GRIPPER_TAU = 0.10, 0.10              # グリッパーの指令の遅れと、1 次遅れの時定数 [s] (実機の bean_* 記録 27 本で RMS 0.54)

# 豆を挟む簡易モデル
CAPTURE_G = 9.0           # 爪の測定値がこれ以下に閉じていく途中で、豆の上にあれば、つかむ
RELEASE_G = 9.0           # つかんでいる間に、これより開いたら、放す
HOLD_GRIPPER = 4.2        # 豆を挟んで止まるときの測定値 (空で閉じると gripper_empty_closed。実機の人のデモで、約 3〜4)
TOL_ACROSS = 0.003        # 爪の間の方向のずれの許容 [m] (爪の開き約 13mm、豆の幅 8mm → 片側 約 2.5mm)
TOL_ALONG = 0.008         # 爪の先の向きのずれの許容 [m]
TOL_Z = 0.007             # 先端と豆の中心の高さの差の許容 [m]


class SimRobot:
    sim = True

    def __init__(self, kp: float = SERVO_KP, kv: float = SERVO_KV, delay: float = SERVO_DELAY, cfg: ArmConfig | None = None,
                 beans: list[tuple[float, float, float]] | None = None, seed: int | None = None):
        seed = int(time.time() * 1000) % (2**31) if seed is None else seed       # 既定は、毎回違う山 (環境変数 SO101_SIM_SEED で固定)
        seed = int(os.environ.get("SO101_SIM_SEED", seed))
        cfg = cfg or ArmConfig.load()
        self.cfg, self.delay = cfg, delay
        rng = np.random.default_rng(seed)
        jitter = float(os.environ.get("SO101_SIM_PLATE_JITTER", 0.0))        # 皿の位置のずらし幅 [m]。既定は 0 (ずらさない)
        self.plates, shift = scene.jitter_plates(rng, amount=jitter) if jitter > 0 else (scene.PLATES, None)
        if beans is None:
            beans, self.pile_info = scene.random_pile(rng, plates=self.plates)
            self.pile_info["plate_shift"] = shift
        self.beans = [list(b) for b in beans]
        self.model = scene.build(plates=self.plates, beans=self.beans, servo=(kp, kv))
        self.data = mujoco.MjData(self.model)
        self.adr = [self.model.joint(j).qposadr[0] for j in kin.ARM_JOINTS]
        self.tip_body = self.model.body(kin.TIP_LINK).id
        q0 = {j: float(cfg.rest[j]) for j in kin.ARM_JOINTS}
        sim.set_joints(self.model, self.data, q0)
        self.t = 0.0
        self.gripper = float(cfg.gripper_empty_closed)   # 静止姿勢では、爪は閉じている (実機: 約 3.6)
        self._cmds: list[tuple[float, np.ndarray, float]] = [(-1e9, np.radians([q0[j] for j in kin.ARM_JOINTS]), float(cfg.gripper_empty_closed))]
        self.data.ctrl[:] = self._cmds[0][1]
        self.held: int | None = None          # つかんでいる豆の番号
        self.held_across = self.held_along = 0.0   # つかんだ豆の、爪の間・先の向きの位置 (手先から)
        self._prev_g = self.gripper
        self.top = config.FLOOR_Z + wg.SURFACE_H
        self._marker = WristMarker()
        self._renderer = None
        self._opt_wrist, self._opt_front = mujoco.MjvOption(), mujoco.MjvOption()
        self._opt_wrist.geomgroup[scene.TINE_GROUP] = 0          # 手首カメラには、ピンセットを描かない (実機の手と爪の画像を貼る)
        self._opt_front.geomgroup[scene.TINE_GROUP] = 1
        self._across_hand = self._marker.R0.T @ np.array([0.0, -1.0, 0.0])   # 爪の間の方向 (手先の座標)
        self.epoch = time.time()               # 記録の時刻の基準 (実時間の起点 + シミュレーターの時間)
        self.rec: dict | None = None
        self.last_grasp_xy: tuple[float, float] | None = None
        hand = cv2.imread(str(config.ROOT / "assets" / "sim_hand.png"), cv2.IMREAD_UNCHANGED)
        self._hand = None if hand is None else (hand[..., :3], hand[..., 3] > 0)
        self._tine_bgr = (150, 150, 155)
        g_ = self._marker.g
        self._tine_px_per_m = g_.f / g_.zt                  # 先端の深さでの、画素 / m (2670 程度)
        if hand is not None:                               # 脚の色を、実機の画像から (開いた状態の、左の脚の上の画素)
            ys = np.arange(135, 195)
            xs = np.interp(ys, [y for _, y in scene.HAND_LINES[0]], [x for x, _ in scene.HAND_LINES[0]]).round().astype(int)
            px = hand[ys, xs, :3]
            self._tine_bgr = tuple(int(v) for v in np.median(px, axis=0))
        self._place_beans()

    # ------------------------------------------------------------ 豆
    def _place_beans(self) -> None:
        for i, (x, y, _) in enumerate(self.beans):
            self.model.geom(f"bean_{i}").pos[:] = [x, y, self.top + scene.BEAN_AXES[2]]

    def bean_xy(self) -> np.ndarray:
        return np.array([[b[0], b[1]] for b in self.beans])

    def _tip(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.xpos[self.tip_body].copy(), self.data.xmat[self.tip_body].reshape(3, 3).copy()

    def _jaw_axis_world(self, R: np.ndarray) -> np.ndarray:
        """爪の間の方向 (基準の姿勢で、画像の横 = 世界の -y) の、いまの世界での向き (水平面へ射影)。"""
        v = R @ self._marker.R0.T @ np.array([0.0, -1.0, 0.0])
        v[2] = 0.0
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])

    def _update_grasp(self, g_prev: float, g: float) -> None:
        tip, R = self._tip()
        if self.held is None:
            if g_prev > CAPTURE_G >= g and len(self.beans):
                across = self._jaw_axis_world(R)
                along = np.array([-across[1], across[0], 0.0])
                z_bean = self.top + scene.BEAN_AXES[2]
                best, best_d = None, 1e9
                for i, (x, y, _) in enumerate(self.beans):
                    d = np.array([x - tip[0], y - tip[1], 0.0])
                    da, dl = abs(d @ across), abs(d @ along)
                    if da <= TOL_ACROSS and dl <= TOL_ALONG and abs(tip[2] - z_bean) <= TOL_Z and da + dl < best_d:
                        best, best_d = i, da + dl
                if os.environ.get("SO101_SIM_DEBUG") and len(self.beans):
                    ds = sorted(((abs(np.array([x - tip[0], y - tip[1], 0.0]) @ across) * 1000, abs(np.array([x - tip[0], y - tip[1], 0.0]) @ along) * 1000)
                                 for x, y, _ in self.beans), key=lambda a_l: a_l[0] + a_l[1])[0]
                    print(f"    [sim 閉じ] 先端 z={tip[2]:.4f} (豆の高さ {z_bean:.4f}) 最寄りの豆: 爪の間 {ds[0]:.1f} mm / 先の向き {ds[1]:.1f} mm (許容 {TOL_ACROSS * 1000:.0f} / {TOL_ALONG * 1000:.0f})", flush=True)
                if best is not None:
                    self.held = best
                    self.last_grasp_xy = (float(self.beans[best][0]), float(self.beans[best][1]))   # 真の豆の位置 (学習の目標)
                    d = np.array(self.beans[best][:2]) - tip[:2]
                    along_s = float(np.clip(d @ along[:2], -0.004, 0.004))
                    # 動く脚が閉じて、豆は、2 本の中間に、収まる
                    self.held_across, self.held_along = -scene.TINE_OPEN_HALF + scene.TINE_SEP_HOLD / 2, along_s     # 2 本の中間 (実機の写真で確認)
        else:
            across = self._jaw_axis_world(R)
            along = np.array([-across[1], across[0], 0.0])
            xy = tip[:2] + across[:2] * self.held_across + along[:2] * self.held_along
            i = self.held
            self.beans[i][:2] = [float(xy[0]), float(xy[1])]
            if g > RELEASE_G:
                self.model.geom(f"bean_{i}").pos[:] = [*self.beans[i][:2], self.top + scene.BEAN_AXES[2]]
                self.held = None
            else:
                self.model.geom(f"bean_{i}").pos[:] = [*self.beans[i][:2], float(tip[2])]

    # ------------------------------------------------------------ 時間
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
            floor = HOLD_GRIPPER if self.held is not None else float(self.cfg.gripper_empty_closed)
            target = max(grip_cmd, floor)
            self.gripper += (target - self.gripper) * (1 - np.exp(-step / GRIPPER_TAU))
            self.t += step
            self._update_grasp(self._prev_g, self.gripper)
            self._prev_g = self.gripper
            if self.rec is not None and self.t >= self.rec["next"]:
                self._capture()
        # 古い指令を捨てる。いま有効な指令 (遅れの分だけ前の最後のもの) は残す
        n = sum(1 for c in self._cmds if c[0] <= self.t - self.delay)
        self._cmds = self._cmds[max(n - 1, 0):]   # (グリッパーの遅れは、腕より短いので、同じ長さだけ残せば足りる)

    # ------------------------------------------------------------ LeRobot のロボットと同じ窓口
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

    def sim_time(self) -> float:
        return self.epoch + self.t

    # ------------------------------------------------------------ 学習用の記録 (tissue_pickup/recording.py が呼ぶ)
    def start_recording(self, fps: float = 30.0) -> None:
        self.rec = {"fps": fps, "next": self.t, "frames": [], "front": [], "states": [], "t": []}
        self.last_grasp_xy = None

    def _capture(self) -> None:
        r = self.rec
        ok, jpg = cv2.imencode(".jpg", self.render_wrist(), [cv2.IMWRITE_JPEG_QUALITY, 88])
        r["frames"].append(jpg.tobytes())
        r["front"].append(cv2.imencode(".jpg", self.render_front(), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        r["states"].append(self.get_observation())
        r["t"].append(self.sim_time())
        r["next"] += 1.0 / r["fps"]

    def stop_recording(self) -> dict | None:
        rec, self.rec = self.rec, None
        return rec

    def tip(self) -> dict:
        return kin.pose_of({j: float(np.degrees(self.data.qpos[a])) for j, a in zip(kin.ARM_JOINTS, self.adr)})

    def _sep(self) -> float:
        """グリッパーの測定値 → 2 本の脚の、中心どうしの間隔 [m] (空で閉じると 1.3mm、豆を挟むと 7.1mm、全開で 13mm)。"""
        return float(np.interp(self.gripper, [self.cfg.gripper_empty_closed, HOLD_GRIPPER, 12.0, 51.0],
                               [scene.TINE_SEP_CLOSED, scene.TINE_SEP_HOLD, 0.0095, scene.TINE_SEP_OPEN]))

    def _draw_tines(self, img: np.ndarray) -> None:
        """手首カメラの画像に、2 本の脚を、細い線で描く。左 (固定) は、動かない。右 (動く) は、根元が固定で、先端が、間隔に応じて、左へ寄る。"""
        px = self._tine_px_per_m                           # 先端の深さでの、1 m あたりの画素
        left = [tuple(p) for p in scene.HAND_LINES[0]]
        x_tip = left[0][0] + self._sep() * px              # 右の先端の x
        x_open = left[0][0] + scene.TINE_SEP_OPEN * px
        right = []
        for (x, y) in scene.HAND_LINES[1]:                 # 開いた形 (実機の画像から取った点)。根元 (y=332) は固定
            k = (332.0 - y) / (332.0 - 125.0)
            right.append((x - (x_open - x_tip) * k, y))
        edge = tuple(int(c * 0.5) for c in self._tine_bgr)
        for pts in (left, right):
            poly = np.round(np.array(pts, np.float32)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [poly], False, edge, 4, cv2.LINE_AA)                  # 縁 (暗い)
            cv2.polylines(img, [poly], False, self._tine_bgr, 2, cv2.LINE_AA)       # 脚 (実機の細さ。幅 約 3 画素)

    def _set_tines(self) -> None:
        """ピンセットの動く側の脚を、グリッパーの開きに合わせて、固定側から離す (見た目だけ)。"""
        g = self.gripper
        gap = self._sep()
        z = np.array([0.0, 0.0, -scene.TINE_LEN / 2])
        self.model.geom("tine_fixed").pos[:] = self._across_hand * (-scene.TINE_OPEN_HALF) + z          # 固定の脚: 基準点の左
        self.model.geom("tine_move").pos[:] = self._across_hand * (-scene.TINE_OPEN_HALF + gap) + z      # 動く脚: 固定の脚から、隙間だけ右

    def render_front(self) -> np.ndarray:
        """前面カメラ (D435) の画像 (BGR, 480x640)。"""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, scene.IMG_H, scene.IMG_W)
        self._set_tines()
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera="front", scene_option=self._opt_front)
        return cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)

    def render_wrist(self) -> np.ndarray:
        """手首カメラの画像 (BGR, 480x640)。手と爪は、実機の画像から貼る (assets/sim_hand.png)。"""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, scene.IMG_H, scene.IMG_W)
        self._renderer.update_scene(self.data, camera="wrist", scene_option=self._opt_wrist)
        img = cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)
        if self._hand is not None:
            img[self._hand[1]] = self._hand[0][self._hand[1]]
            self._draw_tines(img)
        return img
