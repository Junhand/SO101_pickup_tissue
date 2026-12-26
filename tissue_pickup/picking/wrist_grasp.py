"""
wrist_grasp.py — 手首カメラ (Gemini) だけで、皿の上の大豆 1 粒をピンセットで掴む (起動は scripts/grasp.py)。

前提: 腕は、掴みたい大豆の近く (ピンセットの先端の前後左右 数 cm 以内、床から 7cm 前後) の真上にある。
カメラはピンセットの軸に対して約 30° 傾いている。画素から先端に対する位置を求める幾何 (傾き・回転・先端の奥行き) は、
scripts/calibrate_wrist.py で測って data/wrist_geometry.json に保存する (tissue_pickup/vision/wrist_geometry.py)。
手順:
  1. 手首画像で、ピンセットの軸 (先端の真下) に最も近い大豆を探す。先端の高さと、設定した皿の面の高さ (surface_h_m) から、
     大豆の中心 (面の 4mm 上) の水平面を決め、大豆の画素から、先端に対する位置 (前, 左) を幾何で求める。
  2. その分だけ動かす。許容 (3mm → 1.5mm) に入るまで繰り返す。
  3. 先端が、大豆の中心の 1cm 上になるまで下ろし、もう一度合わせる。
  4. 大豆の中心の高さまで下ろして閉じ、持ち上げて、挟んだか確認する。
向き: 画像の右 = ロボットの右 (-y)、画像の下 = 後ろ (-x)。カメラは腕と一緒に回るので、パン角の分だけ補正の向きを回す。
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tissue_pickup import config, runlog
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import beans, wrist
from tissue_pickup.vision import wrist_geometry as geo

BEAN_MM = float(config.WRIST["bean_mm"])
BEAN_R = 0.004                        # 大豆の中心は、乗っている面の 4mm 上 [m]
SURFACE_H = float(config.TARGET.get("surface_h_m", 0.008))   # 大豆が乗っている面 (皿の底) の、床からの高さ [m]。config.json の target で設定


def bean_center_z() -> float:
    """大豆の中心の高さ (手先の z と同じ座標) = 床 + 面の高さ + 大豆の半径。"""
    return config.FLOOR_Z + SURFACE_H + BEAN_R
PITCH = 90.0
TOL_FAR_MM, TOL_NEAR_MM = 3.0, 1.5    # 位置の許容。先端が大豆の中心の 1.6cm より上なら FAR、以下なら NEAR
NEAR_GAP = 0.016
HOVER_GAP = 0.025                     # 最後に合わせるときの、先端の大豆の中心からの高さ [m]
STEP_FAR_MM, STEP_NEAR_MM = 8.0, 3.0   # 1 回に動かす上限 [mm]。微調整は数 mm ずつ (大きく動くと、豆を弾く)
MAX_DRIFT_M = 0.05                    # 開始位置からの横方向のずれの上限
MAX_ITER = 14
GAIN = 0.8                            # 補正量に掛ける係数 (位置決めと検出のぶれで、振動しないように)
SETTLE_TOL_DEG, SETTLE_S = 0.3, 4.0   # 合わせ込みの間の、位置決めの許容 (既定の 0.8° は、手先で約 3.5mm) と待ち時間
DESCENT_LEFT_RATIO = 0.285   # 下ろした量に対する、先端の左へのずれ。校正と閉じる点を直した後の実測 (1 回目の点合わせ: 左右 −3〜−7mm、下ろす量 2.6cm)
DESCENT_FRONT_RATIO = 0.0    # 下ろした量に対する、先端の前へのずれ。閉じる点を直した後は、補正なしで、ほぼ合う (以前の 0.27 は、閉じる点の 8mm のずれを、含んでいた)
MIN_MOVE_S = 0.3        # 数 mm の微調整の最短時間 [s]
GRIP_HOLD_S = 0.3       # グリッパーを動かした後の保持 [s]
STALL_BELOW = 8.0        # 豆 (約 8mm) を挟むと、グリッパーの実測は 2.5〜3。これ未満で止まれば接触
GRASP_MAX = 6.0
CLOSE_RATE = 60.0       # グリッパーを閉じる速さ [値/s] (25 だと 2〜3 秒かかる)
LIFT_M = 0.04
# 点と点の合わせ込み (豆の中心の高さ)。先端と豆が同じ奥行きなので、画像の画素の差だけで合わせられる (カメラの傾きの計算が要らない)。
# 開いたときの先端の画素は、左の爪 (固定) が (342, 147)、右の爪 (動く) が (374, 147)。閉じると右の爪が左の爪へ寄る。
# 豆は、左の爪に接する位置 (爪の先端 + 豆の半径 約 10px) に置くと、右の爪が押し込まずに挟める。実機で調整する (config.json の wrist.grip_px)
GRIP_PX = tuple(float(v) for v in config.WRIST.get("grip_px", (352.0, 147.0)))
REFINE_ITER = 10
REFINE_STEP_MM = 3.0                  # 豆の高さでの点合わせは、1 回に 2mm まで
LATERAL_LIFT_MM = 2.0                 # 左右のずれがこれを超えたら、持ち上げて直す (爪が豆を押さないため)
REFINE_LIFT_M = 0.006                 # 左右を直すときの持ち上げ量 (先端が、豆の中心の約 5mm 上 = 豆の頂点のすぐ上)
CLOSE_ABOVE = -0.001                  # 閉じるときの、先端の高さ。大豆の中心より上 [m] (負は下。手動の成功例は 1mm 下)
# 計算 (幾何) の狙いのずれ [mm]。最後は、画像の点と点で合わせるので、通常は 0
AIM_FRONT_MM = float(config.WRIST.get("aim_front_mm", 0.0))
AIM_LEFT_MM = float(config.WRIST.get("aim_left_mm", 0.0))


class GraspError(RuntimeError):
    pass


def to_world(front: float, left: float, pan_deg: float) -> tuple[float, float]:
    """カメラ (腕の向き) から見た (前, 左) を、土台の (x, y) の差にする。パン角 +は右 (y が負) へ向く。校正はパン角 0 付近で行う。"""
    phi = -math.radians(pan_deg)
    return front * math.cos(phi) - left * math.sin(phi), front * math.sin(phi) + left * math.cos(phi)


@dataclass
class Analysis:
    bean: beans.Bean
    gap: float           # 先端が、大豆の中心より上にある高さ [m] (負なら下)
    dx_mm: float         # 土台の座標での修正量 (前 +x, 左 +y)
    dy_mm: float
    image: np.ndarray
    axis_px: tuple[float, float]

    @property
    def error_mm(self) -> float:
        return float(np.hypot(self.dx_mm, self.dy_mm))


class WristGrasp:
    def __init__(self, arm: arm_control.Arm, log=print, save_dir: Path | None = None, geometry: geo.Geometry | None = None):
        self.arm, self.log = arm, log
        self.save_dir = save_dir or config.output_dir()
        self.geo = geometry or geo.Geometry.load()
        arm.cfg.settle_tol = min(arm.cfg.settle_tol, SETTLE_TOL_DEG)
        arm.cfg.settle_s = max(arm.cfg.settle_s, SETTLE_S)
        arm.cfg.min_move_s = min(arm.cfg.min_move_s, MIN_MOVE_S)
        arm.cfg.grip_hold_s = min(arm.cfg.grip_hold_s, GRIP_HOLD_S)
        arm.cfg.close_rate = max(arm.cfg.close_rate, CLOSE_RATE)
        arm.cfg.stall_below = min(arm.cfg.stall_below, STALL_BELOW)
        arm.cfg.grasp_max = min(arm.cfg.grasp_max, GRASP_MAX)
        self.n_images = 0
        self.rec = runlog.Recorder(enabled=False)    # 呼び出し側が差し替えると、区間の時間と失敗理由を残す

    # ---- 計測
    def capture(self, n: int = 1) -> np.ndarray:
        color = None
        for _ in range(n):
            f = wrist.frame(self.arm.robot)
            if f is None:
                raise GraspError("手首カメラの画像が取れません (pi/sensor_server.py gemini は起動していますか)")
            color = f["color"]
            time.sleep(0.05)
        return color

    def analyze(self) -> Analysis | None:
        color = self.capture()
        q = self.arm.measured()
        tip = kin.pose_of(q)
        gap = tip["z"] - bean_center_z()                # 先端が、大豆の中心より上にある高さ [m]
        if gap < -0.005:
            raise GraspError(f"先端が大豆の中心より {abs(gap) * 100:.1f}cm 下です。設定 (floor_z, surface_h_m) を確認してください")
        dz = -gap                                        # 先端から見た、大豆の中心の高さ (下が負)
        ax, ay = self.geo.project((0.0, 0.0, dz))        # 先端の真下の画素
        s = float(np.hypot(*(self.geo.project((0.0, -0.001, dz)) - np.array([ax, ay]))))   # 画素/mm
        bean = beans.local_bean(color, (ax, ay), radius=70.0, diam_px=s * BEAN_MM * 0.8)
        if bean is None:
            return None
        if not (0.35 * BEAN_MM * s <= bean.diameter_px <= 1.3 * BEAN_MM * s):
            self.log(f"  検出した塊の大きさ {bean.diameter_px:.0f}px が、大豆の見込み (約 {0.75 * BEAN_MM * s:.0f}px) と違います")
            return None
        front, left = self.geo.locate(bean.x, bean.y, dz)
        dx, dy = to_world(front * 1000 + AIM_FRONT_MM, left * 1000 + AIM_LEFT_MM, q["shoulder_pan"])
        a = Analysis(bean, gap, dx, dy, color, (ax, ay))
        self._save(a)
        return a

    def _save(self, a: Analysis) -> None:
        self.n_images += 1
        vis = beans.draw(a.image, [a.bean], a.bean)
        cv2.drawMarker(vis, (round(a.axis_px[0]), round(a.axis_px[1])), (255, 0, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.imwrite(str(self.save_dir / f"grasp_{self.n_images:02d}.png"), vis)

    # ---- 動き
    def tip(self) -> dict:
        return kin.pose_of(dict(zip(kin.ARM_JOINTS, self.arm._start())))   # 指令基準 (ずれが積み重ならない)

    def goto(self, x: float, y: float, z: float, roll: float) -> None:
        self.arm.move_tip(x, y, max(z, self.arm.cfg.z_min), PITCH, roll)

    def refine_at_level(self, z_goal: float) -> bool:
        """豆の中心の高さで、画像の「閉じる点」と豆の中心を合わせる。前後は、その高さのまま (爪が豆の両脇を滑る)。左右は、持ち上げて直す。"""
        s_px = float(np.hypot(*(self.geo.project((0.001, 0.0, 0.0)) - self.geo.project((0.0, 0.0, 0.0)))))   # 先端の高さでの 画素/mm
        for k in range(1, REFINE_ITER + 1):
            color = self.capture()
            b = beans.local_bean(color, GRIP_PX, radius=35.0, diam_px=s_px * BEAN_MM * 0.8)
            if b is None:
                self.log("  豆の高さで、豆を見失いました")
                self.rec.fail("lost_at_level")
                return False
            front, left = -(b.y - GRIP_PX[1]) / s_px, -(b.x - GRIP_PX[0]) / s_px
            err = float(np.hypot(front, left))
            self.rec.count("refine_iters")
            self.log(f"  [点合わせ {k}] 豆 ({b.x:.0f},{b.y:.0f})px → 閉じる点 ({GRIP_PX[0]:.0f},{GRIP_PX[1]:.0f}): 前後 {front:+.1f} 左右 {left:+.1f} mm")
            self.n_images += 1
            vis = beans.draw(color, [b], b)
            cv2.drawMarker(vis, (round(GRIP_PX[0]), round(GRIP_PX[1])), (255, 0, 0), cv2.MARKER_CROSS, 14, 2)
            cv2.imwrite(str(self.save_dir / f"grasp_{self.n_images:02d}.png"), vis)
            if err <= TOL_NEAR_MM:
                return True
            q, p = self.arm.measured(), self.tip()
            step = min(GAIN, REFINE_STEP_MM / err)
            dx, dy = to_world(front * step, left * step, q["shoulder_pan"])
            if abs(left) > LATERAL_LIFT_MM:
                up = z_goal + REFINE_LIFT_M
                self.goto(p["x"], p["y"], up, p["roll"])
                self.goto(p["x"] + dx / 1000, p["y"] + dy / 1000, up, p["roll"])
                self.goto(p["x"] + dx / 1000, p["y"] + dy / 1000, z_goal, p["roll"])
            else:
                self.goto(p["x"] + dx / 1000, p["y"] + dy / 1000, z_goal, p["roll"])
        self.log("  点合わせが収束しませんでした")
        self.rec.fail("refine_no_converge")
        return False

    # ---- 掴む
    def grasp(self, close: bool = True) -> bool:
        with self.rec.phase("grasp_total"):
            return self._grasp(close)

    def _grasp(self, close: bool) -> bool:
        arm = self.arm
        start = self.tip()
        arm.set_gripper(arm.cfg.gripper_open)
        for it in range(1, MAX_ITER + 1):
            self.rec.count("align_iters")
            a = self.analyze()
            if a is None:
                self.log("  先端の近くに、大豆を見つけられません")
                self.rec.fail("lost_bean")
                return False
            p = self.tip()
            near = a.gap <= NEAR_GAP
            tol = TOL_NEAR_MM if near else TOL_FAR_MM
            self.log(f"[{it}] 大豆 ({a.bean.x:.0f},{a.bean.y:.0f})px 直径 {a.bean.diameter_px:.0f}px / 先端は大豆の中心の {a.gap * 100:+.1f}cm 上 / "
                     f"修正 前後 {a.dx_mm:+.1f} 左右 {a.dy_mm:+.1f} mm (許容 {tol}mm)")
            if a.error_mm > tol:
                step_max = STEP_NEAR_MM if near else STEP_FAR_MM
                k = min(GAIN, step_max / a.error_mm)
                nx, ny = p["x"] + a.dx_mm * k / 1000, p["y"] + a.dy_mm * k / 1000
                if np.hypot(nx - start["x"], ny - start["y"]) > MAX_DRIFT_M:
                    self.log("  開始位置から大きく離れるので、中止します")
                    self.rec.fail("drift")
                    return False
                self.goto(nx, ny, p["z"], p["roll"])
                continue
            if a.gap > HOVER_GAP + 0.004:   # 位置が合った → 大豆の中心の 1cm 上まで下ろして、もう一度合わせる
                dz = min(a.gap - HOVER_GAP, 0.04)
                self.log(f"  合いました。{dz * 100:.1f}cm 下ろします")
                self.goto(p["x"], p["y"], p["z"] - dz, p["roll"])
                continue
            break
        else:
            self.log("  合いませんでした (回数の上限)")
            self.rec.fail("align_no_converge")
            return False
        # 最後: 大豆の中心の高さまで下ろして、閉じる
        a = self.analyze()
        if a is None or a.error_mm > max(TOL_NEAR_MM * 1.5, TOL_FAR_MM * 1.3):
            self.log("  最後の確認で、位置が合っていません")
            self.rec.fail("final_check")
            return False
        p = self.tip()
        z_goal = bean_center_z() + CLOSE_ABOVE
        if z_goal < arm.cfg.z_min:
            self.log(f"  大豆の高さまで下ろすと下限 (z={arm.cfg.z_min}) を割ります。中止します")
            self.rec.fail("below_zmin")
            return False
        self.log(f"  大豆の中心の高さまで {a.gap * 100:.1f}cm 下ろして閉じます")
        with self.rec.phase("descend"):
            # 下ろすと、先端は約 0.27 × 下ろす量 だけ、前へずれる (肘の遊び。実測 5 回で前後 -6〜-9mm)。先に、その分だけ後ろへ寄せる
            q = arm.measured()
            bx, by = to_world(-DESCENT_FRONT_RATIO * a.gap * 1000, -DESCENT_LEFT_RATIO * a.gap * 1000, q["shoulder_pan"])
            self.goto(p["x"] + bx / 1000, p["y"] + by / 1000, z_goal, p["roll"])
        with self.rec.phase("refine"):
            if not self.refine_at_level(z_goal):
                return False
        p = self.tip()
        if not close:
            self.log("  --no-close: 大豆の高さで、開いたまま止めます")
            return True
        with self.rec.phase("close"):
            grip = arm.set_gripper(arm.cfg.gripper_closed)
        self.log(f"  閉じました: 実測 {grip['measured']} (空 {arm.cfg.gripper_empty_closed}) 挟んでいる={grip['holding']}")
        with self.rec.phase("lift"), arm.travel(settle_tol=2.5, settle_s=1.0):
            self.goto(p["x"], p["y"], z_goal + LIFT_M, p["roll"])
        gv = arm.measured()["gripper"]
        holding = arm.cfg.grasp_margin < gv - arm.cfg.gripper_empty_closed and gv < arm.cfg.grasp_max
        self.log(f"  持ち上げました: グリッパー {arm.measured()['gripper']:.1f} 挟んでいる={holding}")
        if not holding:
            self.rec.fail("empty_after_lift")
        return bool(holding)


def main() -> None:
    ap = argparse.ArgumentParser(description="手首カメラだけで、皿の上の大豆を 1 粒掴む")
    ap.add_argument("--remote-ip")
    ap.add_argument("--allow-motion", action="store_true", help="腕を動かす (必須)")
    ap.add_argument("--no-close", action="store_true", help="大豆の高さまで下ろして、閉じずに止める (位置の確認用)")
    ap.add_argument("--drop", nargs=3, type=float, metavar=("X", "Y", "Z"), help="掴んだあと、この手先の位置 [m] へ運んで放す")
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip(args.remote_ip)))
    g = WristGrasp(arm)
    try:
        ok = g.grasp(close=not args.no_close)
        print("✅ 掴めました" if ok else "❌ 掴めませんでした")
        if ok and args.drop:
            x, y, z = args.drop
            p = g.tip()
            g.goto(p["x"], p["y"], max(p["z"], z), p["roll"])
            g.goto(x, y, z, p["roll"])
            arm.set_gripper(arm.cfg.gripper_open)
            print("放しました")
    except (GraspError, arm_control.ArmError, kin.IKError) as e:
        print(f"■ {e}")
    except KeyboardInterrupt:
        print("\n⏹ 停止します")
        arm.stop()


if __name__ == "__main__":
    main()
