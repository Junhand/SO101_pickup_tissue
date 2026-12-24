"""
wrist_grasp.py — 手首カメラ (Gemini) だけで、皿の上の大豆 1 粒をピンセットで掴む (起動は scripts/grasp.py)。

前提: 腕は、掴みたい大豆の近く (ピンセットの先端の前後左右 数 cm 以内、床から 7cm 前後) の真上にある。
手順 (今日の手動の手順と同じ):
  1. 手首画像で、ピンセットの軸 (先端の真下) に最も近い大豆を探す。先端の高さと、設定した皿の面の高さ (surface_h_m) から、
     大豆の中心 (面の 4mm 上) までの距離 D を求め、先端の真下の画素 (視差を補正) と、画素/mm を求める。
     (深度は、高さの決定には使わない。誤差が大きいため。設定とずれていたら警告するだけ)
  2. 画像の差から、前後左右の修正量 [mm] を求めて動かす。許容 (3mm → 1.5mm) に入るまで繰り返す。
  3. 先端が、大豆の中心の 1cm 上になるまで下ろし、もう一度合わせる。
  4. 大豆の中心の高さまで下ろして閉じ、持ち上げて、挟んだか確認する。
向き: 画像の右 = ロボットの右 (-y)、画像の下 = 後ろ (-x)。
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import beans, wrist

W = config.WRIST
F_PX = float(W["f_px"])
CENTER = tuple(float(v) for v in W["center"])
TIP_PX = tuple(float(v) for v in W["tip_px"])
D_TIP = float(W["d_tip_m"])           # カメラから先端までの距離 [m]
BEAN_MM = float(W["bean_mm"])
BEAN_R = 0.004                        # 大豆の中心は、乗っている面の 4mm 上 [m]
SURFACE_H = float(config.TARGET.get("surface_h_m", 0.008))   # 大豆が乗っている面 (皿の底) の、床からの高さ [m]。config.json の target で設定


def bean_center_z() -> float:
    """大豆の中心の高さ (手先の z と同じ座標) = 床 + 面の高さ + 大豆の半径。"""
    return config.FLOOR_Z + SURFACE_H + BEAN_R
PITCH = 90.0
TOL_FAR_MM, TOL_NEAR_MM = 3.0, 1.5    # 位置の許容。先端が大豆の中心の 1.6cm より上なら FAR、以下なら NEAR
NEAR_GAP = 0.016
HOVER_GAP = 0.010                     # 最後に合わせるときの、先端の大豆の中心からの高さ [m]
STEP_FAR_MM, STEP_NEAR_MM = 15.0, 6.0  # 1 回に動かす上限
MAX_DRIFT_M = 0.05                    # 開始位置からの横方向のずれの上限
MAX_ITER = 10
LIFT_M = 0.04


class GraspError(RuntimeError):
    pass


def px_per_mm(d: float) -> float:
    return F_PX / (d * 1000.0)


def axis_pixel(d: float) -> tuple[float, float]:
    """大豆の中心までの距離 d [m] のとき、先端の真下 (ピンセットの軸の上) に見える画素 (視差の補正)。"""
    k = D_TIP / d
    return CENTER[0] + (TIP_PX[0] - CENTER[0]) * k, CENTER[1] + (TIP_PX[1] - CENTER[1]) * k


def correction_mm(bean_xy: tuple[float, float], d: float) -> tuple[float, float]:
    """大豆を先端の真下へ寄せる、腕の動き (前 mm, 左 mm)。画像の右 = ロボットの右、画像の下 = 後ろ。"""
    ax, ay = axis_pixel(d)
    s = px_per_mm(d)
    return -(bean_xy[1] - ay) / s, -(bean_xy[0] - ax) / s


@dataclass
class Analysis:
    bean: beans.Bean
    d_center: float      # カメラから大豆の中心までの距離 [m]
    gap: float           # 先端が、大豆の中心より上にある高さ [m] (負なら下)
    dx_mm: float
    dy_mm: float
    image: np.ndarray

    @property
    def error_mm(self) -> float:
        return float(np.hypot(self.dx_mm, self.dy_mm))


def surface_depth(depth: np.ndarray, color: np.ndarray, bean: beans.Bean) -> float | None:
    """大豆の周りの、白い皿の面までの距離 [m] (中央値)。取れなければ None。"""
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - bean.x, yy - bean.y)
    r = max(bean.diameter_px / 2, 10.0)
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    plate = (hsv[..., 1] < 50) & (hsv[..., 2] > 195)
    ring = (rr > 1.1 * r + 6) & (rr < 2.4 * r + 12) & plate & (depth > 0.04) & (depth < 0.6)
    if ring.sum() < 40:
        return None
    return float(np.median(depth[ring]))


class WristGrasp:
    def __init__(self, arm: arm_control.Arm, log=print, save_dir: Path | None = None):
        self.arm, self.log = arm, log
        self.save_dir = save_dir or config.output_dir()
        self.n_images = 0

    # ---- 計測
    def capture(self, n: int = 3) -> tuple[np.ndarray, np.ndarray | None]:
        frames = []
        for _ in range(n):
            f = wrist.frame(self.arm.robot)
            if f is None:
                raise GraspError("手首カメラの画像が取れません (pi/sensor_server.py gemini は起動していますか)")
            frames.append(f)
            time.sleep(0.05)
        if frames[-1].get("depth") is None:
            return frames[-1]["color"], None
        depth = np.stack([f["depth"] for f in frames]).astype(np.float32)
        depth = np.where(depth > 0, depth, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(depth, axis=0)
        return frames[-1]["color"], np.nan_to_num(med, nan=0.0)

    def analyze(self) -> Analysis | None:
        color, depth = self.capture()
        z = kin.pose_of(self.arm.measured())["z"]
        gap = z - bean_center_z()                       # 先端が、大豆の中心より上にある高さ [m]
        d_c = D_TIP + gap                                # カメラから大豆の中心までの距離 [m]
        if d_c < 0.05:
            raise GraspError(f"先端が大豆の中心より {abs(gap) * 100:.1f}cm 下です。設定 (floor_z, surface_h_m) を確認してください")
        s = px_per_mm(d_c)
        ax, ay = axis_pixel(d_c)
        bean = beans.local_bean(color, (ax, ay), radius=70.0, diam_px=s * BEAN_MM * 0.8)
        if bean is None:
            return None
        if not (0.35 * BEAN_MM * s <= bean.diameter_px <= 1.3 * BEAN_MM * s):
            self.log(f"  検出した塊の大きさ {bean.diameter_px:.0f}px が、大豆の見込み (約 {0.75 * BEAN_MM * s:.0f}px) と違います")
            return None
        if depth is not None and (ds := surface_depth(depth, color, bean)) is not None:
            expect = D_TIP + gap + BEAN_R
            if abs(ds - expect) > 0.025:
                self.log(f"  ⚠️ 深度では、面までの距離 {ds * 100:.1f}cm (設定からの見込み {expect * 100:.1f}cm)。皿の高さ surface_h_m を確認してください")
        dx, dy = correction_mm((bean.x, bean.y), d_c)
        a = Analysis(bean, d_c, gap, dx, dy, color)
        self._save(a)
        return a

    def _save(self, a: Analysis) -> None:
        self.n_images += 1
        vis = beans.draw(a.image, [a.bean], a.bean)
        ax, ay = axis_pixel(a.d_center)
        cv2.drawMarker(vis, (round(ax), round(ay)), (255, 0, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.imwrite(str(self.save_dir / f"grasp_{self.n_images:02d}.png"), vis)

    # ---- 動き
    def tip(self) -> dict:
        return kin.pose_of(dict(zip(kin.ARM_JOINTS, self.arm._start())))   # 指令基準 (ずれが積み重ならない)

    def goto(self, x: float, y: float, z: float, roll: float) -> None:
        self.arm.move_tip(x, y, max(z, self.arm.cfg.z_min), PITCH, roll)

    # ---- 掴む
    def grasp(self) -> bool:
        arm = self.arm
        start = self.tip()
        arm.set_gripper(arm.cfg.gripper_open)
        for it in range(1, MAX_ITER + 1):
            a = self.analyze()
            if a is None:
                self.log("  先端の近くに、大豆を見つけられません")
                return False
            p = self.tip()
            near = a.gap <= NEAR_GAP
            tol = TOL_NEAR_MM if near else TOL_FAR_MM
            self.log(f"[{it}] 大豆 ({a.bean.x:.0f},{a.bean.y:.0f})px 直径 {a.bean.diameter_px:.0f}px / 先端は大豆の中心の {a.gap * 100:+.1f}cm 上 / "
                     f"修正 前後 {a.dx_mm:+.1f} 左右 {a.dy_mm:+.1f} mm (許容 {tol}mm)")
            if a.error_mm > tol:
                step_max = STEP_NEAR_MM if near else STEP_FAR_MM
                k = min(1.0, step_max / a.error_mm)
                nx, ny = p["x"] + a.dx_mm * k / 1000, p["y"] + a.dy_mm * k / 1000
                if np.hypot(nx - start["x"], ny - start["y"]) > MAX_DRIFT_M:
                    self.log("  開始位置から大きく離れるので、中止します")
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
            return False
        # 最後: 大豆の中心の高さまで下ろして、閉じる
        a = self.analyze()
        if a is None or a.error_mm > TOL_NEAR_MM * 1.5:
            self.log("  最後の確認で、位置が合っていません")
            return False
        p = self.tip()
        z_goal = bean_center_z() - 0.001          # 今日の手動の成功例と同じ: 大豆の中心の 1mm 下
        if z_goal < arm.cfg.z_min:
            self.log(f"  大豆の高さまで下ろすと下限 (z={arm.cfg.z_min}) を割ります。中止します")
            return False
        self.log(f"  大豆の中心の高さまで {a.gap * 100:.1f}cm 下ろして閉じます")
        self.goto(p["x"], p["y"], z_goal, p["roll"])
        grip = arm.set_gripper(arm.cfg.gripper_closed)
        self.log(f"  閉じました: 実測 {grip['measured']} (空 {arm.cfg.gripper_empty_closed}) 挟んでいる={grip['holding']}")
        self.goto(p["x"], p["y"], z_goal + LIFT_M, p["roll"])
        holding = arm.measured()["gripper"] - arm.cfg.gripper_empty_closed > arm.cfg.grasp_margin
        self.log(f"  持ち上げました: グリッパー {arm.measured()['gripper']:.1f} 挟んでいる={holding}")
        return bool(holding)


def main() -> None:
    ap = argparse.ArgumentParser(description="手首カメラだけで、皿の上の大豆を 1 粒掴む")
    ap.add_argument("--remote-ip")
    ap.add_argument("--allow-motion", action="store_true", help="腕を動かす (必須)")
    ap.add_argument("--drop", nargs=3, type=float, metavar=("X", "Y", "Z"), help="掴んだあと、この手先の位置 [m] へ運んで放す")
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip(args.remote_ip)))
    g = WristGrasp(arm)
    try:
        ok = g.grasp()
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
