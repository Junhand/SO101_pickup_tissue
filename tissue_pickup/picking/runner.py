"""
runner.py — LLM に確認させながら、床の大豆をピンセットで掴んで背面の箱に入れる (起動は scripts/pick.py)。

手順はコードで固定。LLM (`claude -p`, 定額プラン) は区切りで画像を見て判断する:
  ① 測定の枠は大豆に合っているか (見つからない/違う場合は、点を答えて測り直す)
  ② 下ろしてよいか。必要なら前後左右に動かして位置を直す (合計 3cm まで)
  ③ 掴めたか  ④ (測定で判定できないとき) 床から無くなったか
  ⑤ 掴めなかったとき、位置の直し方 (上限はコードが決める) → 測り直さず、直した位置でその場で掴み直す
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.llm import client as llm_client
from tissue_pickup.picking import correction
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import camera
from tissue_pickup.vision import detect, handeye
from tissue_pickup.vision import pointing
from tissue_pickup.vision import wrist as wrist_camera
from tissue_pickup import safety

# 手先 (ピンセットの先) の高さは床からの高さで決める。大豆は小さいので、真上でもあまり高くせず、掴む高さは床すれすれ。
# config.json の "target" の hover_h_m / mid_h_m / grasp_h_m で変えられる (床 -0.10 m の場合: 真上 -0.03 / 下ろす直前 -0.07 / 掴む -0.094)
_T = config.TARGET
HOVER_Z, MID_Z, GRASP_Z = (round(config.FLOOR_Z + float(_T.get(k, d)), 4) for k, d in
                           (("hover_h_m", 0.07), ("mid_h_m", 0.03), ("grasp_h_m", 0.006)))
PITCH = 90.0                   # 爪 (ピンセット) の向き [度]。90 = 真下。ピンセットは手先より 5.6cm 長いので、真下から傾くと先端が前後にずれる (5° で約 5mm)
NUDGE_M, MAX_ADJUST_M = 0.001, 0.03  # 修正量の単位 (1mm) と、学習した目標からの修正の合計の上限 [m]
STEP_MAX_M = 0.006             # 画像を見て 1 回に動かす上限 (大豆は数 mm の精度が要る)
PROBE_M = 0.01                 # 向きを覚えるために試しに動かす量
MAX_ATTEMPTS = 3               # 1 個につき掴む回数 (と、測定からやり直す回数) の上限
HOVER_CHECKS, MID_CHECKS = 50, 50   # 画像を確認して位置を直す回数の上限 (真上 / 下ろす直前)
EXT_X, EXT_Y = (0.12, 0.34), (-0.19, 0.19)  # 通常の作業範囲 (config.json の arm) より広げて許す手先の範囲 [m]
CLAMP_M = 0.015                # 広げた範囲もこれ以内の超過なら、端に寄せて掴みに行く (爪の幅で届く見込み)
FIX_XY_MAX = 0.02              # 掴み損ねの修正: 前後左右の合計の上限 [m]
FIX_Z = (-0.004, 0.010)         # 掴む高さの修正の範囲 [m] (下限は arm の z_min でも制限)
FIX_ROLL = 30.0                # 手首の回転の修正の上限 [度]
FIX_STEP = {"dx_mm": 5.0, "dy_mm": 5.0, "dz_mm": 3.0, "droll_deg": 15.0}  # 1 回の提案で変えられる量
MAX_CONSECUTIVE_FAILURES = 2   # --watch: 続けてこの回数うまくいかなければ終了
LEARN_ADJUST_M = 0.04          # --learn: 補正の記録が無いうちは大きくずれるので、画像で直せる量を広げる
LEARN_MIN_GAP_M = 0.05         # --learn: 記録済みの場所からこれ以上離れた所に置いてもらう
LEARN_MAX_FAILURES = 3         # --learn: 続けてこの回数うまくいかなければ終了
WARN_S = 5.0                   # 動き出す前の予告時間
POLL_S = 1.5
SAME_SPOT_M = 0.006            # この範囲に留まれば「置かれて静止」
IGNORE_SPOT_M = 0.015          # 諦めた場所からこれ以上動くまで、同じ物は掴まない
MOVING_RATIO = 0.01            # 床の範囲で深度が 4cm 以上変わった画素の割合がこれを超えたら「動きあり」
IDLE_TIMEOUT_S = 600.0
WAIT_LLM_INTERVAL_S = 10.0     # 待機中に SAM3.1 が見つけられないとき、Claude に聞く間隔の下限 (床が変わらなければ聞かない)
MAX_SPEED = 1.5                # --speed の上限 (手先 7→10.5cm/秒、関節 30→45度/秒)

SYSTEM = """You check camera images for a small robot arm (on a mobile base that does not move while picking) that picks ONE
soybean (about 8 mm) from the floor with TWEEZERS fixed to its gripper and drops it into a box behind itself. The motion
procedure is fixed and proven; you only judge images.
WRIST = colour camera (Orbbec Gemini 305) mounted on the arm, looking toward the tweezer tips. FIXED = colour camera (RealSense
D435) on the front of the robot base, seeing the floor in front of the arm and the arm itself.
Judge only what you can actually see; if you cannot tell, say so (null / "abort"). Follow the operator instruction if any,
but never claim success you cannot see. The tweezer tips must close ON the bean: a bean next to the tips or under one tip is a miss.
People in the background or away from the arm and the bean are normal and are NOT a danger: ignore them and continue.
Only a hand or body part touching or right next to the tweezers, arm or bean (inside the arm's working space) is a danger.
When a grasp failed you may be asked how to change the next attempt; learn from the earlier failures listed and do not repeat
a change that did not help. Reply with ONLY the JSON object requested, "reason" in short Japanese."""


class Stop(RuntimeError):
    pass


def announce(text: str) -> None:
    print(f"🔊 {text}")
    try:
        subprocess.run(["say", text], timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def depth_now() -> np.ndarray:
    return handeye.median_depth(camera.fetch_frames(5))


def moving_ratio(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = camera.ROI
    a, b = a[y1:y2, x1:x2], b[y1:y2, x1:x2]
    return float(np.mean((a > 0) & (b > 0) & ((a < 1.5) | (b < 1.5)) & (np.abs(a - b) > 0.04)))


def fit_target(x: float, y: float) -> tuple[float, float, str] | None:
    """掴む位置を広げた範囲に収める。戻り値 (x, y, 注意書き)。大きく外れていれば None。"""
    cx, cy = float(np.clip(x, *EXT_X)), float(np.clip(y, *EXT_Y))
    over = float(np.hypot(cx - x, cy - y))
    if over > CLAMP_M:
        return None
    return cx, cy, (f"範囲の端に {over * 100:.1f}cm 寄せました" if over > 1e-6 else "")


@contextlib.contextmanager
def wide_range(arm: arm_control.Arm):
    """この間だけ、手先の許可範囲を EXT_X / EXT_Y まで広げる (終わったら必ず戻す)。"""
    saved = arm.cfg.x_range, arm.cfg.y_range
    arm.cfg.x_range = (min(saved[0][0], EXT_X[0]), max(saved[0][1], EXT_X[1]))
    arm.cfg.y_range = (min(saved[1][0], EXT_Y[0]), max(saved[1][1], EXT_Y[1]))
    try:
        yield
    finally:
        arm.cfg.x_range, arm.cfg.y_range = saved


def apply_speed(arm: arm_control.Arm, speed: float) -> None:
    """このプログラムの間だけ腕の動きを speed 倍にする (設定ファイルと他のツールは変えない)。"""
    speed = float(np.clip(speed, 1.0, MAX_SPEED))
    arm.cfg.tip_speed *= speed
    arm.cfg.joint_speed *= speed
    arm.cfg.replay_speed *= speed


class Runner:
    def __init__(self, arm: arm_control.Arm, model: str = "", instruction: str = "", ask=input, auto: bool = False):
        self.arm, self.model, self.instruction, self.ask = arm, model, instruction, ask
        self.auto = auto
        self.fast = False            # True: 最初の挑戦は下ろす前の確認を 1 回にする
        self.settle_waypoints = True # False: 中間点では静定を待たない
        self.ref_cache: tuple | None = None
        self.spot_note = ""   # reachable_spot が None を返した理由 (待機中の表示用)
        self.wait_llm: tuple[float, np.ndarray] | None = None   # 待機中に Claude が「無い」と答えた時刻と、そのときの深度
        self.learn = False             # True: 掴み位置を覚える (--learn)
        self.max_adjust = MAX_ADJUST_M
        self.llm_seconds, self.llm_calls = 0.0, 0
        self.new_item()

    def new_item(self) -> None:
        """次の対象に移るときに、掴み損ねの修正と記録を消す。"""
        self.grabs = 0                # この対象で爪を閉じた回数
        self.recorded = False         # この対象で掴み位置を記録したか
        self.fix = {"dx": 0.0, "dy": 0.0, "dz": 0.0, "roll": 0.0}
        self.history: list[str] = []
        self.tries = 0                # この対象に腕を伸ばした回数

    @contextlib.contextmanager
    def timed(self, label: str):
        t0 = time.monotonic()
        try:
            yield
        finally:
            print(f"  ⏱ {label}: {time.monotonic() - t0:.1f}秒")

    @contextlib.contextmanager
    def llm_timer(self, images: int):
        t0 = time.monotonic()
        try:
            yield
        finally:
            dt = time.monotonic() - t0
            self.llm_seconds, self.llm_calls = self.llm_seconds + dt, self.llm_calls + 1
            print(f"  ⏱ LLM: {dt:.1f}秒 (画像 {images} 枚)")

    def go_ready(self) -> None:
        self.arm.go_ready(settle=self.settle_waypoints)

    def propose_fix(self, x: float, y: float, z: float, roll: float, images: list) -> None:
        """掴み損ねた画像と履歴を LLM に見せ、掴み直す位置の修正を受け取る (上限つきで self.fix に反映)。"""
        a = self.llm(
            f"The grasp FAILED. Target was x={x:.3f} (forward) y={y:.3f} (robot's left) z={z:.3f} (floor is z={handeye.FLOOR_Z:.2f}), wrist roll "
            f"{roll:.0f} deg. Changes already applied to the learned target: {json.dumps(self.fix)}.\n"
            f"Earlier failures for this item: {self.history or 'none'}\nAT GRASP images were taken with tweezers open at grasp "
            "height just before closing; AFTER images after closing and lifting. The arm will correct its position and grab again right "
            "away without measuring again, and the failed grasp may have pushed the soybean: use the AFTER images to see where it "
            "is now. How should the gripper move for the next grasp? dx_mm +forward, dy_mm "
            "+left, dz_mm negative = lower, droll_deg rotates the wrist. Use 0 for what should not change. "
            'JSON: {"dx_mm": number, "dy_mm": number, "dz_mm": number, "droll_deg": number, "seen": str, "reason": str}',
            images)
        if a is None:
            return
        try:
            step = {k: float(np.clip(float(a.get(k) or 0.0), -lim, lim)) for k, lim in FIX_STEP.items()}
        except (TypeError, ValueError):
            print("  LLM の修正案を数値として読めません。変更しません")
            return
        dx, dy = self.fix["dx"] + step["dx_mm"] / 1000, self.fix["dy"] + step["dy_mm"] / 1000
        size, limit = float(np.hypot(dx, dy)), max(FIX_XY_MAX, self.max_adjust)
        if size > limit:
            dx, dy = dx * limit / size, dy * limit / size
        self.fix = {"dx": round(dx, 4), "dy": round(dy, 4),
                    "dz": round(float(np.clip(self.fix["dz"] + step["dz_mm"] / 1000, *FIX_Z)), 4),
                    "roll": float(np.clip(self.fix["roll"] + step["droll_deg"], -FIX_ROLL, FIX_ROLL))}
        self.history.append(f"at x={x:.3f} y={y:.3f} z={z:.3f} roll={roll:.0f}: {str(a.get('seen', ''))[:120]}")
        print(f"  位置の修正 (学習した目標から): 前後 {self.fix['dx'] * 1000:+.1f}mm 左右 {self.fix['dy'] * 1000:+.1f}mm "
              f"高さ {self.fix['dz'] * 1000:+.1f}mm 手首 {self.fix['roll']:+.0f}度")

    def check_stop(self) -> None:
        if Path(self.arm.cfg.stop_file).exists():
            raise Stop("緊急停止中です (STOP)")

    def llm(self, question: str, images: list) -> dict | None:
        self.check_stop()
        print("  LLM が画像を確認中...")
        text = f"Operator instruction: {self.instruction or '(none)'}\n{question}"
        try:
            with self.llm_timer(len(images)):
                answer = llm_client.ask_json(SYSTEM, text, images, self.model)
        except llm_client.LLMError as e:
            print(f"  ❌ {e}")
            if self.auto:   # 人がいない前提なので、LLM が使えなければ続けない
                raise Stop("LLM を呼び出せないので自動実行を終了します") from None
            return None
        print(f"  LLM: {json.dumps(answer, ensure_ascii=False)}")
        return answer

    def confirm(self, message: str) -> bool:
        """進めてよいかの確認。--auto では開始時の確認で代える (緊急停止は常に有効)。"""
        if self.auto:
            self.check_stop()
            print(f"(自動) {message}")
            return True
        return self.ask(f"{message} [y/N]: ").strip().lower() == "y"

    def camera_images(self) -> list:
        """LLM に見せる画像: 手首 (Gemini 305) と、前面の固定カメラ (D435 のカラー。無ければ赤外線)。"""
        wrist = wrist_camera.image(self.arm.robot)
        images = [("WRIST", wrist)] if wrist is not None else []
        try:
            f = camera.fetch_frame()
            images.append(("FIXED", f["color"] if "color" in f else cv2.cvtColor(f["ir"], cv2.COLOR_GRAY2BGR)))
        except camera.LocalizeError as e:
            print(f"  ⚠️ 前面カメラの画像がありません: {e}")
        return images

    def ask_human(self, message: str) -> bool | None:
        """人にしか分からない質問。--auto では答えが無いので None。"""
        if self.auto:
            return None
        return self.confirm(message)

    # ------------------------------------------------------------ 対象を見つける
    def locate_by_point(self) -> tuple[dict, np.ndarray] | str:
        """Claude の点指定で測る。成功は (結果, 画像)。"none" 見えない / "error" 測れない。"""
        self.check_stop()
        print("  Claude に大豆の位置を点で答えさせます...")
        try:
            with self.llm_timer(1):
                out = pointing.localize(self.instruction, self.model)
        except llm_client.LLMError as e:
            print(f"  ❌ {e}")
            if self.auto:
                raise Stop("LLM を呼び出せないので自動実行を終了します") from None
            return "error"
        except (camera.LocalizeError, handeye.CalibrationError) as e:
            print(f"  測れません: {str(e)[:150]}")
            return "error"
        return "none" if out is None else out

    def confirm_target(self, overlay: np.ndarray) -> bool:
        a = self.llm('The green box marks what the detector chose. Is it a soybean lying on the floor in front of '
                     'the robot? JSON: {"ok": bool, "reason": str}', [("DETECTION", overlay)])
        return a is not None and a.get("ok") is True

    def find_target(self) -> tuple[dict, np.ndarray] | str:
        """SAM3.1 で測り、見つからないか対象違いなら Claude の点指定で測り直す。
        戻り値は (結果, 画像)、または attempt の結果 "none" / "retry"。"""
        found, vis = detect.localize_tissue()
        rejected = False
        if found["detected"]:
            if found["base_xyz"] is None:
                raise Stop(f"土台座標が出せません: {found['base_error']}")
            overlay = vis
            if self.confirm_target(overlay):
                return {**found, "source": "sam"}, overlay
            rejected = True
        else:
            print(f"SAM3.1 では床の大豆が見つかりません: {found['error'][:150]}")
        alt = self.locate_by_point()
        if not isinstance(alt, str) and self.confirm_target(alt[1]):
            return alt
        if not rejected and alt == "none":
            return "none"
        if self.auto:
            print("対象を確認できないので、動かずに測定からやり直します")
            return "retry"
        raise Stop("大豆と確認できる対象がありません (output/localize.png を確認)")

    def floor_after_drop(self, source: str, spot: list[float]) -> tuple[str, str]:
        """落とした後、掴んだ場所 (spot) に大豆が残っていないか。床の別の場所の大豆は数えない。
        SAM3.1 が見落とした物は SAM3.1 では確認できないので、点指定で測った場合は点指定で調べる。"""
        if source == "sam":
            return detect.floor_status(spot[:2])
        out = self.locate_by_point()
        if out == "none":
            return "clear", "床の上に大豆は見えません (Claude)"
        if out == "error":
            return "unknown", "判定できません (Claude)"
        base = out[0]["base_xyz"]
        if np.hypot(base[0] - spot[0], base[1] - spot[1]) > 0.02:
            return "clear", f"掴んだ場所には残っていません (別の大豆: {base})"
        return "remains", f"掴んだ場所に残っています: base_xyz={base}"

    # ------------------------------------------------------------ 画像を見ながらの位置合わせ
    def probe_directions(self, x: float, y: float, roll: float) -> list:
        """前と左 (届かなければ逆) に少し動かして撮り、画像上の向きの手本にする。腕は (x, y) に戻る。"""
        refs = [(f"REF start {n}", im) for n, im in self.camera_images()]
        for axis, names in ((0, ("forward", "backward")), (1, ("left", "right"))):
            for sign, name in zip((1, -1), names):
                point = [x, y]
                point[axis] += sign * PROBE_M
                try:
                    self.arm.move_tip(point[0], point[1], HOVER_Z, PITCH, roll)
                except (arm_control.ArmError, kin.IKError) as e:
                    if "緊急停止" in str(e):
                        raise
                    continue
                refs += [(f"REF moved {PROBE_M * 100:.0f}cm {name} {n}", im) for n, im in self.camera_images()]
                break
        self.arm.move_tip(x, y, HOVER_Z, PITCH, roll)
        return refs

    def direction_refs(self, x: float, y: float, roll: float) -> list:
        """向きの手本画像。起動中は使い回し、手首の向きが変わったときだけ撮り直す。"""
        if self.ref_cache is None or abs(self.ref_cache[0] - roll) > 1.0:
            with self.timed("向きの手本を撮影"):
                self.ref_cache = (roll, self.probe_directions(x, y, roll))
        return self.ref_cache[1]

    def align(self, z: float, checks: int, base: tuple, roll: float, refs: list, extra: str,
              check_only: bool = False) -> tuple[str, str]:
        """画像を見る → 動かす → また見る。戻り値 (action, 説明)。現在位置は self.xy。
        action: "descend" 下ろしてよい / "abort" 危険 / "retry" それ以外 (測定からやり直す)。
        check_only: 動かさず 1 回だけ確認し、調整が必要なら "adjust" を返す。"""
        moves: list[str] = []
        previous: list = []
        for check in range(checks):
            x, y = self.xy
            now = self.camera_images()
            a = self.llm(
                f"The open gripper tip is {(z - handeye.FLOOR_Z) * 100:.1f} cm above the floor, over the planned grasp point "
                f"(x={x:.3f} forward, y={y:.3f} left, metres), check {check + 1}/{checks}. Will the soybean end up between the "
                "two open tweezer tips when lowered straight down? If it would miss, adjust like an operator nudging the arm: dx_mm "
                "(+ forward, - backward), dy_mm (+ robot's left, - right), each between -6 and 6 (1 mm units; a soybean is ~8 mm). REF images (if given) show "
                "how the view changes when the arm moves forward or left (maybe taken at another spot): use them for directions. Moves so far: "
                f"{moves or 'none'}. Compare PREVIOUS and NOW and undo a move that made the alignment worse. Actions: descend "
                "= good to go lower now; adjust = move and look again; retry = go back and measure again (soybean moved, or you "
                "cannot align or tell); abort = danger (the arm would collide, or a hand or body part is next to the gripper, arm or soybean). "
                'JSON: {"action": "descend"|"adjust"|"retry"|"abort", "dx_mm": number, "dy_mm": number, "reason": str}' + extra,
                [*refs, *[(f"PREVIOUS {n}", im) for n, im in previous], *[(f"NOW {n}", im) for n, im in now]])
            if a is None:
                return "retry", "LLM の確認に失敗しました"
            action = a.get("action")
            if action == "descend":
                return "descend", "LLM は下ろしてよいと判断しました"
            if action == "abort":
                return "abort", "LLM は中止と答えました"
            if action != "adjust":
                return "retry", "LLM はやり直し (または判断できない) と答えました"
            if check_only:
                return "adjust", "LLM は調整が必要と答えました"
            if check == checks - 1:
                break
            try:
                dx, dy = (float(np.clip(float(a.get(k) or 0) * NUDGE_M, -STEP_MAX_M, STEP_MAX_M))
                          for k in ("dx_mm", "dy_mm"))
            except (TypeError, ValueError):
                return "retry", "LLM の修正量を数値として読めません"
            # 修正の合計は max_adjust まで (超える分は切り詰める)
            ox, oy = x + dx - base[0], y + dy - base[1]
            size = float(np.hypot(ox, oy))
            if size > self.max_adjust:
                ox, oy = ox * self.max_adjust / size, oy * self.max_adjust / size
            nx, ny = base[0] + ox, base[1] + oy
            if np.hypot(nx - x, ny - y) < 0.001:
                return "retry", f"これ以上は修正できません (合計 {self.max_adjust * 1000:.0f}mm の上限)"
            try:
                self.arm.move_tip(nx, ny, z, PITCH, roll)
            except (arm_control.ArmError, kin.IKError) as e:
                if "緊急停止" in str(e):
                    raise
                return "retry", f"修正できません: {e}"
            moves.append(f"dx {(nx - x) * 1000:+.1f}mm dy {(ny - y) * 1000:+.1f}mm")
            self.xy = (nx, ny)
            previous = now
        return "retry", f"{checks} 回確認しても位置が合いませんでした"

    # ------------------------------------------------------------ 1 回の挑戦
    def attempt(self) -> str:
        t0, llm0, calls0 = time.monotonic(), self.llm_seconds, self.llm_calls
        try:
            with wide_range(self.arm):
                return self._attempt()
        finally:
            total, llm = time.monotonic() - t0, self.llm_seconds - llm0
            print(f"⏱ この挑戦: 合計 {total:.0f}秒 (LLM {llm:.0f}秒 / {self.llm_calls - calls0} 回、その他 {total - llm:.0f}秒)")

    def _attempt(self) -> str:
        """測定して掴みに行く。掴み損ねたら位置を直して、その場で掴み直す。
        戻り値: "success" | "retry" (測定からやり直す) | "none" (床に無い) | "skip" (届かない/危険/掴めないので終了)。
        続けられない場合は Stop。"""
        arm = self.arm
        if self.grabs >= MAX_ATTEMPTS:
            print(f"{MAX_ATTEMPTS} 回掴んでも箱に入らないので終了します")
            return "skip"
        if self.grabs:   # 測り直すので、前の位置の前後左右の修正は持ち越さない (高さと手首は残す)
            self.fix["dx"] = self.fix["dy"] = 0.0
        if not arm._folded(arm._vec(arm.measured())):
            print("腕がカメラの視野を遮らないように畳みます")
            with self.timed("腕を畳む"):
                arm.go_rest()
        with self.timed("測定と対象の確認"):
            seen = self.find_target()
        if isinstance(seen, str):
            return seen
        found, overlay = seen
        target = correction.predict(found["base_xyz"][:2])
        wanted = (target["x"] + self.fix["dx"], target["y"] + self.fix["dy"])
        print(f"測定 {np.round(found['base_xyz'], 3).tolist()} → 掴む位置 x={wanted[0]:.3f} y={wanted[1]:.3f} [{target['method']}]")
        for w in target["warnings"]:
            print(f"  ⚠️ {w}")
        plan = self.plan_grasp(*wanted)
        if plan is None:
            return "skip"
        if not self.confirm("腕を動かして真上へ移動します。周囲は安全ですか?"):
            raise Stop("中止しました")
        quick = self.fast and self.tries == 0 and not plan["near_body"]
        self.tries += 1
        with self.timed("真上へ移動"):
            self.go_ready()
            arm.set_gripper(arm.cfg.gripper_open)
            arm.move_tip(plan["x"], plan["y"], HOVER_Z, PITCH, plan["roll"])

        # 修正を入れる前の目標 (修正の上限の基準)
        base = (plan["x"] - self.fix["dx"], plan["y"] - self.fix["dy"])
        detection = ("DETECTION before moving", overlay)
        missed = 0
        while True:
            ending = self.lower_to_tissue(plan, base, detection, quick and not missed)
            if ending is not None:
                return ending
            x, y, roll, grasp_z = (plan[k] for k in ("x", "y", "roll", "grasp_z"))
            at_grasp = [(f"AT GRASP {label}", image) for label, image in self.camera_images()]
            with self.timed("掴んで持ち上げる"):
                grip = arm.set_gripper(arm.cfg.gripper_closed)
                arm.move_tip(x, y, HOVER_Z, PITCH, roll)
            self.grabs += 1
            after = self.camera_images()
            a = self.llm("The tweezers closed and lifted about 5 cm. Is the soybean held between the tweezer tips now? The jaw position value is "
                         f"{grip['measured']} (empty = {arm.cfg.gripper_empty_closed}; a single soybean may change it only slightly). "
                         'JSON: {"holding": true|false|null, "reason": str}', after)
            holding = None if a is None else a.get("holding")
            if holding is not True and holding is not False:
                holding = self.ask_human("LLM は判定できません。大豆を掴めていますか?")
            if holding:
                break
            missed += 1
            if self.grabs >= MAX_ATTEMPTS:
                arm.set_gripper(arm.cfg.gripper_open)
                self.go_ready()
                print(f"{MAX_ATTEMPTS} 回掴めなかったので終了します")
                return "skip"
            self.propose_fix(x, y, grasp_z, roll, at_grasp + [(f"AFTER {label}", image) for label, image in after])
            arm.set_gripper(arm.cfg.gripper_open)
            plan = self.plan_grasp(base[0] + self.fix["dx"], base[1] + self.fix["dy"])
            if plan is None:
                self.go_ready()
                return "skip"
            print(f"\n=== 位置を修正して掴み直します ({self.grabs + 1}/{MAX_ATTEMPTS} 回目) ===")
            arm.move_tip(plan["x"], plan["y"], HOVER_Z, PITCH, plan["roll"])

        if not self.confirm("掴めたと判断しました。背面の箱へ落とします。背面と周囲は空いていますか?"):
            raise Stop("掴んだまま真上で停止しています (scripts/manual.py の drop か open で操作できます)")
        with self.timed("箱へ落とす"):
            arm.drop_to_box()
        with self.timed("床の確認"):
            status, detail = self.floor_after_drop(found["source"], found["base_xyz"])
        print(detail)
        # 直して掴めた位置を記録するのは、1 回目で掴めて (掴み損ねで物が動いていない)、床から消えたと確認できた場合だけ
        # (--learn では、直さずに掴めた場合も記録する)
        if status == "clear" and not missed and not plan["moved"] and (self.learn or any(self.fix.values())):
            try:
                n = correction.add(found["base_xyz"][:2], [plan["x"], plan["y"]],
                                   note="llm teach" if self.learn else "llm fix")
                self.recorded = True
                print(f"掴めた位置を記録しました (計 {n} 点)")
            except correction.CorrectionError as e:
                print(f"記録しません: {e}")
        if status == "unknown":
            a = self.llm('After dropping, is there still a soybean lying on the floor in front of the robot (not in the '
                         'box on the robot)? JSON: {"on_floor": true|false|null, "reason": str}', self.camera_images()[-1:])
            if a is not None and a.get("on_floor") is False:
                status = "clear"
            elif a is not None and a.get("on_floor") is True:
                status = "remains"
            else:
                answer = self.ask_human("床から大豆は無くなりましたか?")
                status = "unknown" if answer is None else "clear" if answer else "remains"
        if status == "unknown":
            print("床から消えたか確認できませんでした")
            return "skip"
        return "success" if status == "clear" else "retry"

    def plan_grasp(self, wanted_x: float, wanted_y: float) -> dict | None:
        """掴みに行く位置・高さ・手首の向きを決めて、届くか調べる (動かさない)。掴みに行けなければ None。"""
        fitted = fit_target(wanted_x, wanted_y)
        if fitted is None:
            print(f"腕の届く範囲 (前 {EXT_X[0]}〜{EXT_X[1]}, 左右 ±{EXT_Y[1]}) から大きく外れています。置き直してください")
            return None
        x, y, moved = fitted
        normal = arm_control.ArmConfig.load()
        near_body = not (normal.x_range[0] <= x <= normal.x_range[1] and normal.y_range[0] <= y <= normal.y_range[1])
        if moved:
            print(f"  ⚠️ {moved}")
        if near_body:
            print("  ⚠️ 通常の作業範囲の外 (車体寄り/端) です。干渉に特に注意してください")
        roll = self.fix["roll"]
        grasp_z = float(max(GRASP_Z + self.fix["dz"], self.arm.cfg.z_min))
        try:
            self.arm.plan_tip(x, y, HOVER_Z, PITCH, roll)
            self.arm.plan_tip(x, y, grasp_z, PITCH, roll)
        except (arm_control.ArmError, kin.IKError) as e:
            if "緊急停止" in str(e):
                raise
            print(f"その姿勢では掴みに行けません: {e}")
            return None
        return {"x": x, "y": y, "roll": roll, "grasp_z": grasp_z, "moved": moved, "near_body": near_body}

    def lower_to_tissue(self, plan: dict, base: tuple, detection: tuple, quick: bool) -> str | None:
        """真上で位置を確認・調整してから、掴む高さまで下ろす。plan の x, y は調整後の値になる。
        下ろせたら None。下ろさずに戻った場合は attempt の結果 ("retry" / "skip")。"""
        arm, roll = self.arm, plan["roll"]
        extra = ""
        if plan["near_body"]:
            extra += (" The target is near the edge of the work area, close to the robot body: answer abort if the gripper or "
                      "arm looks like it could hit the robot, a wheel or a cable.")
        if self.history:
            extra += (f" Earlier failures for this item: {self.history}. The target already includes your changes {self.fix}. "
                      "A failed grasp may have pushed the soybean since the DETECTION image: judge from the NOW images.")
        if self.learn:
            extra += (" The arm is still learning where to grasp, so the planned point may be off by several cm. Move step by "
                      "step and answer descend only when the images clearly show the soybean between the tweezer tips.")
        x0, y0 = plan["x"], plan["y"]
        self.xy = (x0, y0)
        verdict = None
        if quick:   # --fast: 下ろす前の確認は 1 回。調整が必要と言われたら通常の位置合わせへ
            verdict = self.align(HOVER_Z, 1, base, roll, [detection], extra, check_only=True)
            if verdict[0] == "adjust":
                print(f"{verdict[1]}。通常の位置合わせに切り替えます")
                quick = False
        lower = "ここから下ろして掴みます。爪の位置を目で確認してください。よいですか?"
        if quick:
            stages = [(HOVER_Z, 0, [], lower)]
        else:
            refs = [detection, *self.direction_refs(x0, y0, roll)]
            # 真上 → 下ろす直前 の 2 段階で、画像を見ながら合わせる。どちらにも向きの手本を渡す (無いと左右を決められず、やり直しになる)
            stages = [(HOVER_Z, HOVER_CHECKS, refs, "ここから少し下ろします。爪の位置を目で確認してください。よいですか?"),
                      (MID_Z, MID_CHECKS, refs, lower)]
        for z, checks, stage_refs, question in stages:
            action, advice = verdict if quick else self.align(z, checks, base, roll, stage_refs, extra)
            x, y = self.xy
            plan["x"], plan["y"] = x, y
            print(f"{advice}。現在の目標 x={x:.3f} y={y:.3f} (この確認で {np.hypot(x - x0, y - y0) * 1000:.1f}mm 修正)")
            self.fix["dx"], self.fix["dy"] = round(x - base[0], 4), round(y - base[1], 4)
            if self.auto and action != "descend":
                if z < HOVER_Z:
                    arm.move_tip(x, y, HOVER_Z, PITCH, roll)
                self.go_ready()
                if action == "abort":
                    print("LLM が危険と判断したので、下ろさずに戻ります")
                    return "skip"
                print("位置が合わせられないので戻り、測定からやり直します")
                return "retry"
            if not self.confirm(question):
                arm.go_ready()
                raise Stop("中止しました")
            if z == HOVER_Z and not quick:
                arm.move_tip(x, y, MID_Z, PITCH, roll)
        with self.timed("下ろす"):
            report = arm.move_tip(plan["x"], plan["y"], plan["grasp_z"], PITCH, roll)
        if report.get("contact_suspected"):
            arm.move_tip(plan["x"], plan["y"], HOVER_Z, PITCH, roll)
            raise Stop(f"接触の疑いがあるので中止しました: {report['contact_suspected']}")
        return None

    # ------------------------------------------------------------ 置かれるのを待つ
    def should_ask_llm(self, depth: np.ndarray) -> bool:
        """前回 Claude が「無い」と答えてから、間隔があき、床の深度が変わっているときだけ聞く。"""
        if self.wait_llm is None:
            return True
        at, seen = self.wait_llm
        return time.time() - at >= WAIT_LLM_INTERVAL_S and moving_ratio(seen, depth) > MOVING_RATIO

    def reachable_spot(self, llm: str = "off", depth: np.ndarray | None = None) -> list[float] | None:
        """床の上の掴める位置にある大豆の土台座標。無ければ None。
        llm: SAM3.1 が見つけられないときの Claude の点指定。"off" 使わない / "poll" 待機中 (間引く) / "always" 必ず聞く。"""
        self.spot_note = ""
        found, _ = detect.localize_tissue()
        if not found["detected"]:
            self.spot_note = found.get("error", "")
            if llm == "off" or (llm == "poll" and not self.should_ask_llm(depth)):
                return None
            print("  SAM3.1 では見つからないので、Claude に聞きます")
            alt = self.locate_by_point()
            if isinstance(alt, str):
                if alt == "none":
                    self.wait_llm = (time.time(), depth if depth is not None else depth_now())
                    self.spot_note += " / Claude も見つけられません"
                return None
            found = alt[0]
        if found.get("base_xyz") is None:
            self.spot_note = f"座標に変換できません: {found.get('base_error')}"
            return None
        try:
            t = correction.predict(found["base_xyz"][:2])
            fitted = fit_target(t["x"], t["y"])
            if fitted is None:
                print("  届かない場所です")
                self.spot_note = "届かない場所です"
                return None
            with wide_range(self.arm):
                for z in (HOVER_Z, GRASP_Z):
                    self.arm.plan_tip(fitted[0], fitted[1], z, PITCH, 0.0)
        except (correction.CorrectionError, arm_control.ArmError, kin.IKError) as e:
            print(f"  届かない場所です: {str(e)[:80]}")
            self.spot_note = "届かない場所です"
            return None
        if self.learn and any(np.linalg.norm(np.subtract(found["base_xyz"][:2], p["find"])) < LEARN_MIN_GAP_M
                              for p in correction.load()):
            self.spot_note = "覚え済みの場所の近くです。別の場所に置いてください"
            return None   # 覚え済みの場所の近くは掴まない (別の場所に置き直してもらう)
        return found["base_xyz"]

    def wait_for_placement(self, ignored: list, timeout_s: float = IDLE_TIMEOUT_S) -> list[float] | None:
        """大豆が置かれて、手などが離れて静止するまで待つ。時間切れは None。腕は動かさない。"""
        announce("大豆を床に置いてください")
        t_end, last, depth_last, stable, shown = time.time() + timeout_s, None, None, 0, 0.0
        self.wait_llm = None
        while time.time() < t_end:
            self.check_stop()
            time.sleep(POLL_S)
            depth = depth_now()
            ratio = 1.0 if depth_last is None else moving_ratio(depth_last, depth)
            depth_last = depth
            spot = self.reachable_spot("poll" if ratio <= MOVING_RATIO else "off", depth)   # 動いている間は Claude に聞かない
            if spot is not None and any(np.linalg.norm(np.subtract(spot[:2], g[:2])) < IGNORE_SPOT_M for g in ignored):
                spot, self.spot_note = None, "掴めなかった場所の近くです。位置を変えて置き直してください"
            still = ratio <= MOVING_RATIO
            same = spot is not None and last is not None and np.linalg.norm(np.subtract(spot, last)) < SAME_SPOT_M
            stable = stable + 1 if (still and same) else 0
            last = spot
            if time.time() - shown > 15:
                shown = time.time()
                note = f" ({self.spot_note[:150]})" if spot is None and self.spot_note else ""
                print(f"  待機中: 対象={'あり' if spot else 'なし'}  動き={ratio:.1%}{note}")
            if stable < 2:
                continue
            announce(f"{WARN_S:.0f}秒後に腕が動きます。離れてください")
            time.sleep(WARN_S)
            self.check_stop()
            depth = depth_now()
            again = self.reachable_spot("always", depth)
            if (again is not None and np.linalg.norm(np.subtract(again, spot)) < SAME_SPOT_M
                    and moving_ratio(depth_last, depth) <= MOVING_RATIO):
                return again
            print("  動きがあったので、もう一度待ちます")
            depth_last, last, stable = depth, None, 0
        return None

    def pick_one(self) -> str:
        self.new_item()
        result = "retry"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            print(f"\n=== 挑戦 {attempt}/{MAX_ATTEMPTS} ===")
            result = self.attempt()
            if result != "retry":
                break
        return result

    def watch(self, count: int) -> int:
        """置かれる → 掴む を繰り返す。--auto 専用。"""
        done, failures, ignored = 0, 0, []
        while done < count:
            if not self.arm._folded(self.arm._vec(self.arm.measured())):
                self.arm.go_rest()
            spot = self.wait_for_placement(ignored)
            if spot is None:
                print("待ち時間が過ぎたので終了します")
                break
            result = self.pick_one()
            if result == "success":
                done, failures, ignored = done + 1, 0, []
                announce(f"{done}個を箱に入れました")
                continue
            failures += 1
            ignored.append(spot)
            if failures >= MAX_CONSECUTIVE_FAILURES:
                print(f"{failures} 回続けてうまくいかないので終了します")
                break
            announce("うまくいきませんでした。大豆を置き直してください")
        return done

    def teach(self, count: int) -> int:
        """置かれる → 画像を見て合わせて掴む → 掴めた位置を記録、を count か所ぶん繰り返す。--auto の動作。"""
        self.learn, self.fast, self.max_adjust = True, False, LEARN_ADJUST_M
        done, failures, ignored = 0, 0, []
        while done < count:
            if not self.arm._folded(self.arm._vec(self.arm.measured())):
                self.arm.go_rest()
            announce(f"覚える場所 {done + 1}/{count}。覚えた場所から{LEARN_MIN_GAP_M * 100:.0f}センチ以上離して置いてください")
            spot = self.wait_for_placement(ignored)
            if spot is None:
                print("待ち時間が過ぎたので終了します")
                break
            result = self.pick_one()
            if self.recorded:
                done, failures, ignored = done + 1, 0, []
                continue
            ignored.append(spot)
            if result == "success":   # 掴み直して成功した場合は、物が動いたかもしれないので記録しない
                failures = 0
                announce("箱に入れましたが、位置は記録できませんでした。別の場所に置いてください")
                continue
            failures += 1
            if failures >= LEARN_MAX_FAILURES:
                print(f"{failures} 回続けてうまくいかないので終了します (scripts/manual.py の pick で手動でも覚えさせられます)")
                break
            announce("うまくいきませんでした。別の場所に置いてください")
        if done:
            errors = correction.fit_errors(correction.load())
            if errors:
                print(f"当てはめの残り誤差 {errors['residual_rms_m'] * 1000:.0f}mm"
                      + (f" / 予測誤差の目安 {errors['predict_rms_m'] * 1000:.0f}mm" if "predict_rms_m" in errors else ""))
        return done

    def run(self, count: int) -> int:
        done = 0
        for n in range(count):
            if n and not self.confirm(f"\n次の大豆を掴みます ({n + 1}/{count})。続けますか?"):
                break
            self.new_item()
            for attempt in range(1, MAX_ATTEMPTS + 1):
                print(f"\n=== {n + 1} 個目 / 挑戦 {attempt}/{MAX_ATTEMPTS} ===")
                result = self.attempt()
                if result != "retry":
                    break
            if result != "success":
                print("掴める対象がないか、規定の回数で成功しませんでした。終了します")
                break
            done += 1
            print(f"✅ {done} 個を箱に入れました")
        return done


def preflight(cfg: arm_control.ArmConfig) -> list[str]:
    """腕を動かす前に、初期設定で作るファイルがそろっているかを調べる。足りないものの説明を返す。"""
    missing = []
    if not handeye.RESULT_PATH.exists():
        missing.append("カメラと腕の位置合わせがありません → python scripts/calibrate.py (README の手順 7)")
    if not Path(cfg.motion_path).exists():
        missing.append("箱へ落とす動作の録画がありません → python scripts/record_drop.py (README の手順 6)")
    return missing


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM に確認させながら大豆を掴んで箱に入れる")
    ap.add_argument("--remote-ip", help="Pi の IP アドレス (省略時は config.json)")
    ap.add_argument("--allow-motion", action="store_true", help="腕を動かす (必須)")
    ap.add_argument("--count", type=int, default=1, help="掴む個数")
    ap.add_argument("--instruction", default="", help="LLM への指示")
    ap.add_argument("--auto", action="store_true", help="確認は開始時の 1 回だけ")
    ap.add_argument("--watch", action="store_true", help="置かれるのを待って繰り返し掴む (--auto と併用)")
    ap.add_argument("--learn", type=int, default=0, metavar="N",
                    help="掴み位置を N か所覚える (Claude が画像を見て位置を合わせる。--auto --watch の動作になる)")
    ap.add_argument("--fast", action="store_true", help="最初の挑戦は下ろす前の確認を 1 回にする (失敗後は通常の位置合わせ)")
    ap.add_argument("--speed", type=float, default=1.0, help=f"腕の動きの倍率 (1.0〜{MAX_SPEED})")
    ap.add_argument("--model", default="", help="claude のモデル (省略時は config.json の model)")
    ap.add_argument("--no-lidar", action="store_true", help="LiDAR の侵入監視を使わない (config.json の lidar.enabled でも切れる)")
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    if not 1.0 <= args.speed <= MAX_SPEED:
        ap.error(f"--speed は 1.0〜{MAX_SPEED} です")
    if args.learn < 0:
        ap.error("--learn は 1 以上です")
    if args.learn:
        args.auto = args.watch = True
    if args.watch and not args.auto:
        ap.error("--watch は --auto と一緒に使います")
    remote_ip = config.remote_ip(args.remote_ip)
    missing = preflight(arm_control.ArmConfig.load())
    if missing:
        raise SystemExit("❌ 初期設定が足りません:\n  " + "\n  ".join(missing))
    connection.quiet_client_log()
    camera.fetch_frame()    # 動かす前にカメラを確認
    guard = None
    if not args.no_lidar:
        guard = safety.LidarGuard()
        try:
            guard.start()   # LiDAR に届かなければここで終了 (安全を確認できないので動かさない)
        except sensors.SensorError as e:
            raise SystemExit(f"❌ LiDAR を確認できません: {e}\n   使わないなら --no-lidar") from None
    arm = arm_control.Arm(connection.connect(remote_ip))
    apply_speed(arm, args.speed)
    runner = Runner(arm, args.model, args.instruction, auto=args.auto)
    runner.fast, runner.settle_waypoints = args.fast, args.speed <= 1.0
    try:
        if args.auto:
            runner.check_stop()
            print("自動実行: 以後は確認なしで腕が動き、背面の箱へ落とします。\n"
                  "周囲と背面を空け、別のターミナルで scripts/estop.py を開いて、見守れる状態にしてください。")
            if input("開始しますか? [y/N]: ").strip().lower() != "y":
                return
        if args.learn:
            done = runner.teach(args.learn)
        else:
            done = runner.watch(args.count) if args.watch else runner.run(args.count)
        if arm._folded(arm._vec(arm.measured())) is False and runner.confirm("腕を静止姿勢に畳みますか?"):
            arm.go_rest()
        print(f"終了: {done} か所を覚えました (記録は計 {len(correction.load())} 点)" if args.learn else f"終了: {done} 個")
    except KeyboardInterrupt:
        print("\n⏹ 停止します")
        arm.stop()
    except (Stop, arm_control.ArmError, kin.IKError, camera.LocalizeError, handeye.CalibrationError,
            correction.CorrectionError) as e:
        print(f"■ {e}\n腕は現在の姿勢です (scripts/manual.py の rest で畳めます)")
    finally:
        if guard is not None:
            guard.stop()
