"""
calibration.py — D435 と腕の位置合わせ (起動は scripts/calibrate.py)。マーカー不要: 爪にティッシュを挟み、腕を多くの姿勢に動かす。

前提: scripts/camera_server.py と Pi の lekiwi_host が起動中。三脚と台車は固定。腕は静止姿勢。

--auto: 位置合わせを Claude が行う。床と周囲の安全の確認、挟めたかの確認、各姿勢でのティッシュの検出と確認を
Claude がカメラ画像で行う (Claude が見えないと答えた姿勢だけ SAM3.1 で検出し直し、Claude が確認する)。人の操作は「ティッシュを爪に差し入れて Enter」の 1 回だけ。
座標の計算と合否は深度・関節角・コードが行う。--detector sam で、検出だけ SAM3.1 にできる。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.llm import client as llm_client
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import camera
from tissue_pickup.vision import detect, handeye, pointing
from tissue_pickup.vision import wrist as wrist_camera

SAMPLES_PATH = config.DATA / "handeye_samples.json"
# (x, y, z, pitch, roll): 位置と手先の向きをばらけさせる。z は挟んだ物が床に当たらない高さ
POSES = [
    (0.22, 0.00, 0.08, 80, 0), (0.27, 0.00, 0.08, 75, 40), (0.30, 0.06, 0.02, 80, -30), (0.24, 0.08, -0.03, 85, 30),
    (0.20, 0.06, 0.04, 70, -50), (0.23, -0.06, 0.10, 60, 20), (0.29, -0.07, 0.05, 70, -40), (0.26, -0.09, -0.03, 85, 50),
    (0.20, -0.05, -0.02, 90, -20), (0.30, 0.00, -0.03, 80, 0), (0.25, 0.03, 0.12, 50, -30), (0.31, -0.03, 0.10, 55, 45),
    (0.22, 0.10, 0.07, 65, 0), (0.27, 0.10, 0.00, 75, -60), (0.21, -0.10, 0.06, 75, 60), (0.28, 0.04, -0.01, 65, 25),
    (0.24, -0.02, 0.03, 90, 55), (0.29, 0.09, 0.08, 60, 35),
]


SYSTEM = """You supervise the hand-eye calibration of a real SO-101 robot arm by looking at camera images.
A person puts a small crumpled white tissue between the gripper jaws; the arm then moves it to many poses while a fixed
grayscale depth/IR camera detects it. You may get FIXED (that camera), WRIST (camera on the arm) and OVERLAY images
(FIXED with the detection: green box and red dot = chosen target, orange = pixels that appeared since the start).
Judge only what is visible. When unsure answer with the cautious value. Reply with one JSON object only."""
HAND_WAIT_S = 5
HAND_TRIES = 3


def say(message: str) -> None:
    print(f"🔊 {message}")
    if shutil.which("say"):
        subprocess.run(["say", message], check=False)


class Judge:
    """画像を LLM に見せて判断を受け取る。呼べなければ中止する (人がいない前提)。"""

    def __init__(self, robot, model: str = "", notify=say, sleep=time.sleep):
        self.robot, self.model, self.notify, self.sleep = robot, model, notify, sleep

    def ask(self, question: str, images: list) -> dict:
        print("  LLM が画像を確認中...")
        try:
            answer = llm_client.ask_json(SYSTEM, question, images, self.model)
        except llm_client.LLMError as e:
            raise handeye.CalibrationError(f"LLM を呼び出せないので中止します: {e}") from None
        print(f"  LLM: {json.dumps(answer, ensure_ascii=False)}")
        return answer

    def cameras(self, ir: np.ndarray | None = None) -> list:
        wrist = wrist_camera.image(self.robot)
        images = [("WRIST", wrist)] if wrist is not None else []
        ir = camera.fetch_frame()["ir"] if ir is None else ir
        return images + [("FIXED", cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR))]

    def clear_to_start(self, ir: np.ndarray) -> None:
        a = self.ask("The arm is folded and about to move to the front. It reaches about 40 cm from its base. Is that "
                     "space free of hands, body parts and objects the arm could hit? The jaws are still EMPTY at this step "
                     "(the person inserts the tissue later), and a tissue lying on the floor is not an obstacle. People and "
                     "furniture clearly beyond that reach are NOT a danger, even if they look large in the WRIST image "
                     "(judge distance mainly from FIXED). If an object may be within reach, answer false and name it. "
                     'JSON: {"ok": true|false, "reason": str (short, in Japanese)}', self.cameras(ir))
        if a.get("ok") is not True:
            raise handeye.CalibrationError("周囲が安全と LLM が確認できないので、腕を動かしません")

    def ready_to_move(self) -> None:
        """挟めていて、手が離れたことを確認できるまで待つ。"""
        for _ in range(HAND_TRIES):
            self.notify(f"{HAND_WAIT_S}秒後に確認して腕を動かします。手を離して離れてください")
            self.sleep(HAND_WAIT_S)
            a = self.ask("Before the arm moves: is the tissue held between the jaws, and are all hands and people away from "
                         'the arm? People clearly beyond its reach (about 40 cm) are fine. JSON: {"held": true|false, "hands_clear": true|false, "reason": str}', self.cameras())
            if a.get("held") is True and a.get("hands_clear") is True:
                return
        raise handeye.CalibrationError("挟めていること・手が離れたことを確認できないので中止します")

    def check_sample(self, overlay: np.ndarray) -> bool:
        """この測定点を使ってよいか。落とした・人が近い場合は中止。"""
        images = [("OVERLAY", overlay)] + [i for i in self.cameras() if i[0] == "WRIST"]
        a = self.ask("Check this calibration sample. on_tissue: the green box and red dot are on the tissue held in the "
                     "gripper (not on the arm, a cable, the floor or background). dropped: the tissue is clearly no longer "
                     "in the jaws. person_near: a hand or body part is within the arm's reach (about 40 cm); people farther away do not count. "
                     'JSON: {"on_tissue": true|false, "dropped": true|false, "person_near": true|false, "reason": str}',
                     images)
        if a.get("person_near") is not False:
            raise handeye.CalibrationError("人や手が近い可能性があるので中止します")
        if a.get("dropped") is not False:
            raise handeye.CalibrationError("ティッシュを落とした可能性があるので中止します")
        return a.get("on_tissue") is True


def report(result: dict) -> bool:
    r = result
    x, y, z = (v * 1000 for v in r["holdout_rms_xyz_m"])
    print(f"\n使った点 {r['used']}/{r['n']} (外れ値 {len(r['outliers'])})")
    print(f"当てはめの誤差 (rms)          : {r['fit_rms_m'] * 1000:.1f} mm")
    print(f"計算に使わない点の誤差 (rms)  : {r['holdout_rms_m'] * 1000:.1f} mm  (最大 {r['holdout_max_m'] * 1000:.1f} mm)")
    print(f"  方向ごと: 前後 {x:.1f} / 左右 {y:.1f} / 高さ {z:.1f} mm")
    print(f"手先から見たティッシュの位置  : {np.round(np.array(r['offset']) * 100, 1).tolist()} cm")
    ok = r["holdout_rms_m"] <= handeye.PASS_RMS_M
    print("✅ 合格" if ok else f"❌ 不合格 (目安 {handeye.PASS_RMS_M * 1000:.0f} mm 以下)")
    return ok


def finish(samples: dict, force: bool) -> None:
    result = handeye.solve([s["camera_xyz"] for s in samples["points"]],
                           [kin.fk(s["joints"]) for s in samples["points"]])
    ok = report(result)
    ref = cv2.imread(str(config.DATA / samples["reference_ir"]), cv2.IMREAD_GRAYSCALE)
    if ok or force:
        if handeye.RESULT_PATH.exists():  # 前の結果を残す
            shutil.copy(handeye.RESULT_PATH, handeye.RESULT_PATH.with_suffix(".prev.json"))
            if handeye.REFERENCE_IR_PATH.exists():
                shutil.copy(handeye.REFERENCE_IR_PATH, handeye.REFERENCE_IR_PATH.with_suffix(".prev.png"))
        handeye.save(result, samples["serial"], ref)
        print(f"保存しました: {handeye.RESULT_PATH.name} (前の結果は handeye.prev.json)")
        print("以前の「掴めた位置の記録」は使われなくなります。python scripts/pick.py --allow-motion --learn 3 で取り直してください")
    else:
        print("保存していません。overlay 画像 (output/handeye_*.png) で誤検出を確認してください (--force で保存)")


def sam_detector(predictor):
    return lambda frames, baseline, roi: handeye.detect_held(predictor, frames, baseline, roi=roi)


def claude_detector(model: str = "", predictor=None):
    """Claude で検出する。predictor があれば、Claude が見えないと答えた姿勢だけ SAM3.1 で検出し直す。"""
    def find(frames, baseline, roi):
        try:
            try:
                return pointing.detect_held(frames, baseline, roi=roi, model=model)
            except pointing.NotVisible as e:
                if predictor is None:
                    raise
                print(f"  {e}。SAM3.1 で検出し直します")
                return handeye.detect_held(predictor, frames, baseline, roi=roi)
        except llm_client.LLMError as e:
            raise handeye.CalibrationError(f"LLM を呼び出せないので中止します: {e}") from None
    return find


def measure(find, baseline, index: int, joints: dict | None = None, roi: tuple = handeye.HELD_ROI):
    time.sleep(0.8)  # 揺れが収まるのを待つ
    frames = camera.fetch_frames(8)
    out = config.output_dir()
    try:
        result, vis = find(frames, baseline, roi)
    except camera.LocalizeError as e:
        # 失敗の原因調べ用に、重ね合わせ画像・生画像・深度を残す
        vis = getattr(e, "vis", None)
        cv2.imwrite(str(out / f"handeye_{index:02d}_fail.png"),
                    vis if vis is not None else cv2.cvtColor(frames[-1]["ir"], cv2.COLOR_GRAY2BGR))
        np.savez_compressed(out / f"handeye_{index:02d}_fail.npz", ir=frames[-1]["ir"],
                            depth=handeye.median_depth(frames), baseline=baseline,
                            intr=np.array([frames[-1][k] for k in ("fx", "fy", "ppx", "ppy")]),
                            joints=json.dumps(joints))
        raise
    cv2.imwrite(str(out / f"handeye_{index:02d}.png"), vis)
    return result


def collect(arm: arm_control.Arm, find, ask=input, roi: tuple = handeye.HELD_ROI,
            judge: Judge | None = None) -> dict:
    cap_rest = max(abs(arm.measured()[j] - arm.cfg.rest[j]) for j in ("shoulder_lift", "elbow_flex"))
    if cap_rest > 15:
        raise handeye.CalibrationError("腕を静止姿勢にしてから始めてください (scripts/manual.py の rest)")
    if judge is None:
        ask("床の前方を片付け、腕の周りから離れて Enter (静止時の画像を撮ります): ")
    still = camera.fetch_frames(10)
    baseline, serial = handeye.median_depth(still), still[-1]["serial"]
    config.DATA.mkdir(exist_ok=True)
    cv2.imwrite(str(config.DATA / "handeye_samples_reference.png"), still[-1]["ir"])
    if judge is not None:
        judge.clear_to_start(still[-1]["ir"])
    elif ask("腕を前に出して爪を開きます。周囲は安全ですか? [y/N]: ").strip().lower() != "y":
        raise handeye.CalibrationError("中止しました")
    arm.go_ready()
    arm.set_gripper(arm.cfg.gripper_open)
    ask("小さく丸めたティッシュを爪の間に差し入れ、端を持ったまま Enter (爪が閉じます。指を挟まないように): ")
    arm.set_gripper(arm.cfg.gripper_closed)
    if judge is None:
        ask("手を離し、腕の周りから離れて Enter (自動で動きます。Ctrl+C で停止): ")
    else:
        judge.ready_to_move()

    samples = {"serial": serial, "reference_ir": "handeye_samples_reference.png", "points": []}
    for i, (x, y, z, pitch, roll) in enumerate(POSES):
        try:
            arm.move_tip(x, y, z, pitch, roll)
        except (arm_control.ArmError, kin.IKError) as e:
            if "中止" in str(e) or "下回った" in str(e):
                raise
            print(f"[{i + 1}/{len(POSES)}] 移動できないので飛ばします: {e}")
            continue
        try:
            found = measure(find, baseline, i, arm.measured(), roi)
        except camera.LocalizeError as e:
            print(f"[{i + 1}/{len(POSES)}] 測定できません: {e}\n    画像: output/handeye_{i:02d}_fail.png")
            continue
        if judge is not None and not judge.check_sample(
                cv2.imread(str(config.output_dir() / f"handeye_{i:02d}.png"))):
            print(f"[{i + 1}/{len(POSES)}] LLM が検出を正しいと確認できないので使いません")
            continue
        joints = arm.measured()
        samples["points"].append({"camera_xyz": found["xyz"], "joints": joints, "score": found["score"], "pose": i})
        SAMPLES_PATH.write_text(json.dumps(samples, indent=1))
        print(f"[{i + 1}/{len(POSES)}] OK score={found['score']} camera={found['xyz']}  (計 {len(samples['points'])} 点)")
        if judge is None and len(samples["points"]) == 1:
            if ask("output/ の画像で、緑の枠がティッシュに合っていますか? [y/N]: ").strip().lower() != "y":
                raise handeye.CalibrationError("検出がティッシュに合っていないので中止しました")
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote-ip", help="Pi の IP アドレス (省略時は config.json)")
    ap.add_argument("--from", dest="source", help="保存した測定値から計算し直す")
    ap.add_argument("--force", action="store_true", help="不合格でも保存する")
    ap.add_argument("--roi", type=int, nargs=4, default=list(handeye.HELD_ROI), metavar=("X1", "Y1", "X2", "Y2"),
                    help="腕が動く画像上の範囲 (三脚の向きに合わせる)")
    ap.add_argument("--auto", action="store_true", help="検出と確認を Claude が行う (Enter はティッシュを差し入れる 1 回)")
    ap.add_argument("--detector", choices=["claude", "sam"], help="ティッシュの検出方法 (省略時: --auto は claude、他は sam)")
    ap.add_argument("--allow-motion", action="store_true", help="--auto で腕を動かすことを許可する")
    ap.add_argument("--model", default="", help="--auto で使う claude のモデル (省略時は config.json の model)")
    args = ap.parse_args()
    if args.auto and args.force:
        ap.error("--auto と --force は同時に使えません")
    if args.auto and not args.source and not args.allow_motion:
        ap.error("--auto には --allow-motion が必要です")
    if args.source:
        finish(json.loads(Path(args.source).read_text()), args.force)
        return
    remote_ip = config.remote_ip(args.remote_ip)
    connection.quiet_client_log()
    camera.fetch_frame()  # 腕を動かす前にカメラを確認
    detector = args.detector or ("claude" if args.auto else "sam")
    predictor = detect.predictor()  # 腕を動かす前に読み込む
    find = claude_detector(args.model, predictor) if detector == "claude" else sam_detector(predictor)
    print(f"ティッシュの検出: {'Claude (見えない場合は SAM3.1)' if detector == 'claude' else 'SAM3.1'}")
    arm = arm_control.Arm(connection.connect(remote_ip))
    try:
        judge = Judge(arm.robot, args.model) if args.auto else None
        samples = collect(arm, find, roi=tuple(args.roi), judge=judge)
        print("\n測定が終わりました。腕を戻します。")
        arm.go_ready()
        if judge is None:
            input("ティッシュを手で受ける準備をして Enter (爪が開きます): ")
        arm.set_gripper(arm.cfg.gripper_open)   # --auto ではティッシュは床に落ちる
        if judge is None:
            input("手を離して Enter (腕を畳みます): ")
        arm.go_rest()
        finish(samples, args.force)
    except KeyboardInterrupt:
        print("\n停止します。腕は現在の姿勢のままです (scripts/manual.py の rest で畳めます)。")
        arm.stop()
    except (arm_control.ArmError, kin.IKError, handeye.CalibrationError, camera.LocalizeError) as e:
        print(f"❌ {e}\n腕は現在の姿勢のままです (scripts/manual.py の rest で畳めます)。")

