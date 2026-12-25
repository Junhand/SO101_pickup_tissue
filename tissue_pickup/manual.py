"""
manual.py — LLM を使わず、ターミナルから腕を直接操作する (起動は scripts/manual.py)。初期設定と確認に使う。

動作中の Ctrl+C は「その場で停止」(腕の力は抜けない)。scripts/pick.py と同時に使わないこと。
"""

from __future__ import annotations

import argparse
import shlex
import time

import numpy as np

from tissue_pickup import config
from tissue_pickup.picking import correction
from tissue_pickup.picking.runner import GRASP_Z, HOVER_Z, MID_Z
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import detect, handeye

try:
    import readline  # noqa: F401 - 矢印キーで履歴を使えるようにする
except ImportError:
    pass

HELP = """観測 (動かない)
  state                        関節角と手先の位置
  look                         手首 (Gemini) と前面 (D435) の画像を output/ に保存
  check X Y Z [PITCH] [ROLL]   到達できるか確認
  find                         D435 で床のティッシュを測り、土台座標と掴む位置の候補を表示
  teach                        直前の find の位置と、今の手先の位置を「掴める組」として記録
  points | unteach             記録の一覧 / 最後の記録を消す
動作 (--allow-motion が必要)
  ready                        作業開始の姿勢へ (中間姿勢を通る)
  move X Y Z [PITCH] [ROLL]    手先を指定位置へ  [m, 度]  x 前, y 左, z 上, pitch 90=真下
  rel DX DY DZ [DPITCH] [DROLL]  相対移動 (各軸 0.05 m, 15 度まで)
  open | close | grip VALUE    グリッパー
  verify                       持ち上げた後の把持確認
  drop                         背面の箱へ落とす (確認あり)
  pick                         測る → 真上で確認・調整 → 掴む → 掴めたら記録 → 箱へ
  rest                         静止姿勢へ畳む
  stop                         その場で停止
その他
  help | quit
例: move 0.25 0 0 83    rel 0 0 -0.02"""

MOTION = {"ready", "move", "rel", "open", "close", "grip", "drop", "rest", "stop", "pick"}
DEFAULT_PITCH, DEFAULT_ROLL = 83.0, 0.0
PICK_PITCH = 85.0              # 掴むときの爪の下向き角度 [度]
NUDGE_M = 0.01
FIND_VALID_S = 600.0
_last_find: dict | None = None   # teach で使う直前の測定


def numbers(args: list[str], minimum: int, maximum: int) -> list[float]:
    if not minimum <= len(args) <= maximum:
        raise ValueError(f"数値を {minimum}〜{maximum} 個指定してください")
    return [float(a) for a in args]


def fmt_state(s: dict) -> str:
    t = s["tip"]
    joints = "  ".join(f"{k.replace('shoulder_', '').replace('_flex', '').replace('_roll', 'R')}={v}"
                       for k, v in s["joints"].items())
    return (f"手先 x={t['x']:.3f} y={t['y']:.3f} z={t['z']:.3f} pitch={t['pitch']:.0f} roll={t['roll']:.0f}"
            f"  (下限 z={s['z_min']})\n関節 {joints}\n"
            f"バッテリー {'%.1fV' % s['battery_v'] if s.get('battery_v') else '不明 (Pi の mise run pi:host を更新)'}")


def show(result: dict) -> None:
    if "tip_error_m" in result:
        print(f"目標との差 {result['tip_error_m'] * 1000:.1f} mm")
    if result.get("contact_suspected"):
        print(f"⚠️ 接触の疑い: {result['contact_suspected']}")
    if "tip" in result:
        print(fmt_state(result))
    rest = {k: v for k, v in result.items()
            if k not in ("tip", "joints", "z_min", "gripper", "target", "tip_error_m", "contact_suspected",
                         "joint_error_deg")}
    if rest:
        print("  " + "  ".join(f"{k}={v}" for k, v in rest.items()))


def look(robot) -> dict:
    """手首 (Gemini 305) と前面 (D435) のカラー画像を output/ に保存する。Pi の pi/sensor_server.py から取る。
    lekiwi_host にカメラがあれば、その画像も保存する。"""
    import cv2

    from tissue_pickup.vision import camera, wrist

    saved = {}

    def save(name: str, image) -> None:
        path = config.output_dir() / f"{name}.png"
        cv2.imwrite(str(path), image)
        saved[name] = str(path)

    w = wrist.image(robot)
    if w is not None:
        save("wrist", w)
    try:
        f = camera.fetch_frame()
        save("front", f["color"] if "color" in f else f["ir"])
    except camera.LocalizeError as e:
        saved["front"] = f"取得できません: {str(e)[:80]}"
    for name, image in robot.get_observation().items():
        if isinstance(image, np.ndarray) and image.ndim == 3 and name not in saved:
            save(name, image)
    return saved or {"images": "カメラ画像がありません"}


def find() -> dict | None:
    """床のティッシュを測って表示する。土台座標が出なければ None。"""
    global _last_find
    found, _ = detect.localize_tissue()
    if not found["detected"]:
        print(f"❌ {found['error']}")
        return None
    if found["base_xyz"] is None:
        print(f"カメラ座標 {found['xyz']}  土台座標は出せません: {found['base_error']}")
        return None
    x, y, z = found["base_xyz"]
    print(f"土台座標 x={x:.3f} y={y:.3f} z={z:.3f} (床は z={handeye.FLOOR_Z:.2f})  score={found['score']}")
    _last_find = {"xy": [x, y], "time": time.time()}
    return _last_find


def suggest(xy) -> dict:
    p = correction.predict(xy)
    print(f"掴む位置の候補 x={p['x']:.3f} y={p['y']:.3f}  [{p['method']}]")
    for w in p["warnings"]:
        print(f"  ⚠️ {w}")
    return p


def teach(arm: arm_control.Arm) -> None:
    global _last_find
    if _last_find is None or time.time() - _last_find["time"] > FIND_VALID_S:
        raise ValueError("先に find を実行してください (10 分以内。1 回の find につき記録は 1 回)")
    tip = kin.pose_of(arm.measured())
    n = correction.add(_last_find["xy"], [tip["x"], tip["y"]])
    print(f"記録しました: find {np.round(_last_find['xy'], 3).tolist()} → 手先 [{tip['x']:.3f}, {tip['y']:.3f}]  (計 {n} 点)")
    _last_find = None
    show_errors()


def show_errors() -> None:
    e = correction.fit_errors(correction.load())
    if e:
        text = f"当てはめの残り誤差 {e['residual_rms_m'] * 1000:.0f}mm"
        if "predict_rms_m" in e:
            text += f" / 記録していない場所の予測誤差の目安 {e['predict_rms_m'] * 1000:.0f}mm"
        print(text)


def list_points() -> None:
    points = correction.load()
    if not points:
        print("記録はありません")
        return
    for i, p in enumerate(points, 1):
        d = np.subtract(p["grasp"], p["find"]) * 100
        print(f"{i:2} find {p['find']} → 掴む {p['grasp']}  補正 前後{d[0]:+.1f} 左右{d[1]:+.1f}cm  {p['time']}")
    show_errors()


def pick(arm: arm_control.Arm, ask=input) -> None:
    """測る → 真上で確認 → 掴む → 確認して記録 → 箱へ。途中の Ctrl+C はその場で停止。"""
    if not arm._folded(arm._vec(arm.measured())):
        print("腕がカメラの視野を遮らないように、先に畳みます")
        arm.go_rest()
    found = find()
    if found is None:
        return
    p = suggest(found["xy"])
    x, y = p["x"], p["y"]
    arm.plan_tip(x, y, HOVER_Z, PICK_PITCH, 0.0)   # 届かなければここで断る (動かない)
    arm.plan_tip(x, y, GRASP_Z, PICK_PITCH, 0.0)
    if ask("真上へ移動します。よいですか? [y/N]: ").strip().lower() != "y":
        return
    arm.go_ready()
    arm.set_gripper(arm.cfg.gripper_open)
    show(arm.move_tip(x, y, HOVER_Z, PICK_PITCH, 0.0))
    steps = {"w": (NUDGE_M, 0.0), "s": (-NUDGE_M, 0.0), "a": (0.0, NUDGE_M), "d": (0.0, -NUDGE_M)}
    while True:
        key = ask("真上で確認 — Enter=下ろす / w 前 s 後 a 左 d 右 (1cm) / q 中止: ").strip().lower()
        if key == "":
            break
        if key == "q":
            arm.go_ready()
            return
        if key not in steps:
            continue
        dx, dy = steps[key]
        try:
            arm.move_tip(x + dx, y + dy, HOVER_Z, PICK_PITCH, 0.0)
            x, y = x + dx, y + dy
            print(f"  目標 x={x:.3f} y={y:.3f}")
        except (arm_control.ArmError, kin.IKError) as e:
            print(f"❌ {e}")
    arm.move_tip(x, y, MID_Z, PICK_PITCH, 0.0)
    report = arm.move_tip(x, y, GRASP_Z, PICK_PITCH, 0.0)
    if report.get("contact_suspected"):
        print(f"⚠️ 接触の疑い: {report['contact_suspected']}。上へ戻ります")
        arm.move_tip(x, y, HOVER_Z, PICK_PITCH, 0.0)
        return
    low = kin.pose_of(arm.measured())
    show(arm.set_gripper(arm.cfg.gripper_closed))
    arm.move_tip(x, y, HOVER_Z, PICK_PITCH, 0.0)
    if ask("掴めましたか? (爪の値では分からないので目で確認) [y/N]: ").strip().lower() != "y":
        arm.set_gripper(arm.cfg.gripper_open)
        arm.go_ready()
        print("記録しません。位置を直してやり直してください")
        return
    try:
        n = correction.add(found["xy"], [low["x"], low["y"]], note="pick")
        print(f"記録しました (計 {n} 点)")
        show_errors()
    except correction.CorrectionError as e:
        print(f"⚠️ {e}")
    global _last_find
    _last_find = None
    if ask("背面の箱へ落とします。背面と周囲は空いていますか? [y/N]: ").strip().lower() != "y":
        print("掴んだまま真上で停止しています (drop で落とせます)")
        return
    arm.drop_to_box()
    print("確認のため床を測ります")
    status, detail = detect.floor_status()
    print({"clear": "✅ ", "remains": "⚠️ ", "unknown": "❓ 目で確認してください。"}[status] + detail)


def run_command(arm: arm_control.Arm, name: str, args: list[str], allow_motion: bool, ask=input) -> None:
    if name in MOTION and not allow_motion:
        print("動作は無効です。--allow-motion を付けて起動してください")
        return
    if name == "help":
        print(HELP)
    elif name == "state":
        print(fmt_state(arm.state()), f"\n  gripper={arm.state()['gripper']}")
    elif name == "look":
        show(look(arm.robot))
    elif name == "find":
        found = find()
        if found:
            suggest(found["xy"])
    elif name == "teach":
        teach(arm)
    elif name == "points":
        list_points()
    elif name == "unteach":
        removed = correction.remove_last()
        print(f"消しました: {removed['find']} → {removed['grasp']}" if removed else "記録はありません")
    elif name == "pick":
        pick(arm, ask)
    elif name == "check":
        v = numbers(args, 3, 5)
        pitch = v[3] if len(v) > 3 else DEFAULT_PITCH
        roll = v[4] if len(v) > 4 else DEFAULT_ROLL
        path, duration = arm.plan_tip(*v[:3], pitch, roll)
        goal = {j: round(float(q), 1) for j, q in zip(kin.ARM_JOINTS, path[-1])}
        print(f"到達できます (約 {duration:.1f} 秒)。目標の関節角 {goal}")
    elif name == "ready":
        show(arm.go_ready())
    elif name == "rest":
        show(arm.go_rest())
    elif name == "move":
        v = numbers(args, 3, 5)
        show(arm.move_tip(*v[:3], v[3] if len(v) > 3 else DEFAULT_PITCH, v[4] if len(v) > 4 else DEFAULT_ROLL))
    elif name == "rel":
        v = numbers(args, 3, 5) + [0.0, 0.0]
        dx, dy, dz, dpitch, droll = v[:5]
        if max(abs(dx), abs(dy), abs(dz)) > 0.05 or max(abs(dpitch), abs(droll)) > 15:
            raise ValueError("相対移動が大きすぎます (各軸 0.05 m, 15 度まで)")
        base = kin.pose_of(dict(zip(kin.ARM_JOINTS, arm._start())))  # 指令基準なので、ずれが積み重ならない
        show(arm.move_tip(base["x"] + dx, base["y"] + dy, base["z"] + dz, base["pitch"] + dpitch, base["roll"] + droll))
    elif name == "open":
        show(arm.set_gripper(arm.cfg.gripper_open))
    elif name == "close":
        show(arm.set_gripper(arm.cfg.gripper_closed))
    elif name == "grip":
        show(arm.set_gripper(numbers(args, 1, 1)[0]))
    elif name == "verify":
        show(arm.verify_grasp())
    elif name == "drop":
        if ask("背面と周囲は空いていますか? 途中で指示できません [y/N]: ").strip().lower() == "y":
            show(arm.drop_to_box())
    elif name == "stop":
        show(arm.stop())
    else:
        print(f"不明なコマンドです: {name} (help で一覧)")


def repl(arm: arm_control.Arm, allow_motion: bool, ask=input) -> None:
    print(HELP)
    print(f"\n動作: {'有効' if allow_motion else '無効 (観測のみ)'}。動作中の Ctrl+C はその場で停止します。")
    while True:
        try:
            parts = shlex.split(ask("arm> "))
        except (EOFError, KeyboardInterrupt):
            parts = ["quit"]
            print()
        except ValueError as e:
            print(e)
            continue
        if not parts:
            continue
        name, args = parts[0].lower(), parts[1:]
        if name in ("quit", "exit", "q"):
            at_rest = max(abs(arm.measured()[j] - arm.cfg.rest[j]) for j in ("shoulder_lift", "elbow_flex")) < 15
            if at_rest or not allow_motion:
                return
            try:
                if ask("腕が静止姿勢ではありません。このまま終了しますか? (y=終了 / Enter=戻る。畳むには rest): "
                       ).strip().lower() == "y":
                    return
            except (EOFError, KeyboardInterrupt):
                return
            continue
        try:
            run_command(arm, name, args, allow_motion, ask)
        except KeyboardInterrupt:
            print("\n⏹ 停止します")
            if allow_motion:
                show(arm.stop())
        except (arm_control.ArmError, kin.IKError, ValueError, correction.CorrectionError,
                handeye.CalibrationError) as e:
            print(f"❌ {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="LeKiwi の腕をターミナルから操作する")
    ap.add_argument("--remote-ip", help="Pi の IP アドレス (省略時は config.json)")
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="通信の細かいログ (No new data ...) も表示する")
    args = ap.parse_args()
    np.set_printoptions(precision=3, suppress=True)
    if not args.verbose:
        connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip(args.remote_ip)))
    print(fmt_state(arm.state()))
    repl(arm, args.allow_motion)

