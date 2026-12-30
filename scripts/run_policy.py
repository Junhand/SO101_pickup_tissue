#!/usr/bin/env python
"""
run_policy.py — 学習した ACT のモデルで、実機の腕を動かす (Mac で推論し、指令を Pi へ送る)。

    # まず、腕を動かさずに、予測だけを確認 (安全)
    mise run run-policy -- --model models/act/checkpoints/030000/pretrained_model --dry-run
    # 実機で動かす (腕を畳んだ姿勢 = 学習のデモの開始姿勢から始める。estop を開き、周りを空ける)
    mise run run-policy -- --model models/act/checkpoints/030000/pretrained_model --allow-motion --record

--model は、手元のフォルダ (config.json と model.safetensors のあるフォルダ)、または Hugging Face のリポジトリ名
(学習が終わった完成版は、リポジトリの直下にある)。
操作 (ターミナルでキー + Enter): s=開始 / e=成功で終了 / f=失敗で終了 / q=止めて終了。実行中の Ctrl+C は、腕をその場で止める。
安全: 手先が床の下限を割る指令、1 コマの急な動き、実測との大きなずれは、止める。緊急停止は scripts/estop.py。
Pi のセンサー配信は、学習のデータと同じ条件 (30fps、カラーのみ、露出固定) で起動しておく。
"""

import argparse
import select
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from tissue_pickup import config, recording, sensors
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.picking import place
from tissue_pickup.picking.grasp_detect import GraspDetector

JOINTS = [*kin.ARM_JOINTS, "gripper"]
HZ = 30.0
# 人のデモ 40 件の、開始姿勢の中央値 (関節の度)。手先は、左の皿の上 x=0.214 y=0.039 z=0.022。
# 畳んだ姿勢 (rest) は、デモにほとんど出てこない (0 / 40 件) ので、モデルは、そこから、正しく動けない
START = {"shoulder_pan": -13.2, "shoulder_lift": 9.8, "elbow_flex": 11.0, "wrist_flex": 75.6, "wrist_roll": 19.3, "gripper": 12.3}


def pick_device(name: str | None) -> str:
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_policy(model: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(model)
    cfg.device = device                     # Colab (cuda) で学習したモデルを、Mac (mps / cpu) で動かす
    policy = ACTPolicy.from_pretrained(model, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=model,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post


def read_camera(name: str) -> torch.Tensor:
    bgr = sensors.fetch(name, jpeg=True, max_age_s=1.0)["color"]
    return torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1).float() / 255.0     # RGB, CHW, 0〜1


GOAL = {"xy": None, "needed": False}      # 目標の豆 (閉じる瞬間の手先の x, y [m])。入力に observation.environment_state があるモデルが使う
from tissue_pickup.vision.wrist_mark import DETECT_TO_BEAN as GOAL_OFFSET     # 検出した位置 → 豆の位置 (閉じた瞬間の手先)


MARK = {"on": False, "marker": None, "z": 0.0}      # 学習データが、印つき (to-lerobot --mark) のとき、推論でも、同じ印を描く


def observe(arm: arm_control.Arm, pool: ThreadPoolExecutor) -> dict:
    fw, ff = pool.submit(read_camera, "gemini"), pool.submit(read_camera, "d435")     # 2 台を並行して取る
    q = arm.measured()
    state = torch.tensor([q[j] for j in JOINTS], dtype=torch.float32)
    out = {"observation.state": state, "observation.images.wrist": fw.result(), "observation.images.front": ff.result()}
    if GOAL["needed"]:
        from tissue_pickup.robot import kinematics as kin
        t = kin.pose_of({j: q[j] for j in kin.ARM_JOINTS})
        gx, gy = GOAL["xy"]
        if MARK["on"]:
            from tissue_pickup.vision import wrist_mark
            img = (out["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)      # RGB
            img = wrist_mark.draw_mark(img, MARK["marker"], {j: q[j] for j in kin.ARM_JOINTS}, GOAL["xy"], MARK["z"])
            out["observation.images.wrist"] = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        out["observation.environment_state"] = torch.tensor([gx - t["x"], gy - t["y"]], dtype=torch.float32)     # 目標 − いまの手先
    return out


def read_key() -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower()[:1]
    return None


def clamp_step(cmd: np.ndarray, prev: np.ndarray, max_arm: float, max_grip: float) -> np.ndarray:
    lim = np.array([max_arm] * 5 + [max_grip])
    return prev + np.clip(cmd - prev, -lim, lim)


TRIED: list[tuple[float, float]] = []      # 試した豆の位置 (--grasp-only。掴めなかった豆を、続けて選ばない)


class NoBean(Exception):
    pass


def go_near_bean(arm, z: float = 0.028, free_min: float = 0.0, lat_min: float = 0.0) -> None:
    """手首カメラで、手先に一番近い豆 (孤立は問わない) を探し、その真上へ手先を動かす。"""
    import math
    import pick_beans
    from tissue_pickup.picking import wrist_grasp as wg
    from tissue_pickup.robot import kinematics as kin
    g = wg.WristGrasp(arm, log=lambda *a: None)
    arm.set_gripper(arm.cfg.gripper_open)
    with arm.travel():
        arm.move_tip(0.20, 0.06, 0.05, wg.PITCH, 0.0)
    q = arm.measured()
    cands = pick_beans.candidates(g, kin.pose_of(q), q["shoulder_pan"], free_min, lat_min)
    cands = [c for c in cands if all(math.hypot(c[2] - t[0], c[3] - t[1]) > 0.012 for t in TRIED)]
    lo, hi = arm.cfg.x_range
    cands = [c for c in cands if lo <= c[2] <= hi and -0.06 <= c[3] <= 0.12]      # 左の皿の外 (右のレースの皿など) と、奥すぎる (台座が傾く) 候補は、選ばない
    if not cands:
        raise NoBean("大豆が見つかりません")
    _, b, x, y = cands[0]
    print(f"▶ 豆の真上へ動かします: x={x:.3f} y={y:.3f} (画素 {b.x:.0f},{b.y:.0f})")
    x, y = x + GOAL_OFFSET[0], y + GOAL_OFFSET[1]        # 検出のずれを直して、豆の位置にする
    GOAL["xy"] = (x, y)
    TRIED.append((x, y))
    with arm.travel():
        arm.move_tip(x, y, 0.041, wg.PITCH, 0.0)      # まず、いつもの接近の高さ
        arm.move_tip(x, y, z, wg.PITCH, 0.0)
    arm.set_gripper(arm.cfg.gripper_open)           # 台本のデータ (学習) は、全開 (約 51) から掴む。人のデモの開き (12.3) にすると、モデルは「閉じかけ」と見て、すぐ閉じる


def go_to_start(arm: arm_control.Arm) -> None:
    """腕を、デモの開始姿勢へ動かす (畳んだ姿勢からは、中間姿勢を通る)。グリッパーは、デモと同じ開きにする。"""
    print("▶ デモの開始姿勢へ動かします (数秒)...", flush=True)
    arm.go_ready()
    arm.move_joints_to(arm._vec(START), "start")
    arm.set_gripper(START["gripper"])
    q = arm.measured()
    print("  到達: " + " ".join(f"{j} {q[j]:.0f}" for j in JOINTS), flush=True)


def rule_close(arm, args) -> tuple[bool, str]:
    """ルールで、閉じて、持ち上げる (台本と同じ閉じ方: 接触で止まる、閉じる速さも同じ)。挟めたかを、グリッパーの隙間で判定する。"""
    from tissue_pickup.picking import wrist_grasp as wg
    from tissue_pickup.picking.grasp_detect import is_hold
    if args.close_refine:
        g = wg.WristGrasp(arm, log=print)
        if not g.refine_at_level(wg.bean_center_z() + wg.CLOSE_ABOVE):
            return False, "refine_failed"
    p = kin.pose_of(arm.measured())
    grip = arm.set_gripper(arm.cfg.gripper_closed)
    print(f"  閉じました: 実測 {grip['measured']} (空 {arm.cfg.gripper_empty_closed}) 挟んでいる={grip['holding']}", flush=True)
    with arm.travel(settle_tol=2.5, settle_s=1.0):
        arm.move_tip(p["x"], p["y"], p["z"] + 0.02, wg.PITCH, p["roll"])
    gv = arm.measured()["gripper"]
    ok = is_hold(arm.cfg, gv)
    print(f"  持ち上げました: グリッパー {gv:.1f} 挟んでいる={ok}", flush=True)
    return (True, "grasp") if ok else (False, "empty_after_lift")


def run_episode(arm, policy, pre, post, pool, args, ep) -> tuple[bool | None, str]:
    """1 回の試行。戻り値 (成功か (None=記録しない)、理由)。"""
    exec_steps = args.exec_steps or policy.config.n_action_steps
    prev = np.array([arm.measured()[j] for j in JOINTS])
    t_start, step, stuck = time.perf_counter(), 0, 0
    detector = GraspDetector(arm.cfg) if args.grasp_only else None
    near_close = 0
    while True:
        if time.perf_counter() - t_start > args.duration:
            return False, "timeout"
        key = read_key()
        if key in ("e", "f", "q"):
            return {"e": True, "f": False, "q": None}[key], {"e": "", "f": "human_fail", "q": "quit"}[key]
        t0 = time.perf_counter()
        batch = observe(arm, pool)
        t1 = time.perf_counter()
        with torch.no_grad():
            chunk = policy.predict_action_chunk(pre(batch))
            actions = post(chunk).squeeze(0).cpu().numpy()          # (チャンク, 6) 度
        t2 = time.perf_counter()
        meas = batch["observation.state"].numpy()
        if detector is not None and detector.update(time.perf_counter() - t_start, float(meas[5]), kin.pose_of(dict(zip(JOINTS[:5], map(float, meas[:5]))))["z"]):
            return True, "grasp"
        if args.rule_close and not args.dry_run and GOAL["xy"] is not None:
            from tissue_pickup.picking import wrist_grasp as wg
            tp = kin.pose_of(dict(zip(JOINTS[:5], map(float, meas[:5]))))
            err = 1000 * float(np.hypot(tp["x"] - GOAL["xy"][0], tp["y"] - GOAL["xy"][1]))
            low = tp["z"] <= wg.bean_center_z() + wg.CLOSE_ABOVE + 0.004
            near_close = near_close + 1 if (low and err <= args.close_tol_mm) else 0
            if near_close >= (args.close_confirm or (1 if args.close_refine else 2)):      # 既定: 微調整ありなら 1 回 (最後は画像で合わせる)、なしなら 2 回
                print(f"▶ 目標の真上 (ずれ {err:.1f}mm、高さ {1000 * tp['z']:.0f}mm) に着きました。ルールで閉じます", flush=True)
                return rule_close(arm, args)
        print(f"[{time.perf_counter() - t_start:5.1f}s] 観測 {1000 * (t1 - t0):3.0f}ms / 推論 {1000 * (t2 - t1):3.0f}ms / 先頭の指令 − 実測 [度]: "
              + " ".join(f"{d:+5.1f}" for d in actions[0] - meas), flush=True)
        if args.dry_run:
            time.sleep(0.3)
            continue
        for k in range(exec_steps):
            tick = time.perf_counter()
            cmd = clamp_step(actions[k], prev, args.max_step_deg, args.max_grip_step)
            measured = np.array([arm.measured()[j] for j in JOINTS]) if k == 0 else None
            if measured is not None and np.max(np.abs(cmd[:5] - measured[:5])) > args.max_err_deg:
                arm.stop()
                return False, f"実測との差が大きい ({np.max(np.abs(cmd[:5] - measured[:5])):.0f} 度)"
            if arm._z(cmd[:5]) < arm.cfg.z_min - 0.005:                # 床より下へは送らない
                stuck += 1
                if stuck > 10:
                    arm.stop()
                    return False, "床の下限"
            else:
                stuck = 0
                arm._send(cmd[:5], float(cmd[5]))
                arm.plan, arm.grip_cmd, prev = cmd[:5].copy(), float(cmd[5]), cmd
            time.sleep(max(1.0 / HZ - (time.perf_counter() - tick), 0.0))
            step += 1
            if detector is not None and step % 3 == 0:                  # 約 10Hz で、掴んだかを見る
                qm = arm.measured()
                if detector.update(time.perf_counter() - t_start, qm["gripper"], kin.pose_of(qm)["z"]):
                    return True, "grasp"


def main() -> None:
    ap = argparse.ArgumentParser(description="学習した ACT で、実機の腕を動かす")
    ap.add_argument("--model", required=True, help="モデルのフォルダ、または Hugging Face のリポジトリ名")
    ap.add_argument("--device", help="mps / cpu / cuda (省略時は自動)")
    ap.add_argument("--exec-steps", type=int, help="1 回の予測から実行するコマ数 (省略時は、モデルの n_action_steps)")
    ap.add_argument("--duration", type=float, default=40.0, help="1 回の試行の最長 [秒]")
    ap.add_argument("--max-step-deg", type=float, default=6.0, help="1 コマ (1/30 秒) に、関節が動く上限 [度]")
    ap.add_argument("--max-grip-step", type=float, default=15.0, help="グリッパーの 1 コマの上限")
    ap.add_argument("--max-err-deg", type=float, default=35.0, help="指令と実測の差の上限 [度]。超えたら止める")
    ap.add_argument("--start", choices=["workspace", "current"], default="workspace",
                    help="試行の前に、デモの開始姿勢 (作業姿勢) へ動かす (既定)。current は、いまの姿勢から始める")
    ap.add_argument("--near-bean", action="store_true", help="試行の前に、手首カメラで大豆を探し、その真上 (約 4cm) へ動かしてから、モデルに任せる (豆の近くから始めたときの動きを見る)")
    ap.add_argument("--free-min", type=float, default=0.0, help="--near-bean で、周りの豆までの距離の下限 (直径の何倍)。既定 0 = 孤立を問わず、手先に一番近い豆")
    ap.add_argument("--lat-min", type=float, default=0.0, help="--near-bean で、左右の豆までの距離の下限")
    ap.add_argument("--near-z", type=float, default=0.028, help="--near-bean で、手先を置く高さ [m] (床からの z。既定 2.8cm。低いほど、豆に近い)")
    ap.add_argument("--goal-xy", nargs=2, type=float, metavar=("X", "Y"), help="目標の豆の位置を、直接指定する (土台座標 [m]、閉じる瞬間の手先の位置)。目標つきのモデルだけ")
    ap.add_argument("--no-mark", action="store_true", help="目標つきのモデルでも、手首の画像に印を描かない (印なしのデータ _goal で学習したモデル用)")
    ap.add_argument("--grasp-only", action="store_true", help="学習した方策は、掴む部分だけ。豆の上へ動かす (--near-bean) のも、掴んだ後に別の皿へ運んで置くのも、ルールで行う。掴んだ判定 (グリッパーの隙間 + 手先の上昇) か、--duration で、方策を止める。続けて、次の豆へ (s の入力は、最初の 1 回だけ)")
    ap.add_argument("--rule-close", action="store_true", help="閉じるのだけ、ルールにする。方策が、目標の真上で、掴む高さまで下りて (水平のずれが --close-tol-mm 以内) 2 回続けて確認できたら、方策を止めて、ルールで、閉じて、持ち上げる (--grasp-only と一緒に)")
    ap.add_argument("--close-tol-mm", type=float, default=4.0, help="--rule-close の、水平のずれの許容 [mm] (目標 − 手先)")
    ap.add_argument("--close-confirm", type=int, default=0, help="--rule-close の、条件を満たす観測が、続けて何回で発動するか (0 = 自動: 微調整あり 1 回 / なし 2 回)")
    ap.add_argument("--close-refine", action="store_true", help="--rule-close で、閉じる前に、台本と同じ画像の微調整 (豆の高さで、閉じる点を豆に合わせる) をする")
    ap.add_argument("--start-only", action="store_true", help="開始姿勢へ動かすだけで終了する (姿勢の確認用。--allow-motion が必要)")
    ap.add_argument("--dry-run", action="store_true", help="予測だけを表示して、腕は動かさない")
    ap.add_argument("--allow-motion", action="store_true", help="腕を動かす (--dry-run でないときに必須)")
    ap.add_argument("--record", action="store_true", help="試行ごとに、学習用の記録 (operator=policy) を残す")
    ap.add_argument("--remote-ip")
    args = ap.parse_args()
    if not args.dry_run and not args.allow_motion:
        ap.error("腕を動かすには --allow-motion を付けてください (予測だけなら --dry-run)")
    if args.grasp_only and not args.near_bean:
        ap.error("--grasp-only は、--near-bean と一緒に使います (豆の上へは、ルールで動かす)")
    if args.grasp_only and "--duration" not in sys.argv:
        args.duration = 20.0               # 掴む部分だけなので、短く

    device = pick_device(args.device)
    print(f"モデルを読み込みます: {args.model} (device={device})")
    policy, pre, post = load_policy(args.model, device)
    c = policy.config
    GOAL["needed"] = "observation.environment_state" in c.input_features
    if GOAL["needed"]:
        if args.goal_xy:
            GOAL["xy"] = tuple(args.goal_xy)
        elif not args.near_bean:
            ap.error("このモデルは、目標の豆の位置を入力に使います。--near-bean (台本が豆を選ぶ) か、--goal-xy X Y を指定してください")
        else:
            GOAL["xy"] = (0.0, 0.0)      # 試行ごとに、--near-bean が決める
    if GOAL["needed"] and not args.no_mark:
        from tissue_pickup.picking import wrist_grasp as wg
        from tissue_pickup.vision import wrist_mark
        MARK.update(on=True, marker=wrist_mark.WristMarker(), z=wg.bean_center_z())
    print(f"チャンク {c.chunk_size} / 実行 {args.exec_steps or c.n_action_steps} / 入力 {list(c.input_features)}")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip(args.remote_ip)))
    ep = recording.Episode(arm, enabled=args.record and not args.dry_run)
    pool = ThreadPoolExecutor(max_workers=2)
    if args.start_only:
        if args.dry_run or not args.allow_motion:
            ap.error("--start-only は、--allow-motion が必要です (腕が動きます)")
        go_to_start(arm)
        return
    n_ok = n_ng = 0
    try:
        while True:
            q = arm.measured()
            print(f"\n腕の姿勢 (度): " + " ".join(f"{j} {q[j]:.0f}" for j in JOINTS) + f" / 電圧 {arm.battery_v()}V")
            if args.grasp_only and n_ok + n_ng > 0:
                k = (read_key() or "s")           # 続けて、次の豆へ (q で止める)
            else:
                print("学習のデモは、作業姿勢から始めました (--start workspace なら、s で、そこへ動かします。--dry-run は動かさない)。準備ができたら s + Enter (q + Enter で終了): ", end="", flush=True)
                k = ""
                while k not in ("s", "q"):
                    k = (read_key() or "")
                    time.sleep(0.05)
            if k == "q":
                break
            if args.near_bean and not args.dry_run:
                try:
                    go_near_bean(arm, args.near_z, args.free_min, args.lat_min)
                except NoBean as e:
                    print(f"■ {e}。終了します")
                    break
            elif args.start == "workspace" and not args.dry_run:
                go_to_start(arm)
            policy.reset()
            if args.record and not args.dry_run:
                ep.start("policy", operator="policy", model=str(args.model), goal_xy=(None if GOAL["xy"] is None else [round(v, 4) for v in GOAL["xy"]]), mark=MARK["on"])      # 青い点の位置を、あとから再現できるように残す (記録の画像は、点を描く前の元の画像)
            print("▶ 実行中: e=成功で終了 / f=失敗で終了 / q=止める")
            try:
                ok, why = run_episode(arm, policy, pre, post, pool, args, ep)
            except KeyboardInterrupt:
                arm.stop()
                ok, why = False, "interrupted"
            except arm_control.ArmError as e:
                print(f"■ {e}")
                ok, why = False, type(e).__name__
            if not args.dry_run:
                arm.stop()
            if ok is None:
                ep.finish(False, reason="quit") if ep.name else None
                break
            print(f"{'✅ 成功' if ok else '❌ 失敗'} {why}")
            if ep.name:
                ep.finish(ok, reason=None if ok else why)
            if args.grasp_only and not args.dry_run:
                if ok and why == "grasp":                       # 掴めた: ここから先は、ルール
                    print("▶ 掴めました。ルールで、右の皿へ運んで放します", flush=True)
                    place.carry_and_release(arm, n_ok)
                else:                                           # 掴めなかった: 爪を開いて、持ち上げて、次の豆へ
                    arm.set_gripper(arm.cfg.gripper_open)
                    p = kin.pose_of(arm.measured())
                    with arm.travel():
                        arm.move_tip(p["x"], p["y"], max(p["z"], 0.045), 90.0, p["roll"])
            n_ok, n_ng = n_ok + ok, n_ng + (not ok)
            print(f"ここまで: 成功 {n_ok} / 失敗 {n_ng}")
    finally:
        if not args.dry_run:
            arm.stop()
        ep.wait()
        pool.shutdown()
    print(f"結果: 成功 {n_ok} / 失敗 {n_ng}")


if __name__ == "__main__":
    main()
