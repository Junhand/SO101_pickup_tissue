#!/usr/bin/env python
"""
teleop_record.py — リーダーアームで、ロボットの腕を操作しながら、学習用のデータを記録する (人のデモ)。

    mise run teleop-record -- --leader-port /dev/tty.usbmodemXXXX

操作 (ターミナルで、キーを押して Enter):
    s   エピソードを開始 (記録を始める。ロボットは、いつでもリーダーに追従する)
    e   エピソードを終了 (成功。豆を運べた)
    f   エピソードを終了 (失敗)
    d   エピソードを捨てる (保存しない)
    q   終了

記録の形式は、pick-beans --record と同じ (output/episodes/<名前>/、meta に operator=human)。画像と状態は Pi が 30fps で保存する。
安全: 開始時に、リーダーとロボットの姿勢の差が大きいと始めない。手先が床の下限を割る指令と、急な飛びは、送らない。
Pi のセンサー配信 (30fps) と、ホストを起動しておく。緊急停止は scripts/estop.py。
"""

import argparse
import glob
import select
import sys
import time

import numpy as np

from tissue_pickup import config, recording
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin

HZ = 30.0
MAX_START_DIFF_DEG = 15.0     # 開始時のリーダーとロボットの差の上限
MAX_JUMP_DEG = 25.0           # 1 コマで、これ以上リーダーが飛んだら、送らない (通信の乱れや、リーダーの異常)


def read_key() -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower()[:1]
    return None


class Viewer:
    """手首カメラの映像に、目標の豆の印 (青い点) を重ねて見せる。取得と描画は別スレッド (制御を止めない)。姿勢は、本線が、約 5Hz で渡す。"""

    def __init__(self):
        import threading
        self.q, self.goal, self.img, self.stop = None, None, None, False
        from tissue_pickup.picking import wrist_grasp as wg
        from tissue_pickup.vision import wrist_mark
        self.marker, self.z, self.wm = wrist_mark.WristMarker(), wg.bean_center_z(), wrist_mark
        threading.Thread(target=self.run, daemon=True).start()

    def run(self) -> None:
        import cv2
        from tissue_pickup import sensors
        while not self.stop:
            try:
                rgb = np.ascontiguousarray(sensors.fetch("gemini", jpeg=True, max_age_s=1.0)["color"][..., ::-1])
                if self.goal is not None and self.q is not None:
                    rgb = self.wm.draw_mark(rgb, self.marker, self.q, self.goal, self.z)
                self.img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (960, 720))
            except Exception:  # noqa: BLE001 — 表示の失敗で、操作を止めない
                time.sleep(0.2)

    def show(self) -> None:
        import cv2
        if self.img is not None:
            cv2.imshow("wrist (blue ring = target bean)", self.img)
        k = cv2.waitKey(1)
        return chr(k & 0xFF) if k != -1 and (k & 0xFF) < 128 else ""

    def nudge(self, du: float, dv: float) -> None:
        """円を、画像の上で (du, dv) 画素だけ動かす (目標の世界の位置を、そのぶん直す)。a=左 d=右 w=上 x=下。"""
        import numpy as _np
        if self.goal is None or self.q is None:
            return
        gx, gy = self.goal
        P = lambda x, y: _np.array(self.marker.project(self.q, _np.array([x, y, self.z]))[:2])
        e = 0.002
        J = _np.stack([(P(gx + e, gy) - P(gx, gy)) / e, (P(gx, gy + e) - P(gx, gy)) / e], axis=1)     # 世界 (x, y) → 画素
        d = _np.linalg.solve(J, _np.array([du, dv]))
        self.goal = (gx + float(d[0]), gy + float(d[1]))


def pick_target(arm, free_min: float, lat_min: float, near_z: float, tried: list):
    """ロボットが、自分で、豆を探して選び、その真上へ動く。選んだ豆の位置 (x, y) と画素を返す。"""
    import math
    import pick_beans
    from tissue_pickup.picking import wrist_grasp as wg
    g = wg.WristGrasp(arm, log=lambda *a: None)
    arm.set_gripper(arm.cfg.gripper_open)
    with arm.travel():
        arm.move_tip(0.20, 0.06, 0.05, wg.PITCH, 0.0)
    q = arm.measured()
    cands = pick_beans.candidates(g, kin.pose_of(q), q["shoulder_pan"], free_min, lat_min)
    cands = [c for c in cands if all(math.hypot(c[2] - t[0], c[3] - t[1]) > 0.012 for t in tried)]
    if not cands:
        return None
    _, b, x, y = cands[0]
    from tissue_pickup.vision.wrist_mark import DETECT_TO_BEAN
    raw = (x, y)
    x, y = x + DETECT_TO_BEAN[0], y + DETECT_TO_BEAN[1]          # 検出のずれを直して、豆の位置にする
    with arm.travel():
        arm.move_tip(x, y, pick_beans.APPROACH_Z, wg.PITCH, 0.0)
        arm.move_tip(x, y, near_z, wg.PITCH, 0.0)
    return x, y, (round(b.x), round(b.y)), round(b.free, 2), raw


def main() -> None:
    ap = argparse.ArgumentParser(description="リーダーアームで操作しながら、学習用のデータを記録する")
    ap.add_argument("--leader-port", help="リーダーアームのポート (省略時は /dev/tty.usbmodem* が 1 つなら、それ)")
    ap.add_argument("--leader-id", default="my_leader_arm")
    ap.add_argument("--remote-ip")
    ap.add_argument("--label", default="tele", help="エピソード名の頭")
    ap.add_argument("--mark", action="store_true", help="印つきのデモを撮る: n で、ロボットが豆を選んで、真上へ動く。手首カメラの映像に、青い点 (掴む豆) を重ねて、画面に出す。点に合わせて掴む")
    ap.add_argument("--near-z", type=float, default=0.028, help="--mark で、豆の上に置く手先の高さ [m]")
    ap.add_argument("--free-min", type=float, default=0.0, help="--mark で、豆を選ぶときの、周りの豆までの距離の下限 (直径の何倍)。既定 0 = 孤立を問わず、手先に一番近い豆")
    ap.add_argument("--lat-min", type=float, default=0.0, help="--mark で、左右の豆までの距離の下限 (直径の何倍)")
    ap.add_argument("--no-auto-place", action="store_true", help="g (掴んだ → あとは自動で右の皿へ運ぶ) を使わない。運ぶところも、リーダーで操作する")
    ap.add_argument("--lift-cm", type=float, default=1.5, help="自動判定: 挟んだ位置から、手先がこれだけ上がったら、掴んだと判断する [cm]")
    ap.add_argument("--hold-s", type=float, default=0.4, help="自動判定: 豆の大きさ分の隙間で、グリッパーが、これだけ続けて止まっていること [秒]")
    ap.add_argument("--drop", nargs=3, type=float, default=(0.203, -0.16, 0.02), metavar=("X", "Y", "Z"), help="自動で運ぶとき、放す位置 (右の皿)")
    ap.add_argument("--no-fetch", action="store_true", help="Pi からのコピーをしない (後でまとめてコピーする)")
    args = ap.parse_args()

    port = args.leader_port
    if not port:
        found = glob.glob("/dev/tty.usbmodem*")
        if len(found) != 1:
            ap.error(f"リーダーアームのポートを --leader-port で指定してください (見つかったもの: {found})")
        port = found[0]

    from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig

    connection.quiet_client_log()
    leader = SO100Leader(SO100LeaderConfig(port=port, id=args.leader_id))
    leader.connect()
    arm = arm_control.Arm(connection.connect(config.remote_ip(args.remote_ip)))
    ep = recording.Episode(arm, fetch=not args.no_fetch)
    joints = list(kin.ARM_JOINTS)
    count = {"ok": 0, "ng": 0, "drop": 0}
    viewer = Viewer() if args.mark else None
    target, tried, following, tick_n = None, [], True, 0
    hold = {"since": None, "z0": 0.0}                  # 自動判定: 豆を挟み始めた時刻と、そのときの手先の高さ
    qm: dict | None = None                              # 約 10Hz で読む、ロボットの実測
    last: np.ndarray | None = None
    skipped = 0

    def leader_cmd() -> tuple[np.ndarray, float]:
        a = leader.get_action()
        return np.array([float(a[f"{j}.pos"]) for j in joints]), float(a["gripper.pos"])

    def is_hold(gv: float) -> bool:
        """豆を挟んでいる: グリッパーの実測が、空で閉じた値より、豆の大きさ分だけ開いて止まっている (上限 6)。"""
        return arm.cfg.grasp_margin < gv - arm.cfg.gripper_empty_closed and gv < min(arm.cfg.grasp_max, 6.0)

    def align_leader(msg: str) -> None:
        """リーダーを、ロボットの姿勢に合わせるまで、追従しない。点が、豆からずれていれば、a/d/w/x で動かせる。"""
        nonlocal target, last
        print(msg)
        while True:
            if viewer is not None:
                viewer.q = arm.measured()
                vk = viewer.show()
                if vk and vk in "adwx" and target is not None:
                    viewer.nudge({"a": -6, "d": 6}.get(vk, 0), {"w": -6, "x": 6}.get(vk, 0))
                    target = (viewer.goal[0], viewer.goal[1], target[2], target[3], target[4])
            diff = {j: round(float(l - m), 1) for j, l, m in zip(joints, leader_cmd()[0], arm._vec(arm.measured())) if abs(l - m) > MAX_START_DIFF_DEG}
            if not diff:
                break
            print(f"  リーダー − ロボット [度]: {diff}", end="\r", flush=True)
            time.sleep(0.2)
        arm.integ = np.zeros(len(joints))
        last = None

    def auto_place() -> None:
        """掴んだ後を、自動で行う: 持ち上げる → 右の皿へ運ぶ → 放す (台本と同じ)。"""
        from tissue_pickup.picking import wrist_grasp as wg
        spots = [(0.0, 0.0), (-0.03, 0.0), (0.0, 0.03), (-0.03, 0.03), (-0.015, 0.015), (0.0, 0.05), (-0.03, 0.05), (-0.05, 0.02)]
        ox, oy = spots[count["ok"] % len(spots)]
        dx, dy, dz = args.drop[0] + ox, args.drop[1] + oy, args.drop[2]
        p = kin.pose_of(arm.measured())
        with arm.travel():
            arm.move_tip(p["x"], p["y"], max(p["z"], 0.045), wg.PITCH, p["roll"])
            try:
                arm.move_tip(dx, dy, 0.056, wg.PITCH, 0.0)
            except kin.IKError:                                     # 届かなければ、基準の位置へ
                dx, dy = args.drop[0], args.drop[1]
                arm.move_tip(dx, dy, 0.056, wg.PITCH, 0.0)
            arm.move_tip(dx, dy, dz, wg.PITCH, 0.0)
        arm.set_gripper(arm.cfg.gripper_open)
        time.sleep(0.3)
        with arm.travel():
            arm.move_tip(dx, dy, 0.043, wg.PITCH, 0.0)

    try:
        while True:
            diff = {j: round(float(l - m), 1) for j, l, m in zip(joints, leader_cmd()[0], arm._vec(arm.measured())) if abs(l - m) > MAX_START_DIFF_DEG}
            if not diff:
                break
            input(f"リーダーとロボットの姿勢の差が大きい関節があります (リーダー - ロボット) [度]: {diff}\nリーダーをロボットの姿勢に近づけて Enter: ")
        arm.integ = np.zeros(len(joints))
        print("準備完了。ロボットは、リーダーに追従します。\n  " + ("n=豆を選ぶ  " if args.mark else "") + "s=開始  " + ("掴んだら自動で運ぶ (g で手動)  " if not args.no_auto_place else "") + "e=終了(成功)  f=終了(失敗)  d=捨てる  q=終了")
        recording_now = False
        t_start = 0.0
        while True:
            tick = time.perf_counter()
            tick_n += 1
            auto_trigger = False
            if tick_n % 3 == 0 and (viewer is not None or (recording_now and not args.no_auto_place)):
                qm = arm.measured()                                 # 約 10Hz で、実測を読む
                if viewer is not None:
                    viewer.q = {j: v for j, v in qm.items() if j in joints}
                if recording_now and not args.no_auto_place:       # 自動判定: 豆の大きさ分の隙間で止まり、手先が上がった
                    gv, z = qm["gripper"], kin.pose_of(qm)["z"]
                    if is_hold(gv):
                        if hold["since"] is None:
                            hold["since"], hold["z0"] = time.perf_counter(), z
                        elif time.perf_counter() - hold["since"] >= args.hold_s and z - hold["z0"] >= args.lift_cm / 100:
                            auto_trigger = True
                    else:
                        hold["since"] = None
            if viewer is not None:
                vk = viewer.show()
                if vk in "adwx" and vk and target is not None:
                    viewer.nudge({"a": -6, "d": 6}.get(vk, 0), {"w": -6, "x": 6}.get(vk, 0))
                    target = (viewer.goal[0], viewer.goal[1], target[2], target[3], target[4])
            cmd, grip = leader_cmd()
            ok = True
            if last is not None and np.max(np.abs(cmd - last)) > MAX_JUMP_DEG:
                ok, skipped = False, skipped + 1                    # 急な飛びは送らない
            if ok and arm._z(cmd) < arm.cfg.z_min - 0.005:
                ok, skipped = False, skipped + 1                    # 床より下へは送らない
            if ok:
                arm._send(cmd, grip)
                arm.plan, arm.grip_cmd, last = cmd.copy(), grip, cmd.copy()
            elif skipped % 30 == 1:
                print("⚠️ 指令を送りませんでした (急な飛び、または床より下)。リーダーの姿勢を確認してください", flush=True)
            key = read_key()
            if key == "q":
                if recording_now:
                    print("エピソードの記録中です。先に e / f / d を押してください")
                else:
                    break
            elif key == "n" and args.mark and not recording_now:
                print("豆を探して、選びます (ロボットが動きます)...")
                r = pick_target(arm, args.free_min, args.lat_min, args.near_z, tried)
                if r is None:
                    print("豆が見つかりません (皿の上の豆を確認してください)")
                else:
                    x, y, px, free, raw = r
                    target = (x, y, px, free, raw)
                    tried.append((x, y))
                    viewer.goal, viewer.q = (x, y), arm.measured()
                    print(f"選んだ豆: x={x:.3f} y={y:.3f} (画素 {px})。青い点が、その豆です。リーダーを、ロボットの姿勢に合わせてください")
                    align_leader("")
                    print("合いました。点が豆からずれていたら、画面のウィンドウ上で a (左) d (右) w (上) x (下) を押して、点を豆に合わせてください。s で記録を始めます")
            elif key == "s" and not recording_now:
                if args.mark and target is None:
                    print("先に n で、豆を選んでください")
                    continue
                meta = {"goal_xy": [round(target[0], 4), round(target[1], 4)], "goal_px": list(target[2]), "free": target[3], "detect_xy": [round(target[4][0], 4), round(target[4][1], 4)]} if args.mark else {}
                name = ep.start(args.label, operator="human", **meta)
                recording_now, t_start = True, time.perf_counter()
                hold["since"] = None
                print(f"🔴 記録開始: {name}")
            elif (key == "g" or auto_trigger) and recording_now and not args.no_auto_place:
                gv = arm.measured()["gripper"]
                if not is_hold(gv):
                    print(f"⚠️ 豆を挟んでいません (グリッパー {gv:.1f}。空で閉じると {arm.cfg.gripper_empty_closed})。掴んでから g を押してください")
                    hold["since"] = None
                    continue
                hold["since"] = None
                print(("掴みを検出しました (豆の大きさ分の隙間で、手先が上がった)。" if auto_trigger else "掴めています。") + "ここからは自動で、右の皿へ運んで、放します (リーダーは、動かさないでください)")
                ep.event("auto_place_start")
                try:
                    auto_place()
                    ep.event("auto_place_end")
                    d = ep.finish(True, reason=None, duration_s=round(time.perf_counter() - t_start, 2), auto_place=True)
                    count["ok"] += 1
                    tried.clear()
                    print(f"保存: {d} (成功、{time.perf_counter() - t_start:.1f} 秒)  成功 {count['ok']} / 失敗 {count['ng']}")
                except (kin.IKError, arm_control.ArmError) as e:
                    print(f"■ 自動で運べませんでした: {e}")
                    d = ep.finish(False, reason=type(e).__name__, duration_s=round(time.perf_counter() - t_start, 2))
                    count["ng"] += 1
                recording_now = False
                if viewer is not None:
                    target, viewer.goal = None, None
                from tissue_pickup.picking import wrist_grasp as wg
                with arm.travel():
                    arm.move_tip(0.20, 0.06, 0.05, wg.PITCH, 0.0)    # 探す姿勢へ戻る
                align_leader("リーダーを、ロボットの姿勢 (探す姿勢) に合わせてください。合ったら、n で、次の豆を選びます")
                print("\n合いました")
            elif key in ("e", "f", "d") and recording_now:
                recording_now = False
                if viewer is not None:
                    target, viewer.goal = None, None              # 次は、n で選び直す
                if key == "d":
                    ep.discard()
                    count["drop"] += 1
                    print("捨てました")
                else:
                    d = ep.finish(key == "e", reason=None if key == "e" else "human_fail", duration_s=round(time.perf_counter() - t_start, 2))
                    count["ok" if key == "e" else "ng"] += 1
                    if key == "e":
                        tried.clear()                             # 運べた = その豆は無くなった。失敗なら、同じ豆を、続けて選ばない
                    print(f"保存: {d} ({'成功' if key == 'e' else '失敗'}、{time.perf_counter() - t_start:.1f} 秒)  成功 {count['ok']} / 失敗 {count['ng']}")
            time.sleep(max(1.0 / HZ - (time.perf_counter() - tick), 0.0))
    except KeyboardInterrupt:
        print("\n⏹ 中断します")
        if ep.name is not None:
            ep.finish(False, reason="interrupted")
    except arm_control.ArmError as e:
        print(f"■ {e}")
        if ep.name is not None:
            ep.finish(False, reason=type(e).__name__)
    finally:
        if viewer is not None:
            viewer.stop = True
        arm.stop()
        ep.wait()
        leader.disconnect()
    print(f"結果: 成功 {count['ok']} / 失敗 {count['ng']} / 捨てた {count['drop']}")


if __name__ == "__main__":
    main()
