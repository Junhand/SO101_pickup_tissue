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


def main() -> None:
    ap = argparse.ArgumentParser(description="リーダーアームで操作しながら、学習用のデータを記録する")
    ap.add_argument("--leader-port", help="リーダーアームのポート (省略時は /dev/tty.usbmodem* が 1 つなら、それ)")
    ap.add_argument("--leader-id", default="my_leader_arm")
    ap.add_argument("--remote-ip")
    ap.add_argument("--label", default="tele", help="エピソード名の頭")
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
    last: np.ndarray | None = None
    skipped = 0

    def leader_cmd() -> tuple[np.ndarray, float]:
        a = leader.get_action()
        return np.array([float(a[f"{j}.pos"]) for j in joints]), float(a["gripper.pos"])

    try:
        while True:
            diff = {j: round(float(l - m), 1) for j, l, m in zip(joints, leader_cmd()[0], arm._vec(arm.measured())) if abs(l - m) > MAX_START_DIFF_DEG}
            if not diff:
                break
            input(f"リーダーとロボットの姿勢の差が大きい関節があります (リーダー - ロボット) [度]: {diff}\nリーダーをロボットの姿勢に近づけて Enter: ")
        arm.integ = np.zeros(len(joints))
        print("準備完了。ロボットは、リーダーに追従します。\n  s=開始  e=終了(成功)  f=終了(失敗)  d=捨てる  q=終了")
        recording_now = False
        t_start = 0.0
        while True:
            tick = time.perf_counter()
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
            elif key == "s" and not recording_now:
                name = ep.start(args.label, operator="human")
                recording_now, t_start = True, time.perf_counter()
                print(f"🔴 記録開始: {name}")
            elif key in ("e", "f", "d") and recording_now:
                recording_now = False
                if key == "d":
                    ep.discard()
                    count["drop"] += 1
                    print("捨てました")
                else:
                    d = ep.finish(key == "e", reason=None if key == "e" else "human_fail", duration_s=round(time.perf_counter() - t_start, 2))
                    count["ok" if key == "e" else "ng"] += 1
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
        arm.stop()
        ep.wait()
        leader.disconnect()
    print(f"結果: 成功 {count['ok']} / 失敗 {count['ng']} / 捨てた {count['drop']}")


if __name__ == "__main__":
    main()
