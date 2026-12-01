#!/usr/bin/env python
"""
背面の箱へ落とす動作を、リーダーアームで 1 回録画して data/drop_motion.json に保存する。

    python scripts/record_drop.py --leader-port /dev/tty.usbmodemXXXX

録画の始め: 腕を前に出して持ち上げた姿勢 (ティッシュを掴んで持ち上げた直後の姿勢)。
録画の内容: 背面の箱の上へ運ぶ → 爪を開く → 静止姿勢に戻る。終わったら Ctrl+C。
録画中、ロボットの腕はリーダーアームと同じに動く (台車は動かない)。
"""

import argparse
import json
import time

from tissue_pickup import config
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection

MAX_START_DIFF_DEG = 15.0   # 録画開始時のリーダーとロボットの差の上限 (大きいと腕が急に動く)
HZ = 30.0


def start_difference(leader: dict, follower: dict) -> dict:
    """上限を超えている関節と差 [度]。"""
    return {j: round(leader[f"{j}.pos"] - follower[j], 1) for j in arm_control.kin.ARM_JOINTS
            if abs(leader[f"{j}.pos"] - follower[j]) > MAX_START_DIFF_DEG}


def main() -> None:
    ap = argparse.ArgumentParser(description="背面の箱へ落とす動作を録画する")
    ap.add_argument("--leader-port", required=True, help="リーダーアームのポート (lerobot-find-port で調べる)")
    ap.add_argument("--leader-id", default="my_leader_arm", help="リーダーアームの校正で付けた名前")
    ap.add_argument("--remote-ip", help="Pi の IP アドレス (省略時は config.json)")
    args = ap.parse_args()

    from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig

    remote_ip = config.remote_ip(args.remote_ip)
    if config.DROP_MOTION.exists() and input("録画が既にあります。上書きしますか? [y/N]: ").strip().lower() != "y":
        return
    connection.quiet_client_log()
    leader = SO100Leader(SO100LeaderConfig(port=args.leader_port, id=args.leader_id))
    leader.connect()
    arm = arm_control.Arm(connection.connect(remote_ip))
    frames: list[dict] = []
    try:
        while True:
            input("リーダーアームをロボットと同じ姿勢にして Enter: ")
            diff = start_difference(leader.get_action(), arm.measured())
            if not diff:
                break
            print(f"差が大きい関節があります (リーダー - ロボット) [度]: {diff}")
        print("🔴 録画中 — 背面の箱の上へ運ぶ → 爪を開く → 静止姿勢へ。終わったら Ctrl+C")
        t0 = time.perf_counter()
        while True:
            tick = time.perf_counter()
            if config.STOP_FILE.exists():
                print("■ 緊急停止されたので録画を中止します (保存しません)")
                return
            joints = {k: float(v) for k, v in leader.get_action().items()}
            frames.append({"t": tick - t0, "joints": joints})
            arm.robot.send_action({**{f"arm_{k}": v for k, v in joints.items()},
                                   "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
            time.sleep(max(1.0 / HZ - (time.perf_counter() - tick), 0.0))
    except KeyboardInterrupt:
        if len(frames) > HZ:
            config.DATA.mkdir(exist_ok=True)
            config.DROP_MOTION.write_text(json.dumps(frames))
            print(f"\n保存しました: {config.DROP_MOTION} ({frames[-1]['t']:.1f} 秒)")
        else:
            print("\n録画が短いので保存しません")
    finally:
        leader.disconnect()
        arm.robot.disconnect()


if __name__ == "__main__":
    main()
