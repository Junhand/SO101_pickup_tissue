#!/usr/bin/env python
"""
pick_beans.py — 手首カメラだけで、左の皿の孤立した大豆を 1 粒ずつ掴み、右の皿へ運んで放すのを、指定回数だけ繰り返す。

    mise run pick-beans -- --allow-motion -n 4

探す姿勢 (--search X Y Z) から、画像で孤立した大豆を選び、幾何で真上へ動かし、掴む (tissue_pickup/picking/wrist_grasp.py)。
掴めたら、右の皿の上 (--drop X Y Z、ずらしながら) で放す。掴めなければ、その豆は諦めて次へ。
"""

import argparse
import math
import random
import time

import cv2
import numpy as np

from tissue_pickup import config, recording, runlog
from tissue_pickup.picking import wrist_grasp as wg
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin
from tissue_pickup.vision import beans

FREE_MIN = 1.2          # 周りの豆までの距離 (直径の何倍) の下限。これ未満は、豆が接している
LAT_MIN = 1.7           # 左右の豆までの距離 (直径の何倍) の下限。爪 (開き約 13mm) が豆の両脇に入る余裕。前後の豆は、爪が横を滑るので構わない
SEARCH_EXTRA = [(0.27, 0.06, 0.05), (0.20, 0.13, 0.05), (0.27, -0.01, 0.05)]   # 手前の探す姿勢で候補がなければ、順に試す (奥、手前・左、奥・右)。4 か所で、左の皿の底の約 9 割が、カメラに写る
APPROACH_Z = 0.041      # 掴み始めの手先の高さ (豆の中心の約 7cm 上)


def candidates(g: wg.WristGrasp, tip: dict, pan: float, free_min: float = FREE_MIN, lat_min: float = LAT_MIN):
    color = g.capture()
    dz = wg.bean_center_z() - tip["z"]
    s = float(np.hypot(*(g.geo.project((0.0, -0.001, dz)) - g.geo.project((0.0, 0.0, dz)))))
    ax, ay = g.geo.project((0.0, 0.0, dz))
    out = []
    for b in beans.all_beans(color, diam_px=s * wg.BEAN_MM * 0.8):
        if b.free < free_min or b.lat_free < lat_min or not (0.35 * wg.BEAN_MM * s <= b.diameter_px <= 1.3 * wg.BEAN_MM * s):
            continue
        if b.y > 190 or b.y < 25 or b.x < 20 or b.x > 620:   # 画像の端 (皿の縁の外へ出る) は選ばない
            continue
        front, left = g.geo.locate(b.x, b.y, dz)
        dx, dy = wg.to_world(front * 1000, left * 1000, pan)
        out.append((math.hypot(b.x - ax, b.y - ay), b, tip["x"] + dx / 1000, tip["y"] + dy / 1000))
    cv2.imwrite(str(config.output_dir() / "pick_search.png"), beans.draw(color, [c[1] for c in out], None))
    return sorted(out, key=lambda c: c[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("-n", type=int, default=3, help="試す回数")
    ap.add_argument("--search", nargs=3, type=float, default=(0.20, 0.06, 0.05), metavar=("X", "Y", "Z"))
    ap.add_argument("--search-near-only", action="store_true", help="探す姿勢を、--search の 1 か所だけにする (既定は、候補がなければ、奥・横の姿勢も試す)")
    ap.add_argument("--free-min", type=float, default=FREE_MIN, help="周りの豆までの距離 (直径の何倍) の下限。大きいほど、孤立した豆だけを選ぶ。孤立した豆だけなら、約 8 割成功 (3.0)、緩めると、約 3 割 (既定 1.2)")
    ap.add_argument("--lat-min", type=float, default=LAT_MIN, help="左右の豆までの距離 (直径の何倍) の下限")
    ap.add_argument("--choose", choices=["nearest", "random"], default="nearest", help="掴む豆の選び方。nearest: 手先に一番近い (既定)。random: 見える候補から、ランダムに (データの多様性のため)")
    ap.add_argument("--record", action="store_true", help="1 粒ごとに、学習用の記録 (30fps の画像、関節、電流、指令、結果) を output/episodes/ に残す")
    ap.add_argument("--drop-here", action="store_true", help="いまの手先の (x, y) を、放す位置にする (皿の上へ、先に手で動かしておく)。--drop の z は使う")
    ap.add_argument("--drop", nargs=3, type=float, default=(0.203, -0.16, 0.02), metavar=("X", "Y", "Z"))
    args = ap.parse_args()
    if not args.allow_motion:
        ap.error("--allow-motion を付けてください (腕が動きます)")
    connection.quiet_client_log()
    arm = arm_control.Arm(connection.connect(config.remote_ip()))
    g = wg.WristGrasp(arm)
    if args.drop_here:
        t = kin.pose_of(arm.measured())
        args.drop = (t["x"], t["y"], args.drop[2])
        print(f"放す位置 (いまの手先): x={t['x']:.3f} y={t['y']:.3f}")
    rec = g.rec = runlog.Recorder("pick_beans")
    ep = recording.Episode(arm, enabled=args.record)
    rec.sink = ep if args.record else None
    print(f"記録: {rec.path}")
    ok_count, tried = 0, []
    spots = [(0.0, 0.0), (-0.03, 0.0), (0.0, 0.03), (-0.03, 0.03), (-0.015, 0.015), (0.0, 0.05), (-0.03, 0.05), (-0.05, 0.02)]   # 前 (+x) と右 (-y) は届かない
    try:
        for n in range(1, args.n + 1):
            print(f"\n=== {n}/{args.n} 粒目 ===")
            with rec.phase("search"):
                arm.set_gripper(arm.cfg.gripper_open)
                poses = [tuple(args.search)] + ([] if args.search_near_only else SEARCH_EXTRA)
                cands = []
                for sx, sy, sz in poses:
                    try:
                        with arm.travel():
                            arm.move_tip(sx, sy, sz, wg.PITCH, 0.0)
                    except (arm_control.ArmError, kin.IKError):
                        continue                                  # 届かない姿勢は、飛ばす
                    q = arm.measured()
                    tip = kin.pose_of(q)
                    cands = candidates(g, tip, q["shoulder_pan"], args.free_min, args.lat_min)
                    cands = [c for c in cands if all(math.hypot(c[2] - t[0], c[3] - t[1]) > 0.012 for t in tried)]
                    cands = [c for c in cands if arm.cfg.x_range[0] <= c[2] <= arm.cfg.x_range[1]]       # 奥すぎる豆は、候補にしない (台座が前に傾く。上限は config の arm.x_range)
                    if cands:
                        break
            if not cands:
                print("孤立した大豆が見つかりません。終了します")
                rec.fail("no_candidate")
                rec.end(False, n=n)
                break
            _, b, x, y = random.choice(cands) if args.choose == "random" else cands[0]
            tried.append((x, y))
            ep.start("bean", bean_xy=[round(x, 4), round(y, 4)], free=round(b.free, 2), image_px=[round(b.x), round(b.y)])
            print(f"候補 {len(cands)} 粒。選んだ豆: 画素 ({b.x:.0f},{b.y:.0f}) 孤立度 {b.free:.1f} → x={x:.3f} y={y:.3f}")
            try:
                with rec.phase("approach"), arm.travel():
                    arm.move_tip(x, y, APPROACH_Z, wg.PITCH, 0.0)
                held = g.grasp()
            except (wg.GraspError, arm_control.ArmError, kin.IKError) as e:
                print(f"  ■ {e}")
                rec.fail(type(e).__name__)
                held = False
            p = g.tip()
            if not held:
                print("  ❌ 掴めませんでした。次へ")
                arm.set_gripper(arm.cfg.gripper_open)
                g.goto(p["x"], p["y"], max(p["z"], 0.03), p["roll"])
                ep.finish(False, reason=rec.reason)
                rec.end(False, n=n, bean_xy=[round(x, 4), round(y, 4)], free=round(b.free, 2), battery_v=arm.battery_v())
                continue
            ox, oy = spots[ok_count % len(spots)]
            dx, dy, dz = args.drop[0] + ox, args.drop[1] + oy, args.drop[2]
            print(f"  ✅ 掴みました。右の皿 ({dx:.3f},{dy:.3f}) へ運びます")
            with rec.phase("carry"), arm.travel():
                g.goto(p["x"], p["y"], max(p["z"], 0.04), p["roll"])
                try:
                    arm.move_tip(dx, dy, 0.056, wg.PITCH, 0.0)
                except kin.IKError:                     # 届かなければ、基準の位置へ
                    dx, dy = args.drop[0], args.drop[1]
                    arm.move_tip(dx, dy, 0.056, wg.PITCH, 0.0)
                arm.move_tip(dx, dy, dz, wg.PITCH, 0.0)
            with rec.phase("release"):
                arm.set_gripper(arm.cfg.gripper_open)
                time.sleep(0.3)
                with arm.travel():
                    arm.move_tip(dx, dy, 0.043, wg.PITCH, 0.0)
            ok_count += 1
            ep.finish(True)
            row = rec.end(True, n=n, bean_xy=[round(x, 4), round(y, 4)], free=round(b.free, 2), battery_v=arm.battery_v())
            print(f"  所要 {row['total_s']:.1f} 秒 {row['phases']}")
            print(f"  放しました (ここまで成功 {ok_count} / 試行 {n})")
    except KeyboardInterrupt:
        print("\n⏹ 停止します")
        arm.stop()
        ep.finish(False, reason="interrupted")
    except (wg.GraspError, arm_control.ArmError, kin.IKError) as e:
        print(f"■ {e}")
        ep.finish(False, reason=type(e).__name__)
    ep.wait()
    print(f"\n結果: {ok_count} / {len(tried)} 粒を、右の皿へ運びました")


if __name__ == "__main__":
    main()
