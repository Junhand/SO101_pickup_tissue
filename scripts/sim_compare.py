#!/usr/bin/env python
"""
sim_compare.py — 同じ動きを、実機とシミュレーターで実行し、関節の時系列を比べる (Arm の同じコード)。

    SO101_SIM=1 mise exec -- pixi run python scripts/sim_compare.py run sim
    mise exec -- pixi run python scripts/sim_compare.py run real --allow-motion      # 腕が動く。STOP を押せる状態で
    mise exec -- pixi run python scripts/sim_compare.py compare

動き: 静止姿勢 → ready → 探す姿勢 → 爪を開く → 豆の高さまで下げる → 空で閉じる → 少し上げる → 開く。
記録は output/sim_compare/{sim,real}.json (関節の測定値の時系列と、各ステップの所要時間・到達姿勢)。
"""

import argparse
import json
import os
import time

import numpy as np

from tissue_pickup import config
from tissue_pickup.robot import arm as arm_control
from tissue_pickup.robot import connection
from tissue_pickup.robot import kinematics as kin

OUT = config.output_dir() / "sim_compare"
SEARCH = (0.20, 0.06, 0.05)
BEAN = (0.2175, 0.0365)


def run(backend: str) -> None:
    if backend == "sim":
        os.environ["SO101_SIM"] = "1"
    robot = connection.connect(config.remote_ip())
    arm = arm_control.Arm(robot)
    t0 = arm.clock()
    trace = []
    raw_get = robot.get_observation

    def get_obs():
        o = raw_get()
        trace.append({"t": arm.clock() - t0, **{k: v for k, v in o.items() if k.endswith(".pos")}})
        return o

    robot.get_observation = get_obs
    steps = []

    def step(name, fn):
        s = arm.clock() - t0
        fn()
        q = arm.measured()
        steps.append({"name": name, "start": s, "end": arm.clock() - t0, "q": q, "tip": kin.pose_of(q)})
        print(f"{name:12s} {steps[-1]['end'] - s:5.1f}s  tip x={steps[-1]['tip']['x']:.3f} y={steps[-1]['tip']['y']:.3f} z={steps[-1]['tip']['z']:.3f}  grip={q['gripper']:.1f}", flush=True)

    c = arm.cfg

    def goto(x, y, z):
        with arm.travel():
            arm.move_tip(x, y, z, 90.0, 0.0)

    step("ready", arm.go_ready)
    step("search", lambda: goto(*SEARCH))
    step("open", lambda: arm.set_gripper(c.gripper_open))
    step("above", lambda: goto(BEAN[0], BEAN[1], 0.041))
    step("down", lambda: goto(BEAN[0], BEAN[1], 0.028))
    step("close", lambda: arm.set_gripper(0.0))
    step("up", lambda: goto(BEAN[0], BEAN[1], 0.05))
    step("open2", lambda: arm.set_gripper(c.gripper_open))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{backend}.json").write_text(json.dumps({"steps": steps, "trace": trace}, ensure_ascii=False))
    print(f"保存: {OUT / (backend + '.json')} (測定 {len(trace)} 点、{steps[-1]['end']:.1f} 秒)")


def compare() -> None:
    a, b = (json.loads((OUT / f"{n}.json").read_text()) for n in ("real", "sim"))
    print(f"{'ステップ':10s} {'所要 実機':>8s} {'sim':>6s} | 到達点の差 [mm] (x, y, z) | グリッパー 実機 / sim")
    for r, s in zip(a["steps"], b["steps"]):
        d = [(s["tip"][k] - r["tip"][k]) * 1000 for k in "xyz"]
        print(f"{r['name']:10s} {r['end'] - r['start']:8.1f} {s['end'] - s['start']:6.1f} | {d[0]:+6.1f} {d[1]:+6.1f} {d[2]:+6.1f}      | {r['q']['gripper']:5.1f} / {s['q']['gripper']:5.1f}")
    keys = [f"arm_{j}.pos" for j in (*kin.ARM_JOINTS, "gripper")]

    def series(run, k, step, n=40):
        """ステップの時間を 0〜1 にそろえて、関節の値を n 点で取る (所要時間のずれを除く)。"""
        t = np.array([x["t"] for x in run["trace"]])
        v = np.array([x[k] for x in run["trace"]])
        return np.interp(np.linspace(step["start"], step["end"], n), t, v)

    print("\nステップごとに時間をそろえた、関節の差 (sim - 実機) の RMS [度]  (最大のステップ)")
    for k in keys:
        per = [np.sqrt(np.mean((series(b, k, sb) - series(a, k, sa)) ** 2)) for sa, sb in zip(a["steps"], b["steps"])]
        worst = int(np.argmax(per))
        print(f"  {k[4:-4]:14s} 全体 {np.sqrt(np.mean(np.square(per))):5.2f}   最大 {per[worst]:5.2f} ({a['steps'][worst]['name']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "compare"))
    ap.add_argument("backend", nargs="?", choices=("sim", "real"))
    ap.add_argument("--allow-motion", action="store_true")
    args = ap.parse_args()
    if args.mode == "compare":
        return compare()
    if args.backend == "real" and not args.allow_motion:
        ap.error("実機は --allow-motion が要ります (腕が動きます)")
    connection.quiet_client_log()
    run(args.backend)


if __name__ == "__main__":
    main()
