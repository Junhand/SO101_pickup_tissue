#!/usr/bin/env python
"""
sim_replay.py — 段階 B: 実機の記録 (指令 actions.jsonl) を、MuJoCo のサーボ (位置アクチュエータ) へ流し、
シミュレーターの関節角が、実機の測定値 (state.jsonl) と、どれだけ合うかを測る (実機は動かさない)。

    mise exec -- pixi run python scripts/sim_replay.py [--kp 12] [--kv 0.4] [--delay 0.18] [-n 12] [--tune]

--tune で、遅れ・kp・kv を、粗い格子で探し、誤差が最小の組を出す。手首の roll と、グリッパーは、対象外 (グリッパーは、掴む接触が絡むため、別に扱う)。
"""

import argparse
import glob
import itertools
import json

import mujoco
import numpy as np

from tissue_pickup.robot import kinematics as kin
from tissue_pickup.sim import model as sim

J = list(kin.ARM_JOINTS)


def load_episode(d: str):
    s = [json.loads(line) for line in open(f"{d}/state.jsonl")]
    a = [json.loads(line) for line in open(f"{d}/actions.jsonl")]
    ts = np.array([x["t"] for x in s])
    S = np.array([[x["pos"][j] for j in J] for x in s])
    ta = np.array([x["t"] for x in a])
    A = np.array([x["q"] for x in a])
    return ts, S, ta, A


def run(ep, kp: float, kv: float, delay: float, scale: dict | None = None):
    ts, S, ta, A = ep
    kps = {j: kp * (scale or {}).get(j, 1.0) for j in J}
    kvs = {j: kv * (scale or {}).get(j, 1.0) for j in J}
    m = sim.load_actuated(kps, kvs)
    d = mujoco.MjData(m)
    adr = [m.joint(j).qposadr[0] for j in J]
    sim.set_joints(m, d, dict(zip(J, S[0])))
    dt = m.opt.timestep
    t0, t1 = ta[0], ta[-1]
    out = np.full_like(S, np.nan)
    idx = np.where((ts >= t0 + 1.0) & (ts <= t1))[0]
    t = ts[idx[0]] - 1.0
    d.ctrl[:] = np.radians(A[0])
    for i in range(len(ts)):
        if ts[i] < t0:
            continue
        while t < ts[i]:
            d.ctrl[:] = np.radians([np.interp(t - delay, ta, A[:, k]) for k in range(len(J))])
            mujoco.mj_step(m, d)
            t += dt
        out[i] = np.degrees(d.qpos[adr])
    return out


def error(ep, out, skip_s: float = 1.0):
    ts, S = ep[0], ep[1]
    ok = ~np.isnan(out[:, 0]) & (ts > ep[2][0] + skip_s)
    diff = out[ok] - S[ok]
    return np.sqrt(np.mean(diff**2, axis=0)), diff.mean(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=12, help="使うエピソード数")
    ap.add_argument("--kp", type=float, default=16.0)
    ap.add_argument("--kv", type=float, default=0.4)
    ap.add_argument("--delay", type=float, default=0.18)
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    eps = []
    for d in sorted(glob.glob("output/episodes/tele_*")):
        try:
            ep = load_episode(d)
        except Exception:
            continue
        if len(ep[2]) > 100:
            eps.append((d, ep))
        if len(eps) >= args.n:
            break
    print(f"エピソード {len(eps)} 本")

    def score(kp, kv, delay):
        rms = np.array([error(ep, run(ep, kp, kv, delay))[0] for _, ep in eps])
        return rms.mean(axis=0)

    if args.tune:
        best = None
        for kp, kv, dl in itertools.product((4, 8, 16, 32), (0.1, 0.4, 1.0), (0.12, 0.18, 0.24)):
            r = score(kp, kv, dl)
            tot = float(np.sqrt(np.mean(r[:4] ** 2)))
            print(f"kp {kp:>3} kv {kv:.1f} 遅れ {dl:.2f}s → 腕 4 関節の RMS {tot:.2f}度  {np.round(r, 2)}")
            if best is None or tot < best[0]:
                best = (tot, kp, kv, dl)
        print(f"\n最良: RMS {best[0]:.2f}度 (kp {best[1]}, kv {best[2]}, 遅れ {best[3]}s)")
        return
    for name, ep in eps:
        rms, bias = error(ep, run(ep, args.kp, args.kv, args.delay))
        print(f"{name.split('/')[-1]}: RMS {np.round(rms, 2)} 偏り {np.round(bias, 2)}")


if __name__ == "__main__":
    main()
