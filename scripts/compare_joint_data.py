#!/usr/bin/env python
"""
compare_joint_data.py — 関節のデータ (状態 observation.state と、指令 action) の分布が、実機とシミュレーターで、似ているかを比べる。

    mise exec -- pixi run python scripts/compare_joint_data.py [--n 40]

3 群: 人のデモ (tele_*、action = リーダー)、実機のスクリプト (bean_* の成功、--since 以降)、シミュレーター (output/sim_episodes の成功)。
各エピソードを 30Hz にそろえて、関節ごとの値の範囲、速さ、指令と状態のずれ、グリッパー、所要時間、群どうしの分布の距離 (Wasserstein、人のデモの標準偏差で割る) を出す。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from tissue_pickup import config

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def load(d: Path):
    try:
        meta = json.loads((d / "meta.json").read_text())
        st = [json.loads(l) for l in (d / "state.jsonl").read_text().splitlines() if l]
        ac = [json.loads(l) for l in (d / "actions.jsonl").read_text().splitlines() if l]
    except (OSError, ValueError):
        return None
    if not meta.get("success") or len(st) < 60 or len(ac) < 60:
        return None
    ts = np.array([r["t"] for r in st])
    S = np.array([[r["pos"][j] for j in JOINTS] for r in st])
    ta = np.array([r["t"] for r in ac])
    A = np.array([r["q"] + [r["grip"]] for r in ac])
    t = np.arange(max(ts[0], ta[0]), min(ts[-1], ta[-1]), 1 / 30)
    S30 = np.stack([np.interp(t, ts, S[:, i]) for i in range(6)], 1)
    A30 = np.stack([np.interp(t, ta, A[:, i]) for i in range(6)], 1)
    return S30, A30


def group(root: Path, pattern: str, since: str, n: int):
    out = []
    for d in sorted(root.glob(pattern)):
        if d.name.split("_", 1)[-1] < since:
            continue
        e = load(d)
        if e is not None:
            out.append(e)
    step = max(len(out) // n, 1)
    return out[::step][:n]


def stats(name: str, eps):
    S = np.concatenate([e[0] for e in eps])
    A = np.concatenate([e[1] for e in eps])
    dur = [len(e[0]) / 30 for e in eps]
    v = np.concatenate([np.abs(np.diff(e[0], axis=0)) * 30 for e in eps])
    gap = np.concatenate([e[1] - e[0] for e in eps])
    print(f"\n■ {name}: エピソード {len(eps)} 件 / コマ {len(S)} / 所要 平均 {np.mean(dur):.1f} 秒 (中央値 {np.median(dur):.1f}、最大 {np.max(dur):.1f})")
    print(f"  {'関節':14s} {'状態 平均':>9s} {'標準偏差':>8s} {'p5':>7s} {'p95':>7s} | {'速さ 平均':>8s} {'p95 [度/s]':>10s} | {'指令-状態 平均':>12s} {'RMS':>6s}")
    for i, j in enumerate(JOINTS):
        print(f"  {j:14s} {S[:, i].mean():9.1f} {S[:, i].std():8.1f} {np.percentile(S[:, i], 5):7.1f} {np.percentile(S[:, i], 95):7.1f} | "
              f"{v[:, i].mean():8.1f} {np.percentile(v[:, i], 95):10.1f} | {gap[:, i].mean():12.2f} {np.sqrt((gap[:, i] ** 2).mean()):6.2f}")
    g = S[:, 5]
    print(f"  グリッパー: 閉 (p5) {np.percentile(g, 5):.1f} / 挟み (3.5〜8 の割合) {np.mean((g > 3.5) & (g < 8)):.2f} / 開 (p95) {np.percentile(g, 95):.1f}")
    return S, A


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="各群の、使うエピソード数の上限")
    ap.add_argument("--since-robot", default="20261226_085000")
    args = ap.parse_args()
    root = config.output_dir() / "episodes"
    human = group(root, "tele_*", "", args.n)
    robot = group(root, "bean_*", args.since_robot, args.n)
    sim = group(config.output_dir() / "sim_episodes", "bean_*", "", args.n)
    data = {}
    for name, eps in (("人のデモ (実機、action = リーダー)", human), ("実機のスクリプト (action = 指令)", robot), ("シミュレーター (action = 指令)", sim)):
        if eps:
            data[name] = stats(name, eps)
    names = list(data)
    ref = names[0]
    print(f"\n■ 分布の距離 (Wasserstein / {ref.split(' ')[0]} の標準偏差)。小さいほど、似ている。0.1 未満は、ほぼ同じ分布")
    print(f"  {'関節':14s} " + " ".join(f"{a.split(' ')[0]}-{b.split(' ')[0]}:>10s".replace(":>10s", "").rjust(18) for a, b in [(names[i], names[k]) for i in range(len(names)) for k in range(i + 1, len(names))]))
    for kind, idx in (("状態", 0), ("指令", 1)):
        for i, j in enumerate(JOINTS):
            row = []
            for a in range(len(names)):
                for b in range(a + 1, len(names)):
                    x, y = data[names[a]][idx][:, i], data[names[b]][idx][:, i]
                    row.append(wasserstein_distance(x[::3], y[::3]) / max(data[ref][idx][:, i].std(), 1e-6))
            print(f"  {kind} {j:12s} " + " ".join(f"{v:18.2f}" for v in row))


if __name__ == "__main__":
    main()
