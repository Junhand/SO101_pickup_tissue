#!/usr/bin/env python
"""
duration_report.py — 全ての学習データの、時間 (掴む部分の長さ) を、集計する (読み取りだけ)。結果は tmp/durations.json (1 行 1 エピソード)。

    mise exec -- pixi run python scripts/duration_report.py

群: 実機のスクリプト / シミュレーター A (固定、旧) / B (多様、旧) / A2 (固定、新しい爪) / B2 (多様、新しい爪)。
学習に使うのと同じ規則 (掴む部分に切り出し、確認 (audit) に合格、除外リストを除く、シミュレーターは、時刻順の先頭 100 件)。
"""

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import to_lerobot as t  # noqa: E402
from tissue_pickup import config  # noqa: E402
from tissue_pickup.picking import exclude  # noqa: E402

GROUPS = [
    ("実機のスクリプト", "episodes", "bean_*", "20261226_085000", None),
    ("シミュレーター A (固定・旧)", "sim_episodes", "bean_*", "", 100),
    ("シミュレーター B (多様・旧)", "sim_episodes_div", "bean_*", "", 100),
    ("シミュレーター A2 (固定・新)", "sim_episodes_v2", "bean_*", "", 100),
    ("シミュレーター B2 (多様・新)", "sim_episodes_div_v2", "bean_*", "", 100),
]


def main() -> None:
    out, summary = [], []
    for gname, root, pat, since, limit in GROUPS:
        base = config.output_dir() / root
        if not base.exists():
            continue
        n = 0
        for d in sorted(glob.glob(str(base / pat))):
            name = os.path.basename(d)
            if name.split("bean_")[-1] < since or exclude.is_excluded(name):
                continue
            try:
                if not json.loads(Path(d, "meta.json").read_text()).get("success"):
                    continue
            except (OSError, ValueError):
                continue
            e = t.load(Path(d), front=True)
            if e is None:
                continue
            g = e["meta"].get("goal_xy")
            tgt = tuple(g) if g else t.grasp_target(e)
            if tgt is None:
                continue
            e["target"] = tgt
            t.grasp_target(e)
            w = t.grasp_window(e)
            if w is None or t.audit_episode(e, w, True):
                continue
            ts = e["t_state"]
            sel = (ts >= w[0]) & (ts <= w[1])
            # 止まっている時間: 手先が 3 mm/s 未満で動く割合 (掴む部分)
            from tissue_pickup.robot import kinematics as kin
            tip = np.array([[p["x"], p["y"], p["z"]] for p in (kin.pose_of(dict(zip(kin.ARM_JOINTS, q[:5]))) for q in e["state"][sel])])
            sp = np.linalg.norm(np.diff(tip, axis=0), axis=1) / np.maximum(np.diff(ts[sel]), 1e-3) * 1000 if len(tip) > 2 else np.array([0.0])
            out.append({"group": gname, "name": name[5:], "dur": round(w[1] - w[0], 2), "full": round(float(ts[-1] - ts[0]), 1),
                        "idle": round(float(np.mean(sp < 3)), 2), "frames": int((w[1] - w[0]) * 30)})
            n += 1
            if limit and n >= limit:
                break
        v = np.array([o["dur"] for o in out if o["group"] == gname])
        if len(v):
            summary.append((gname, len(v), v.sum() / 60, v.sum() * 30, np.median(v), np.percentile(v, 10), np.percentile(v, 90), v.max()))
    with open("tmp/durations.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n]\n")
    print(f"{'群':28s} {'件数':>5s} {'合計[分]':>8s} {'コマ数':>8s} {'中央値[秒]':>9s} {'p10':>6s} {'p90':>6s} {'最大':>6s}")
    for s in summary:
        print(f"{s[0]:28s} {s[1]:5d} {s[2]:8.1f} {s[3]:8.0f} {s[4]:9.1f} {s[5]:6.1f} {s[6]:6.1f} {s[7]:6.1f}")
    print("→ tmp/durations.json")


if __name__ == "__main__":
    main()
