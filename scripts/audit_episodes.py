#!/usr/bin/env python
"""
audit_episodes.py — 学習に入れるエピソードを、確認する (tissue_pickup/picking/audit.py)。データセットは、作らない。

    mise exec -- pixi run python scripts/audit_episodes.py            # 全群の件数と、外れた理由
    mise exec -- pixi run python scripts/audit_episodes.py --list     # 外れたエピソードの一覧も
"""

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import to_lerobot as t  # noqa: E402
from tissue_pickup import config  # noqa: E402
from tissue_pickup.picking import exclude  # noqa: E402

GROUPS = (
    ("実機のスクリプト", "episodes", "bean_*", "20261226_085000", True),
    ("人のデモ", "episodes", "tele_*", "", True),
    ("シミュレーター (固定)", "sim_episodes", "bean_*", "", True),
    ("シミュレーター (多様版)", "sim_episodes_div", "bean_*", "", True),
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    for name, root, pat, since, front in GROUPS:
        base = config.output_dir() / root
        if not base.exists():
            continue
        n_ok = n_ng = n_fail_flag = 0
        reasons = collections.Counter()
        bad = []
        for d in sorted(base.glob(pat)):
            if d.name.split("_", 1)[-1] < since:
                continue
            if exclude.is_excluded(d.name):
                continue
            e = t.load(d, front=front)
            if e is None:
                if (d / "meta.json").exists():
                    import json
                    if not json.loads((d / "meta.json").read_text()).get("success"):
                        n_fail_flag += 1
                continue
            if not e["meta"].get("success"):
                n_fail_flag += 1
                continue
            g = e["meta"].get("goal_xy")
            tgt = tuple(g) if g else t.grasp_target(e)
            if tgt is None:
                n_ng += 1
                reasons["目標の豆が、決まらない"] += 1
                bad.append((d.name, ["目標の豆が、決まらない"]))
                continue
            e["target"] = tgt
            t.grasp_target(e)
            w = t.grasp_window(e)
            if w is None:
                n_ng += 1
                reasons["切り出せない"] += 1
                bad.append((d.name, ["切り出せない"]))
                continue
            r = t.audit_episode(e, w, front)
            if r:
                n_ng += 1
                for x in r:
                    reasons[x.split(" (")[0]] += 1
                bad.append((d.name, r))
            else:
                n_ok += 1
        print(f"\n■ {name}: 合格 {n_ok} 件 / 外れ {n_ng} 件 (記録の成功ラベルが失敗のものは、数えない: {n_fail_flag} 件)")
        for k, v in reasons.most_common():
            print(f"    {v:4d} 件: {k}")
        if args.list:
            for n, r in bad[:60]:
                print("    ", n, " / ".join(r))


if __name__ == "__main__":
    main()
