#!/usr/bin/env python
"""
sim_collect.py — シミュレーターで、豆を掴むエピソードを、成功が目標の数になるまで、並列に集める。

    mise exec -- pixi run python scripts/sim_collect.py --target 150 --workers 4

各ワーカーが、`SO101_SIM=1 scripts/pick_beans.py --record` を、繰り返し動かす (1 回ごとに、豆の山は、ランダムに作り直される)。
成功したエピソードだけ、画像つきで、output/sim_episodes/ に残る (失敗は、メタ情報だけ)。目標に届いたら、止まる。
画像の描画に、macOS の描画の接続が要るので、サンドボックスの外で動かす。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tissue_pickup import config

ROOT = config.output_dir() / "sim_episodes"


def counts() -> tuple[int, int]:
    ok = fail = 0
    for m in ROOT.glob("*/meta.json"):
        try:
            if json.loads(m.read_text()).get("success"):
                ok += 1
            else:
                fail += 1
        except (OSError, ValueError):
            pass
    return ok, fail


def worker(i: int, args) -> None:
    log = Path("tmp") / f"sim_collect_{i}.log"
    log.parent.mkdir(exist_ok=True)
    env = {**os.environ, "SO101_SIM": "1"}
    with log.open("a") as f:
        while counts()[0] < args.target and time.time() < args.deadline:
            subprocess.run([sys.executable, "scripts/pick_beans.py", "--allow-motion", "-n", str(args.n), "--record"],
                           env=env, stdout=f, stderr=subprocess.STDOUT)
            ok, fail = counts()
            print(f"[{time.strftime('%H:%M:%S')}] ワーカー {i}: 成功 {ok} / 失敗 {fail}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=150, help="成功エピソードの目標数 (いまの数も含む)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("-n", type=int, default=12, help="1 回の山で試す回数")
    ap.add_argument("--max-hours", type=float, default=4.0)
    args = ap.parse_args()
    args.deadline = time.time() + args.max_hours * 3600
    print(f"目標: 成功 {args.target} 件 (いま {counts()[0]} 件) / ワーカー {args.workers}")
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda i: worker(i, args), range(args.workers)))
    ok, fail = counts()
    print(f"完了: 成功 {ok} / 失敗 {fail}")


if __name__ == "__main__":
    main()
