#!/usr/bin/env python
"""
real_collect_loop.py — 実機で、pick_beans --record を、止まる条件になるまで、繰り返す (人が、見ていなくても、続ける)。腕が動く。

    mise exec -- pixi run python scripts/real_collect_loop.py --target 100

止まる条件: (1) バッテリー電圧が、基準 (config の arm.battery_stop_v) に届いて、pick_beans が、動かす前に止まった
            (2) 成功 (前面カメラあり) が、--target 件に届いた
            (3) 候補の豆が、1 つも、見つからず、試行 0 回で終わった (皿に、豆がない)
            (4) 繰り返しが --max-runs 回に届いた
Ctrl-C で、止められる。1 回の実行ごとに、試した豆の記録は、リセットされるので、掴めなかった豆に、もう一度、挑戦する。
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

from tissue_pickup import config

SINCE = "20261226_085000"


def count_success() -> int:
    n = 0
    for d in glob.glob(str(config.output_dir() / "episodes" / "bean_*")):
        if os.path.basename(d).split("bean_")[-1] < SINCE:
            continue
        try:
            m = json.loads(open(d + "/meta.json").read())
        except (OSError, ValueError):
            continue
        if m.get("success") and (m.get("pi_counts", {}).get("d435") or {}).get("frames", 0) > 30:
            n += 1
    return n


def wait_for_other_runs() -> None:
    while subprocess.run(["pgrep", "-f", "scripts/pick_beans.py --allow-motion"], capture_output=True).returncode == 0:
        time.sleep(5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("-n", type=int, default=40, help="1 回の実行で試す回数の上限")
    ap.add_argument("--max-runs", type=int, default=20)
    args = ap.parse_args()
    wait_for_other_runs()                      # すでに動いている収集が、あれば、終わるのを待つ
    for run in range(1, args.max_runs + 1):
        ok0 = count_success()
        if ok0 >= args.target:
            print(f"✅ 目標に届きました: 成功 {ok0} 件", flush=True)
            return
        log = config.output_dir().parent / "tmp" / f"real_loop_{time.strftime('%H%M%S')}.log"
        log.parent.mkdir(exist_ok=True)
        print(f"[{time.strftime('%H:%M:%S')}] 実行 {run}: いま成功 {ok0} 件 → {log.name}", flush=True)
        with log.open("w") as f:
            subprocess.run([sys.executable, "scripts/pick_beans.py", "--allow-motion", "-n", str(args.n), "--record"], stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text()
        m = re.findall(r"結果: (\d+) / (\d+) 粒", text)
        ok_run, tried = (int(m[-1][0]), int(m[-1][1])) if m else (0, 0)
        print(f"[{time.strftime('%H:%M:%S')}] 実行 {run} が終わりました: この回の成功 {ok_run} / 試行 {tried} → 合計 成功 {count_success()} 件", flush=True)
        if "バッテリー電圧が低下しています" in text:
            print("⏹ バッテリー電圧が基準に届いたので、止めます (充電か交換が要ります)", flush=True)
            return
        if tried == 0:
            print("⏹ 試行 0 回で終わったので、止めます (候補の豆が、ありません。皿に豆を足してください)", flush=True)
            return
    print("⏹ 繰り返しの上限に届きました", flush=True)


if __name__ == "__main__":
    main()
