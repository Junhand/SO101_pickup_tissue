#!/usr/bin/env python
"""
view_episode.py — 記録したエピソード (output/episodes/<名前>) を確認する。手首カメラと前面カメラを、同じ時刻で並べる。
各コマに、経過時間、いまの区間、グリッパーの位置と電流、肩・肘の電流を重ねる。

    python scripts/view_episode.py output/episodes/bean_20261226_010007 --mp4            # 動画 (30fps) を、同じフォルダに書く
    python scripts/view_episode.py output/episodes/bean_20261226_010007 --sheet 12        # 12 コマの一覧画像
    python scripts/view_episode.py <dir> --sheet 12 --from-phase refine                   # 指定した区間の中だけ
"""

import argparse
import csv
import json
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np


def load(d: Path) -> dict:
    ep = {"meta": json.loads((d / "meta.json").read_text())}
    ep["events"] = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l]
    ep["state"] = [json.loads(l) for l in (d / "state.jsonl").read_text().splitlines() if l]
    for c in ("gemini", "d435"):
        rows = list(csv.DictReader((d / c / "index.csv").open()))
        ep[c] = [(float(r["time"]), d / c / f"{int(r['seq']):07d}.jpg") for r in rows]
    ep["state_t"] = [s["t"] for s in ep["state"]]
    return ep


def phase_at(events: list, t: float) -> str:
    cur = []
    for e in events:
        if e["t"] > t:
            break
        n = e["name"]
        if n.endswith("_start"):
            cur.append(n[:-6])
        elif n.endswith("_end") and n[:-4] in cur:
            cur.remove(n[:-4])
    cur = [c for c in cur if c != "grasp_total"] or cur
    return cur[-1] if cur else "-"


def nearest(times: list, t: float) -> int:
    i = bisect_right(times, t) - 1
    return max(0, min(i, len(times) - 1))


def compose(ep: dict, k: int) -> np.ndarray:
    t0 = ep["meta"]["start"]
    t, path = ep["gemini"][k]
    a = cv2.imread(str(path))
    j = nearest([x[0] for x in ep["d435"]], t)
    b = cv2.imread(str(ep["d435"][j][1]))
    s = ep["state"][nearest(ep["state_t"], t)]
    img = np.hstack([a, b])
    cur, load = s.get("current") or {}, s.get("load") or {}
    lines = [f"t={t - t0:5.2f}s  {phase_at(ep['events'], t)}",
             f"gripper {s['pos']['gripper']:5.1f}  cur {cur.get('gripper', '-'):>3}  load {load.get('gripper', '-'):>4}",
             f"lift cur {cur.get('shoulder_lift', '-'):>3}  elbow cur {cur.get('elbow_flex', '-'):>3}"]
    for i, text in enumerate(lines):
        cv2.putText(img, text, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, text, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--mp4", action="store_true")
    ap.add_argument("--sheet", type=int, default=0, help="一覧画像のコマ数")
    ap.add_argument("--from-phase", help="この区間の中だけを使う")
    ap.add_argument("--last", type=float, help="選んだコマの、最後の何秒かだけ")
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    d = Path(args.dir)
    ep = load(d)
    idx = list(range(len(ep["gemini"])))
    if args.from_phase:
        ts = [e["t"] for e in ep["events"] if e["name"] in (args.from_phase + "_start", args.from_phase + "_end")]
        if len(ts) >= 2:
            idx = [k for k in idx if ts[0] <= ep["gemini"][k][0] <= ts[-1]]
    if args.last and idx:
        t_end = ep["gemini"][idx[-1]][0]
        idx = [k for k in idx if ep["gemini"][k][0] >= t_end - args.last]
    m = ep["meta"]
    print(f"{d.name}: 成功={m['success']} 理由={m.get('reason')} 長さ={m['end'] - m['start']:.1f}s コマ={len(idx)}")
    if args.mp4:
        out = d / "view.mp4"
        w = None
        for k in idx:
            f = cv2.resize(compose(ep, k), None, fx=args.scale, fy=args.scale)
            if w is None:
                w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (f.shape[1], f.shape[0]))
            w.write(f)
        w.release()
        print("動画:", out)
    if args.sheet:
        pick = [idx[round(i * (len(idx) - 1) / max(args.sheet - 1, 1))] for i in range(args.sheet)]
        frames = [cv2.resize(compose(ep, k), None, fx=args.scale, fy=args.scale) for k in pick]
        cols = 2
        rows = [np.hstack(frames[i:i + cols] + [np.zeros_like(frames[0])] * (cols - len(frames[i:i + cols]))) for i in range(0, len(frames), cols)]
        out = d / "sheet.jpg"
        cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("一覧:", out)


if __name__ == "__main__":
    main()
