#!/usr/bin/env python
"""
audit_real_data.py — 実機のスクリプトの記録 (output/episodes/bean_*) を、全件、確認する (読み取りだけ)。

    mise exec -- pixi run python scripts/audit_real_data.py

エピソードごとに: 画像の枚数と欠け / 時刻の途切れ / Mac の指令と Pi の状態の時刻のずれ / 掴んだ判定と、掴んでいた間の、グリッパーの値 / 画像の明るさ。
結果は tmp/audit_real.csv。掴んだ瞬間の画像の一覧は tmp/audit_real_sheet_N.png、前面カメラの一覧は tmp/audit_real_front.png。
"""

import csv
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import to_lerobot as t  # noqa: E402
from tissue_pickup import config
from tissue_pickup.picking import exclude  # noqa: E402
from tissue_pickup.picking.audit import audit_hold  # noqa: E402
from tissue_pickup.robot import arm as arm_control  # noqa: E402
from tissue_pickup.robot import kinematics as kin  # noqa: E402

SINCE = "20261226_085000"
cfg = arm_control.ArmConfig.load()


def best_lag(e) -> tuple[float, float]:
    """指令 (Mac の時計) に対する、状態 (Pi の時計) の遅れ [秒] と、その時の、関節の RMS [度]。腕の 5 関節。"""
    ts, S = e["t_state"], e["state"][:, :5]
    ta, A = e["t_act"], e["act"][:, :5]
    lo, hi = max(ts[0], ta[0]) + 1.0, min(ts[-1], ta[-1]) - 1.0
    if hi - lo < 3:
        return float("nan"), float("nan")
    t_grid = np.arange(lo, hi, 0.05)
    best = (None, 1e9)
    for lag in np.arange(-3.0, 3.01, 0.05):
        a = np.stack([np.interp(t_grid - lag, ta, A[:, j]) for j in range(5)], 1)
        s = np.stack([np.interp(t_grid, ts, S[:, j]) for j in range(5)], 1)
        rms = float(np.sqrt(np.mean((a - s) ** 2)))
        if rms < best[1]:
            best = (float(lag), rms)
    return best


def gaps(tt: np.ndarray) -> tuple[float, float]:
    d = np.diff(tt)
    return float(np.max(d)) if len(d) else float("nan"), float(1 / np.mean(d)) if len(d) and np.mean(d) > 0 else float("nan")


def main() -> None:
    rows, tiles, fronts = [], [], []
    n_all = n_fail = 0
    for d in sorted(glob.glob(str(config.output_dir() / "episodes" / "bean_*"))):
        name = os.path.basename(d)
        if name.split("bean_")[-1] < SINCE:
            continue
        if exclude.is_excluded(name):
            continue
        n_all += 1
        try:
            meta = json.loads(Path(d, "meta.json").read_text())
        except (OSError, ValueError):
            continue
        if not meta.get("success"):
            n_fail += 1
            continue
        r = {"episode": name, "problems": []}
        e = t.load(Path(d), front=True)
        if e is None:
            r["problems"].append("読み込めない (画像・状態・指令のどれかが、少ない/ない)")
            rows.append(r)
            continue
        # 画像: 枚数、欠け、途切れ
        for cam, key in (("gemini", "wrist"), ("d435", "front")):
            tt, ss = e[key]
            miss = sum(1 for s in ss if not Path(d, cam, f"{s:07d}.jpg").exists())
            gmax, fps = gaps(tt)
            r[f"{cam}_n"], r[f"{cam}_欠け"], r[f"{cam}_最大の途切れ"], r[f"{cam}_fps"] = len(ss), miss, round(gmax, 3), round(fps, 1)
            if miss:
                r["problems"].append(f"{cam} の画像の欠け {miss} 枚")
            if gmax > 0.25:
                r["problems"].append(f"{cam} の途切れ {gmax:.2f} 秒")
            if fps < 20:
                r["problems"].append(f"{cam} の fps が低い ({fps:.0f})")
        gs, fs = gaps(e["t_state"])
        r["state_最大の途切れ"] = round(gs, 3)
        if gs > 0.25:
            r["problems"].append(f"状態の途切れ {gs:.2f} 秒")
        # 時計のずれ
        lag, rms = best_lag(e)
        r["遅れ_s"], r["指令と状態の差_度"] = round(lag, 2), round(rms, 2)
        if not (0.05 <= lag <= 0.40):
            r["problems"].append(f"指令と状態の時刻のずれが、おかしい ({lag:+.2f} 秒。通常 0.16〜0.20)")
        # 画像の時刻が、状態と、重なっているか
        for key in ("wrist", "front"):
            if e[key][0][0] > e["t_state"][-1] or e[key][0][-1] < e["t_state"][0]:
                r["problems"].append(f"{key} の画像の時刻が、状態と、重ならない (Pi の時計のずれ?)")
        # 掴んだか
        tgt = t.grasp_target(e)
        if tgt is None:
            r["problems"].append("閉じた瞬間が、見つからない")
            rows.append(r)
            continue
        e["target"] = tgt
        w = t.grasp_window(e)
        z = np.array([kin.pose_of(dict(zip(kin.ARM_JOINTS, q[:5])))["z"] for q in e["state"]])
        a = audit_hold(cfg, e["t_state"], e["state"][:, 5], z)
        r["掴んだ時間_s"], r["グリッパー最小"], r["グリッパー最大"] = (round(a["hold_s"], 1) if a["hold_s"] else None), (round(a["gmin"], 2) if a["gmin"] else None), (round(a["gmax"], 1) if a["gmax"] else None)
        r["problems"] += a["reasons"]
        if w is None:
            r["problems"].append("掴む部分を、切り出せない")
        # 画像の明るさ (手首、前面): 中ほどの 1 枚
        for cam, key in (("gemini", "wrist"), ("d435", "front")):
            tt, ss = e[key]
            im = cv2.imread(str(Path(d, cam, f"{ss[len(ss) // 2]:07d}.jpg")))
            r[f"{cam}_明るさ"] = round(float(im.mean()), 0) if im is not None else None
            if cam == "d435" and im is not None:
                fronts.append((name, cv2.resize(im, (213, 160))))
        # 掴んだ瞬間の画像 (判定の少し前と、後)
        if w is not None:
            tw, sw = e["wrist"]
            pair = []
            for dt in (-0.6, 0.5):
                i = int(np.searchsorted(tw, w[1] + dt))
                im = cv2.imread(str(Path(d, "gemini", f"{sw[min(i, len(sw) - 1)]:07d}.jpg")))
                pair.append(cv2.resize(im[70:190, 300:420], (240, 240), interpolation=cv2.INTER_CUBIC))
            tile = np.hstack(pair)
            cv2.putText(tile, name[5:], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(tile)
        r["ok"] = not r["problems"]
        rows.append(r)
    # 出力
    out = Path("tmp")
    out.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r if k != "problems"}, key=lambda k: (k != "episode", k))
    with (out / "audit_real.csv").open("w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=keys + ["problems"])
        w_.writeheader()
        for r in rows:
            w_.writerow({**r, "problems": " / ".join(r["problems"])})
    per = 12
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        while len(chunk) % 3:
            chunk.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"audit_real_sheet_{k // per + 1}.png"), np.vstack([np.hstack(chunk[i:i + 3]) for i in range(0, len(chunk), 3)]))
    while len(fronts) % 8:
        fronts.append(("", np.zeros((160, 213, 3), np.uint8)))
    cells = []
    for n, im in fronts:
        im = im.copy()
        cv2.putText(im, n[5:] if n else "", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        cells.append(im)
    cv2.imwrite(str(out / "audit_real_front.png"), np.vstack([np.hstack(cells[i:i + 8]) for i in range(0, len(cells), 8)]))
    # 集計
    bad = [r for r in rows if r["problems"]]
    print(f"実機のスクリプト (12/26 08:50 以降): 全 {n_all} 件 / 成功 {len(rows)} 件 / 失敗 {n_fail} 件")
    print(f"成功のうち、問題なし: {len(rows) - len(bad)} 件 / 問題あり: {len(bad)} 件")
    for r in bad:
        print("  ❌", r["episode"], " / ".join(r["problems"]))
    ok = [r for r in rows if "遅れ_s" in r]
    print(f"指令と状態の遅れ [秒]: 中央値 {np.median([r['遅れ_s'] for r in ok]):.2f} / 範囲 {min(r['遅れ_s'] for r in ok):.2f}〜{max(r['遅れ_s'] for r in ok):.2f}")
    g = [r["グリッパー最小"] for r in rows if r.get("グリッパー最小")]
    print(f"掴んでいる間のグリッパー最小: 中央値 {np.median(g):.2f} / 範囲 {min(g):.2f}〜{max(g):.2f} (空で閉じると 2.0〜2.1)")
    for cam in ("gemini", "d435"):
        b = [r[f"{cam}_明るさ"] for r in rows if r.get(f"{cam}_明るさ")]
        print(f"{cam} の明るさ: 中央値 {np.median(b):.0f} / 範囲 {min(b):.0f}〜{max(b):.0f}")
    print(f"一覧: tmp/audit_real_sheet_*.png ({len(tiles)} 枚)、前面カメラ tmp/audit_real_front.png、表 tmp/audit_real.csv")


if __name__ == "__main__":
    main()
