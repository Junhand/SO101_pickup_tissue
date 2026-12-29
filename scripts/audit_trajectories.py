#!/usr/bin/env python
"""
audit_trajectories.py — 実機のスクリプトのデータ (成功) の、軌跡が、おかしくないかを、確認する (読み取りだけ)。

    mise exec -- pixi run python scripts/audit_trajectories.py

掴む部分 (豆の上にきてから、掴んだ判定まで) について: 関節の跳び / 指令と状態の差 / グリッパーを、何回閉じたか / 手先の最低と最高の高さ /
豆から、どれだけ離れたか / 止まっている時間の割合 / 長さ / 全体の、典型的な軌跡との違い。結果は tmp/audit_traj.csv、図は tmp/audit_traj.png。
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
from tissue_pickup.robot import arm as arm_control  # noqa: E402
from tissue_pickup.robot import kinematics as kin  # noqa: E402

SINCE = "20261226_085000"
cfg = arm_control.ArmConfig.load()
N = 40


def main() -> None:
    rows, rel, traj_store = [], [], []
    for d in sorted(glob.glob(str(config.output_dir() / "episodes" / "bean_*"))):
        name = os.path.basename(d)
        if name.split("bean_")[-1] < SINCE:
            continue
        if exclude.is_excluded(name):
            continue
        try:
            if not json.loads(Path(d, "meta.json").read_text()).get("success"):
                continue
        except (OSError, ValueError):
            continue
        e = t.load(Path(d), front=False)
        if e is None:
            continue
        tgt = t.grasp_target(e)
        if tgt is None:
            continue
        e["target"] = tgt
        w = t.grasp_window(e)
        if w is None:
            continue
        ts, S = e["t_state"], e["state"]
        sel = (ts >= w[0]) & (ts <= w[1])
        if sel.sum() < 20:
            continue
        tt, SS = ts[sel], S[sel]
        tip = np.array([[p["x"], p["y"], p["z"]] for p in (kin.pose_of(dict(zip(kin.ARM_JOINTS, q[:5]))) for q in SS)])
        dist = np.hypot(tip[:, 0] - tgt[0], tip[:, 1] - tgt[1]) * 1000
        speed = np.linalg.norm(np.diff(tip, axis=0), axis=1) / np.maximum(np.diff(tt), 1e-3) * 1000       # mm/s
        jump = np.max(np.abs(np.diff(SS[:, :5], axis=0))) if len(SS) > 1 else 0
        a = e["t_act"]
        ia = (a >= w[0]) & (a <= w[1])
        A = e["act"][ia]
        # 指令と状態の差 (遅れ 0.2 秒を、考慮して、状態を、指令に合わせる)
        sa = np.stack([np.interp(a[ia] + 0.2, ts, S[:, j]) for j in range(5)], 1)
        err = float(np.max(np.abs(A[:, :5] - sa))) if len(A) else 0.0
        # グリッパー: 閉じる (下向きに 10 を横切る) 回数、開く回数
        g = A[:, 5]
        closes = int(np.sum((g[:-1] >= 10) & (g[1:] < 10)))
        opens = int(np.sum((g[:-1] < 10) & (g[1:] >= 10)))
        path = float(np.sum(np.linalg.norm(np.diff(tip, axis=0), axis=1)) * 1000)
        net = float(np.linalg.norm(tip[-1] - tip[0]) * 1000)
        # 豆を原点にした、手先の軌跡を、時間 0〜1 にそろえる
        u = np.linspace(0, 1, N)
        tn = (tt - tt[0]) / max(tt[-1] - tt[0], 1e-6)
        r = np.stack([np.interp(u, tn, tip[:, 0] - tgt[0]), np.interp(u, tn, tip[:, 1] - tgt[1]), np.interp(u, tn, tip[:, 2])], 1) * 1000
        rel.append((name, r))
        stride = max(len(tip) // 120, 1)
        traj_store.append((tgt, tip[::stride], (tt - tt[0])[::stride]))
        rows.append({"episode": name, "長さ_s": round(w[1] - w[0], 1), "手先の経路_mm": round(path), "正味の移動_mm": round(net), "最大の関節の跳び_度": round(float(jump), 1),
                     "指令と状態の最大の差_度": round(err, 1), "閉じた回数": closes, "開いた回数": opens, "手先の最低_z_m": round(float(tip[:, 2].min()), 3),
                     "手先の最高_z_m": round(float(tip[:, 2].max()), 3), "豆からの最大の離れ_mm": round(float(dist.max())), "開始時の離れ_mm": round(float(dist[0])),
                     "止まっている割合": round(float(np.mean(speed < 3)), 2), "problems": []})
    # ---- 典型的な軌跡との違い
    R = np.stack([r for _, r in rel])
    med = np.median(R, axis=0)
    dev = np.sqrt(np.mean((R - med) ** 2, axis=(1, 2)))
    mad = np.median(np.abs(dev - np.median(dev)))
    for row, dv in zip(rows, dev):
        row["典型との違い_mm"] = round(float(dv), 1)
    L = np.array([r["長さ_s"] for r in rows])
    # ---- 判定: 台本の通常の動き (位置合わせで小さく動き、画像を待つ) を、異常にしない。全体の分布から、大きく外れるものだけ (中央値 ± 4 MAD)。
    def out(key, hi=True):
        v = np.array([r[key] for r in rows], float)
        med, mad = np.median(v), max(np.median(np.abs(v - np.median(v))), 1e-6)
        z = (v - med) / (1.4826 * mad)
        return z, med
    zs = {k: out(k) for k in ("長さ_s", "手先の経路_mm", "豆からの最大の離れ_mm", "指令と状態の最大の差_度", "最大の関節の跳び_度", "止まっている割合")}
    zdev = (dev - np.median(dev)) / (1.4826 * max(mad, 1.0))
    for i, (row, dv) in enumerate(zip(rows, dev)):
        p = row["problems"]
        for k, label in (("長さ_s", "長い"), ("手先の経路_mm", "経路が長い"), ("豆からの最大の離れ_mm", "豆から、大きく離れた"), ("指令と状態の最大の差_度", "指令と状態の差が、大きい"),
                         ("最大の関節の跳び_度", "関節が、跳ぶ"), ("止まっている割合", "止まっている割合が、高い")):
            z, med = zs[k]
            if z[i] > 4.0:
                p.append(f"{label} ({row[k]}。中央値 {med:.1f}、外れ度 {z[i]:.1f})")
        if zdev[i] > 4.0:
            p.append(f"典型の軌跡と、大きく違う ({dv:.0f} mm。中央値 {np.median(dev):.0f}、外れ度 {zdev[i]:.1f})")
        if row["閉じた回数"] != 1:
            p.append(f"グリッパーを {row['閉じた回数']} 回、閉じた (掴み直し?)")
        if row["最大の関節の跳び_度"] > 8:
            p.append(f"関節が、1 コマで {row['最大の関節の跳び_度']}° 跳ぶ")
        if row["手先の最低_z_m"] < cfg.z_min + 0.002:
            p.append(f"手先が、床の下限に近い (z={row['手先の最低_z_m']})")
    # 3 次元の可視化用に、軌道を書き出す (土台座標の手先の軌跡 + 豆の位置)
    with open("tmp/traj3d_data.json", "w") as f:
        json.dump([{"name": r["episode"][5:], "dur": r["長さ_s"], "problems": r["problems"], "target": [round(float(x), 4) for x in tg], "tip": [[round(float(v), 4) for v in pt] for pt in tp],
                    "t": [round(float(v), 3) for v in tn]} for r, (tg, tp, tn) in zip(rows, traj_store)], f, ensure_ascii=False)
    # ---- 出力
    keys = [k for k in rows[0] if k != "problems"]
    with open("tmp/audit_traj.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=keys + ["problems"])
        w_.writeheader()
        for r in rows:
            w_.writerow({**r, "problems": " / ".join(r["problems"])})
    bad = [r for r in rows if r["problems"]]
    print(f"掴む部分の軌跡を確認: {len(rows)} 件 / 問題の疑い: {len(bad)} 件\n")
    for r in bad:
        print(f"  ⚠ {r['episode'][5:]}: " + " / ".join(r["problems"]))
    print(f"\n■ 全体の傾向 (中央値 [範囲])")
    for k in ("長さ_s", "手先の経路_mm", "最大の関節の跳び_度", "指令と状態の最大の差_度", "豆からの最大の離れ_mm", "止まっている割合", "典型との違い_mm"):
        v = np.array([r[k] for r in rows], float)
        print(f"  {k}: {np.median(v):.1f} [{v.min():.1f}〜{v.max():.1f}]")
    print(f"  閉じた回数: {dict(zip(*np.unique([r['閉じた回数'] for r in rows], return_counts=True)))}")
    # ---- 図: 豆を原点にした、手先の軌跡 (上から見た図、高さ-時間)
    W, H = 1100, 420
    img = np.full((H, W, 3), 255, np.uint8)
    flagged = {r["episode"] for r in bad}
    def Pxy(x, y):
        return int(170 - y * 3.0), int(210 - x * 3.0)      # 横: 左 (+y) が、左。縦: 奥 (+x) が、上。1 mm = 3 画素
    cv2.rectangle(img, (0, 0), (340, H), (245, 245, 245), -1)
    cv2.putText(img, "top view: tip relative to bean (mm). up=far, left=+y", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.circle(img, Pxy(0, 0), 4, (0, 0, 0), -1)
    cv2.putText(img, "z(t): tip height (m) vs normalized time", (360, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.line(img, (360, 380), (1080, 380), (200, 200, 200), 1)
    for name, r in rel:
        col = (0, 0, 220) if name in flagged else (160, 160, 160)
        th = 2 if name in flagged else 1
        pts = np.array([Pxy(x, y) for x, y, _ in r], np.int32)
        cv2.polylines(img, [pts], False, col, th, cv2.LINE_AA)
        zz = np.array([(360 + int(i / (N - 1) * 720), int(380 - (z + 0.04) * 3200)) for i, (_, _, z) in enumerate(r / 1000 * 1000 if False else r)], np.int32)
        zz = np.array([(360 + int(i / (N - 1) * 720), int(380 - (z / 1000 + 0.04) * 3200)) for i, (_, _, z) in enumerate(r)], np.int32)
        cv2.polylines(img, [zz], False, col, th, cv2.LINE_AA)
    cv2.imwrite("tmp/audit_traj.png", img)
    print("\n図: tmp/audit_traj.png (赤 = 疑いあり)、表: tmp/audit_traj.csv")


if __name__ == "__main__":
    main()
