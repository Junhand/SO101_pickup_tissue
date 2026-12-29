#!/usr/bin/env python
"""
sim_diversity.py — シミュレーターのデータ (output/sim_episodes) の多様性を、数値で見る。実機のデータ (人のデモ) と比べる。

    mise exec -- pixi run python scripts/sim_diversity.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import to_lerobot as t  # noqa: E402
from tissue_pickup import config  # noqa: E402
from tissue_pickup.robot import kinematics as kin  # noqa: E402


def load_group(root: Path, pattern: str, since: str = "", limit: int = 60):
    eps = []
    for d in sorted(root.glob(pattern)):
        if d.name.split("_", 1)[-1] < since:
            continue
        e = t.load(d, front=False)
        if e is None or not e["meta"].get("success"):
            continue
        g = e["meta"].get("goal_xy")
        tgt = tuple(g) if g else t.grasp_target(e)
        if tgt is None:
            continue
        e["target"] = tgt
        t.grasp_target(e)
        e["window"] = t.grasp_window(e)
        if e["window"]:
            eps.append(e)
    step = max(len(eps) // limit, 1)
    return eps[::step][:limit]


def tip_xy_z(e, tt):
    i = min(int(np.searchsorted(e["t_state"], tt)), len(e["t_state"]) - 1)
    p = kin.pose_of(dict(zip(kin.ARM_JOINTS, e["state"][i][:5])))
    return p["x"], p["y"], p["z"]


def summarize(name: str, eps: list) -> dict:
    tg = np.array([e["target"] for e in eps])
    dur = np.array([e["window"][1] - e["window"][0] for e in eps])
    off = np.array([1000 * np.hypot(tip_xy_z(e, e["window"][0])[0] - e["target"][0], tip_xy_z(e, e["window"][0])[1] - e["target"][1]) for e in eps])
    free = np.array([e["meta"].get("free", np.nan) for e in eps], float)
    # 掴む部分の関節の軌跡 (時間を 0〜1 にそろえる): エピソード間のばらつき
    n = 30
    traj = np.stack([np.stack([np.interp(np.linspace(*e["window"], n), e["t_state"], e["state"][:, j]) for j in range(6)], 1) for e in eps])
    # 目標の豆に対する、手先の相対位置の軌跡 (掴む動作そのものの形): 豆を原点にした x, y, z
    rel = np.stack([np.array([np.subtract(tip_xy_z(e, tt)[:2], e["target"]).tolist() + [tip_xy_z(e, tt)[2]] for tt in np.linspace(*e["window"], n)]) for e in eps])
    print(f"\n■ {name}: {len(eps)} 件")
    print(f"  目標の豆の位置: x {tg[:, 0].mean():.3f} ± {tg[:, 0].std() * 1000:.0f} mm (範囲 {tg[:, 0].min():.3f}〜{tg[:, 0].max():.3f}) / y {tg[:, 1].mean():.3f} ± {tg[:, 1].std() * 1000:.0f} mm (範囲 {tg[:, 1].min():.3f}〜{tg[:, 1].max():.3f})")
    print(f"  掴む部分の長さ: 平均 {dur.mean():.1f} 秒 (標準偏差 {dur.std():.1f}、{dur.min():.1f}〜{dur.max():.1f})")
    print(f"  開始時の、手先と豆の水平距離: 平均 {off.mean():.0f} mm (標準偏差 {off.std():.0f}、{off.min():.0f}〜{off.max():.0f})")
    if not np.isnan(free).all():
        print(f"  豆の孤立度 (周りの豆までの距離 / 直径): 中央値 {np.nanmedian(free):.1f} (四分位 {np.nanpercentile(free, 25):.1f}〜{np.nanpercentile(free, 75):.1f})")
    print(f"  関節の軌跡のばらつき (時間をそろえた標準偏差の平均 [度]): " + " ".join(f"{j} {traj[:, :, i].std(axis=0).mean():.1f}" for i, j in enumerate(["pan", "lift", "elbow", "wflex", "roll", "grip"])))
    print(f"  豆を原点にした手先の軌跡のばらつき [mm]: x {1000 * rel[:, :, 0].std(axis=0).mean():.1f} / y {1000 * rel[:, :, 1].std(axis=0).mean():.1f} / z {1000 * rel[:, :, 2].std(axis=0).mean():.1f}")
    return {"target": tg}


def main() -> None:
    sim = load_group(config.output_dir() / "sim_episodes", "bean_*")
    human = load_group(config.output_dir() / "episodes", "tele_*")
    robot = load_group(config.output_dir() / "episodes", "bean_*", "20261226_085000")
    for name, eps in (("シミュレーター", sim), ("人のデモ (実機)", human), ("実機のスクリプト", robot)):
        if eps:
            summarize(name, eps)
    print("\n■ シミュレーターで、エピソードごとに変わるもの / 変わらないもの")
    n_bean = []
    meta = [json.loads(p.read_text()) for p in (config.output_dir() / "sim_episodes").glob("*/meta.json")]
    print(f"  メタ情報: 成功 {sum(m.get('success', False) for m in meta)} / 全 {len(meta)} 件")


if __name__ == "__main__":
    main()
