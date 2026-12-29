#!/usr/bin/env python
"""
to_lerobot.py — 記録したエピソード (output/episodes/*) を、LeRobot のデータセット形式 (v3) に変換する。ACT などの学習に使う。

    python scripts/to_lerobot.py                                   # 人のデモ (成功のみ) → data/lerobot/soybean_human
    python scripts/to_lerobot.py --operator all --include-failures # 全部
    python scripts/to_lerobot.py --fps 15                          # 15Hz に間引く (記録は 30Hz)

各エピソードを、画像の時刻に合わせて、一定の間隔 (--fps) の列にそろえる。
    observation.state          関節の実測 (度) 6 次元: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
    action                     関節への指令 (度) 6 次元 (人: リーダーアーム / ロボット: スクリプトの指令)
    observation.images.wrist   手首カメラ (Gemini)  640x480
    observation.images.front   前面カメラ (D435)    640x480
    effort.current / effort.load   サーボの電流・負荷 (生の値)。observation. で始めないので、ACT の入力には入らない (必要なら後で使う)
そろえ方: 各時刻で、画像は「その時刻以前の最新のフレーム」、状態と指令は、時刻の前後の線形補間。
データセットの中身の補足 (元のエピソード名、人かロボットか、成否) は、<出力>/meta/source_episodes.json に書く。
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.picking import exclude

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TASK = "Pick up one soybean with tweezers and place it on the right plate"


def read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l]


def read_index(p: Path) -> tuple[np.ndarray, list[int]]:
    rows = list(csv.DictReader(p.open()))
    return np.array([float(r["time"]) for r in rows]), [int(r["seq"]) for r in rows]


def load(d: Path, front: bool = True) -> dict | None:
    try:
        meta = json.loads((d / "meta.json").read_text())
        st = read_jsonl(d / "state.jsonl")
        ac = read_jsonl(d / "actions.jsonl")
        tw, sw = read_index(d / "gemini" / "index.csv")
        tf, sf = read_index(d / "d435" / "index.csv") if front else (np.array([]), [])
    except (OSError, ValueError, KeyError):
        return None
    if len(st) < 30 or len(ac) < 30 or len(tw) < 30 or (front and len(tf) < 30):
        return None
    return {"dir": d, "meta": meta, "t_state": np.array([r["t"] for r in st]),
            "state": np.array([[r["pos"][j] for j in JOINTS] for r in st]),
            "cur": np.array([[(r.get("current") or {}).get(j, 0) or 0 for j in JOINTS] for r in st], float),
            "load": np.array([[(r.get("load") or {}).get(j, 0) or 0 for j in JOINTS] for r in st], float),
            "t_act": np.array([r["t"] for r in ac]), "act": np.array([r["q"] + [r["grip"]] for r in ac]),
            "wrist": (tw, sw), "front": (tf, sf)}


def grasp_target(ep: dict) -> tuple[float, float] | None:
    """掴んだ豆の位置 (土台座標 x, y) = グリッパーを閉じた瞬間の、手先の位置。指令のグリッパーが、一度開いてから、最小値 + 2.5 を、初めて下回る時刻。"""
    from tissue_pickup.robot import kinematics as kin
    g = ep["act"][:, 5]
    opened = np.nonzero(g > g.min() + 5.0)[0]          # 閉じた状態で始まるデモがあるので、一度開いてから、初めて閉じた瞬間にする
    if len(opened) == 0:
        return None
    below = np.nonzero(g[opened[0]:] < g.min() + 2.5)[0]
    if len(below) == 0:
        return None
    t = ep["t_act"][opened[0] + below[0]]
    ep["close_t"] = float(t)
    q = interp(np.array([t]), ep["t_state"], ep["state"])[0]
    p = kin.pose_of(dict(zip(kin.ARM_JOINTS, q[:5])))
    return float(p["x"]), float(p["y"])


def audit_episode(e: dict, w: tuple, front: bool) -> list[str]:
    """学習に入れてよいかの確認 (tissue_pickup/picking/audit.py)。外れた理由の一覧 (空なら、合格)。"""
    from tissue_pickup.picking.audit import audit_hold
    from tissue_pickup.robot import arm as arm_control
    from tissue_pickup.robot import kinematics as kin
    cfg = arm_control.ArmConfig.load()
    z = np.array([kin.pose_of(dict(zip(kin.ARM_JOINTS, q[:5])))["z"] for q in e["state"]])
    a = audit_hold(cfg, e["t_state"], e["state"][:, 5], z)
    reasons = list(a["reasons"])
    if e["meta"].get("sim") and not e["meta"].get("goal_xy"):
        reasons.append("シミュレーター: 掴んだ豆の記録がない")
    # 画像の欠け: 切り出す区間の画像が、全部ある (欠けると、時間が飛ぶ)
    d = e["dir"]
    cams = [("gemini", e["wrist"])] + ([("d435", e["front"])] if front else [])
    for name, (tt, ss) in cams:
        i0, i1 = int(np.searchsorted(tt, w[0])), int(np.searchsorted(tt, w[1]))
        miss = sum(1 for k in range(i0, min(i1 + 1, len(ss))) if not (d / name / f"{ss[k]:07d}.jpg").exists())
        if miss or i1 - i0 < 10:
            reasons.append(f"{name} の画像が欠けている ({miss} 枚) / 少ない")
    return reasons


PRE_ROLL_S = 0.3        # 動き出しの前に残す時間
POST_ROLL_S = 0.3       # 掴んだ判定の後に残す時間
NEAR_XY, NEAR_Z = 0.03, 0.05      # 「豆の上にきた」: 手先が、目標の豆の水平 3cm 以内で、高さ 5cm 以下


def grasp_window(ep: dict) -> tuple[float, float] | None:
    """掴む部分 (豆の上にきてから、掴めたと判定されるまで) の、開始と終了の時刻。目標の豆 (ep["target"]) が要る。
    開始: 手先が、豆の上 (水平 3cm 以内、高さ 5cm 以下) に来た後の、最初の動き出し。終了: 掴んだ判定 (グリッパーの隙間 + 手先の上昇)。
    掴んだ判定が出ない記録 (人のデモの、隙間が小さいもの) は、グリッパーを閉じた瞬間の 1.5 秒後。"""
    from tissue_pickup.picking.grasp_detect import find_grasp_index
    from tissue_pickup.robot import arm as arm_control
    from tissue_pickup.robot import kinematics as kin
    cfg = arm_control.ArmConfig.load()
    t, S = ep["t_state"], ep["state"]
    tip = np.array([[p["x"], p["y"], p["z"]] for p in (kin.pose_of(dict(zip(kin.ARM_JOINTS, q[:5]))) for q in S)])
    tx, ty = ep["target"]
    near = np.nonzero((np.hypot(tip[:, 0] - tx, tip[:, 1] - ty) <= NEAR_XY) & (tip[:, 2] <= NEAR_Z))[0]
    if len(near) == 0:
        return None
    i0 = int(near[0])
    # 動き出し: 指令が、そのときの値から、1.5 度以上、動いた最初の時刻
    ta, A = ep["t_act"], ep["act"]
    a0 = interp(np.array([t[i0]]), ta, A)[0]
    moved = np.nonzero(np.max(np.abs(A[ta >= t[i0]] - a0)[:, :5], axis=1) > 1.5)[0]
    t_start = (ta[ta >= t[i0]][moved[0]] if len(moved) else t[i0]) - PRE_ROLL_S
    j = find_grasp_index(cfg, t[i0:], S[i0:, 5], tip[i0:, 2])
    if j is not None:
        t_end = t[i0 + j] + POST_ROLL_S
    else:
        c = ep.get("close_t")
        if c is None:
            return None
        t_end = c + 1.5
    return (float(t_start), float(t_end)) if t_end > t_start + 1.0 else None


def interp(t: np.ndarray, tt: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t, tt, v[:, i]) for i in range(v.shape[1])], axis=1)


def frames_of(ep: dict, fps: int, goal: bool = False, mark: bool = False, front: bool = True, window: tuple | None = None):
    """各コマ (時刻、画像 2 枚、状態、指令、電流、負荷)。範囲は、全データが揃う区間。"""
    ft = [ep["front"][0]] if front else []
    t0 = max(ep["wrist"][0][0], *(x[0] for x in ft), ep["t_state"][0], ep["t_act"][0])
    t1 = min(ep["wrist"][0][-1], *(x[-1] for x in ft), ep["t_state"][-1], ep["t_act"][-1])
    if window is not None:                         # 掴む部分だけ (grasp_window)
        t0, t1 = max(t0, window[0]), min(t1, window[1])
    n = max(int((t1 - t0) * fps), 0)
    t = t0 + np.arange(n) / fps
    iw = np.clip(np.searchsorted(ep["wrist"][0], t, side="right") - 1, 0, None)
    jf = np.clip(np.searchsorted(ep["front"][0], t, side="right") - 1, 0, None) if front else None
    state, act = interp(t, ep["t_state"], ep["state"]), interp(t, ep["t_act"], ep["act"])
    ni = np.clip(np.searchsorted(ep["t_state"], t), 0, len(ep["t_state"]) - 1)
    d = ep["dir"]
    if goal:
        from tissue_pickup.robot import kinematics as kin
        tx, ty = ep["target"]
    if mark:
        from tissue_pickup.picking import wrist_grasp as wg
        from tissue_pickup.vision import wrist_mark
        marker, zb = wrist_mark.WristMarker(), wg.bean_center_z()
    for k in range(n):
        w = cv2.imread(str(d / "gemini" / f"{ep['wrist'][1][iw[k]]:07d}.jpg"))
        f = cv2.imread(str(d / "d435" / f"{ep['front'][1][jf[k]]:07d}.jpg")) if front else True
        if w is None or f is None:
            continue
        extra = {}
        if goal:                                  # 目標の豆 − いまの手先 (土台座標の x, y。メートル)
            p = kin.pose_of(dict(zip(kin.ARM_JOINTS, state[k][:5])))
            extra["observation.environment_state"] = np.array([tx - p["x"], ty - p["y"]], np.float32)
        w_rgb = cv2.cvtColor(w, cv2.COLOR_BGR2RGB)
        if mark:                                   # 目標の豆に、印 (青い点) を描く。いまの関節の実測から、画素を計算する
            w_rgb = wrist_mark.draw_mark(w_rgb, marker, dict(zip(kin.ARM_JOINTS, state[k][:5])), (tx, ty), zb)
        if front:
            extra["observation.images.front"] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        yield {**extra, "observation.images.wrist": w_rgb,
               "observation.state": state[k].astype(np.float32), "action": act[k].astype(np.float32),
               "effort.current": ep["cur"][ni[k]].astype(np.float32), "effort.load": ep["load"][ni[k]].astype(np.float32),
               "task": TASK}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.output_dir() / "episodes"))
    ap.add_argument("--out", default=str(config.DATA / "lerobot" / "soybean_human"))
    ap.add_argument("--repo-id", default="local/soybean_pick")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--operator", choices=["human", "robot", "all"], default="human")
    ap.add_argument("--include-failures", action="store_true")
    ap.add_argument("--since", default="", help="この名前 (日時) 以降のエピソードだけ (例 20261226_085000)。ロボットの記録は、露出の固定後が揃っている")
    ap.add_argument("--goal", action="store_true", help="目標の豆の位置 (掴んだ豆 − いまの手先、x と y [m]) を、observation.environment_state として足す。ACT は、これも入力に使う")
    ap.add_argument("--mark", action="store_true", help="手首カメラの画像に、目標の豆の印 (青い点) を描く (--goal を含む)。画像から、どの豆かが分かる")
    ap.add_argument("--segment", choices=["all", "grasp"], default="all", help="grasp: 掴む部分だけ (豆の上にきてから、掴めたと判定されるまで) に切り出す。--mark か --goal が要る。掴んだ後 (運ぶ、置く) は、ルールで行うため、学習しない")
    ap.add_argument("--no-audit", action="store_true", help="--segment grasp の、掴めたかの確認 (掴んだ判定、途中で落としていないか、掴んでいた時間、画像の欠け) を、しない。既定は、確認して、外れたエピソードを入れない")
    ap.add_argument("--no-front", action="store_true", help="前面カメラを使わない (手首カメラだけ)。シミュレーターの記録 (output/sim_episodes) は、手首カメラだけ")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.goal = args.goal or args.mark
    if args.segment == "grasp" and not args.goal:
        ap.error("--segment grasp は、目標の豆の位置が要ります (--mark か --goal)")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = Path(args.out)
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"❌ {out} があります。--overwrite で作り直します")
        shutil.rmtree(out)
    eps = []
    excluded: list[dict] = []
    for d in sorted(Path(args.root).iterdir()):
        if not d.is_dir() or d.name.startswith("test_") or d.name.split("_", 1)[-1] < args.since:
            continue
        why = exclude.is_excluded(d.name)
        if why:
            print(f"  ❌ 除外リスト: {d.name} → {why[:60]}")
            excluded.append({"episode": d.name, "reasons": ["除外リスト: " + why]})
            continue
        e = load(d, front=not args.no_front)
        if e is None:
            continue
        op = e["meta"].get("operator", "robot")
        if args.operator != "all" and op != args.operator:
            continue
        if not e["meta"].get("success") and not args.include_failures:
            continue
        e["operator"] = op
        if args.goal:
            if e["meta"].get("goal_xy"):                 # テレオペで、先に選んだ豆 (印を見ながら掴んだデモ)
                e["target"] = tuple(e["meta"]["goal_xy"])
            else:                                        # 印のなかったデモ: 掴んだ豆 = 閉じた瞬間の手先から、豆の位置へ直す
                tgt = grasp_target(e)
                if tgt is None:
                    continue
                from tissue_pickup.vision.wrist_mark import BEAN_FROM_TIP
                e["target"] = (tgt[0] + BEAN_FROM_TIP[0], tgt[1] + BEAN_FROM_TIP[1])     # 豆 = 閉じた瞬間の手先
            bx = e["meta"].get("bean_xy")
            print(f"  目標 {d.name}: x={e['target'][0]:.3f} y={e['target'][1]:.3f}" + (f" (台本が選んだ豆 {bx[0]:.3f},{bx[1]:.3f} との差 {1000 * np.hypot(e['target'][0] - bx[0], e['target'][1] - bx[1]):.0f}mm)" if bx else ""))
        if args.segment == "grasp":
            grasp_target(e)                              # 閉じた時刻 (close_t) を求める
            w = grasp_window(e)
            if w is None:
                print(f"  切り出せません: {d.name} (手先が、目標の豆の上へ来ていない)")
                excluded.append({"episode": d.name, "reasons": ["切り出せない (手先が、目標の豆の上へ来ていない)"]})
                continue
            if not args.no_audit:
                bad = audit_episode(e, w, not args.no_front)
                if bad:
                    print(f"  ❌ 除外: {d.name} → " + " / ".join(bad))
                    excluded.append({"episode": d.name, "reasons": bad})
                    continue
            e["window"] = w
            print(f"  掴む部分: {d.name} {w[1] - w[0]:.1f} 秒 (記録 {e['t_state'][-1] - e['t_state'][0]:.0f} 秒のうち)")
        eps.append(e)
    if args.limit:
        eps = eps[:args.limit]
    if not eps:
        raise SystemExit("❌ 対象のエピソードがありません")
    img = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    vec = lambda: {"dtype": "float32", "shape": (6,), "names": JOINTS}
    features = {"observation.images.wrist": img, "observation.state": vec(), "action": vec(), "effort.current": vec(), "effort.load": vec()}
    if not args.no_front:
        features["observation.images.front"] = dict(img)
    if args.goal:
        features["observation.environment_state"] = {"dtype": "float32", "shape": (2,), "names": ["dx", "dy"]}
    ds = LeRobotDataset.create(args.repo_id, args.fps, features, root=out, robot_type="so101_follower", use_videos=True)
    src, total = [], 0
    for i, e in enumerate(eps):
        n = 0
        for fr in frames_of(e, args.fps, args.goal, args.mark, not args.no_front, e.get("window")):
            ds.add_frame(fr)
            n += 1
        ds.save_episode()
        total += n
        src.append({"episode_index": i, "source": e["dir"].name, "operator": e["operator"], "success": bool(e["meta"].get("success")),
                    "reason": e["meta"].get("reason"), "frames": n})
        print(f"[{i + 1}/{len(eps)}] {e['dir'].name} ({e['operator']}, {'成功' if e['meta'].get('success') else '失敗'}) {n} コマ ({n / args.fps:.1f} 秒)", flush=True)
    ds.finalize()
    (out / "meta").mkdir(exist_ok=True)
    (out / "meta" / "source_episodes.json").write_text(json.dumps(src, ensure_ascii=False, indent=1))
    if args.segment == "grasp":
        (out / "meta" / "audit.json").write_text(json.dumps({"included": len(eps), "excluded": excluded, "audit": not args.no_audit}, ensure_ascii=False, indent=1))
        print(f"確認: 入れた {len(eps)} 件 / 除外 {len(excluded)} 件 (理由は {out / 'meta' / 'audit.json'})")
    print(f"\n完了: {len(eps)} エピソード / {total} コマ ({args.fps}fps) → {out}")


if __name__ == "__main__":
    main()
