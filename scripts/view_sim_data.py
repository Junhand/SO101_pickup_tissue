#!/usr/bin/env python
"""
view_sim_data.py — シミュレーターのデータを、目で見る。学習データと同じ切り出し (掴む部分、青い点つき) を、H.264 の動画にする (VS Code で、再生できる)。

    mise exec -- pixi run python scripts/view_sim_data.py --root output/sim_episodes_div --out tmp/sim_view/B --n 8

左が手首カメラ、右が前面カメラ。上に、エピソード名、時刻、目標の豆までの差 (dx, dy)、グリッパーの値。
あわせて、各エピソードの、最初・途中・終わりのコマを並べた一覧 (contact.png) も作る。
"""

import argparse
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import to_lerobot as t  # noqa: E402
from tissue_pickup import config  # noqa: E402


def pick(root: Path, n: int, dense: bool | None) -> list[Path]:
    out = []
    for d in sorted(root.glob("bean_*")):
        try:
            m = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        if not m.get("success"):
            continue
        p = m.get("pile") or {}
        if dense is not None and bool(p.get("dense")) != dense:
            continue
        out.append(d)
    step = max(len(out) // n, 1)
    return out[::step][:n]


def frames(d: Path):
    e = t.load(d, front=True)
    e["target"] = tuple(e["meta"]["goal_xy"])
    t.grasp_target(e)
    w = t.grasp_window(e)
    fr = list(t.frames_of(e, 30, True, True, True, w))
    return e, w, fr


def tile(fr: dict, name: str, i: int, n: int) -> np.ndarray:
    wr = cv2.cvtColor(fr["observation.images.wrist"], cv2.COLOR_RGB2BGR)
    fo = cv2.cvtColor(fr["observation.images.front"], cv2.COLOR_RGB2BGR)
    im = np.hstack([cv2.resize(wr, (480, 360)), cv2.resize(fo, (480, 360))])
    dx, dy = fr["observation.environment_state"] * 1000
    txt = f"{name}  {i / 30:4.1f}/{n / 30:.1f}s  豆まで dx={dx:+5.0f} dy={dy:+5.0f} mm  grip={fr['observation.state'][5]:.1f}"
    cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(im, txt.encode("ascii", "ignore").decode() if False else txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return im


def write_mp4(path: Path, ims: list[np.ndarray]) -> None:
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=30)
    s.width, s.height, s.pix_fmt = ims[0].shape[1], ims[0].shape[0], "yuv420p"
    s.options = {"crf": "23", "preset": "fast"}
    for im in ims:
        for p in s.encode(av.VideoFrame.from_ndarray(im, format="bgr24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.output_dir() / "sim_episodes"))
    ap.add_argument("--out", default="tmp/sim_view")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--dense", choices=["yes", "no"], help="多様版で、密な山 / 疎な山だけを選ぶ")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dense = None if not args.dense else args.dense == "yes"
    rows = []
    for d in pick(Path(args.root), args.n, dense):
        e, w, fr = frames(d)
        ims = [tile(f, d.name[5:], i, len(fr)) for i, f in enumerate(fr)]
        write_mp4(out / f"{d.name}.mp4", ims)
        k = [0, len(ims) // 3, 2 * len(ims) // 3, len(ims) - 1]
        rows.append(np.hstack([cv2.resize(ims[i], (360, 135)) for i in k]))
        p = e["meta"].get("pile") or {}
        print(f"{d.name}: {len(ims) / 30:.1f} 秒 / 山 {'密' if p.get('dense') else '疎'} 豆 {p.get('n', '?')} 粒 → {out / (d.name + '.mp4')}", flush=True)
    if rows:
        cv2.imwrite(str(out / "contact.png"), np.vstack(rows))
        print(f"一覧: {out / 'contact.png'}")


if __name__ == "__main__":
    main()
