#!/usr/bin/env python
"""
push_dataset.py — 変換した LeRobot のデータセットを、自分の Hugging Face (Hub) へ送る。Colab で学習するときに、そこから読む。

    mise exec -- pixi run hf auth login            # 先に一度。書き込み権限のあるトークンで
    mise run push-dataset -- --repo-id あなたのユーザー名/soybean_human

既定は、非公開 (private) のリポジトリ。--public で公開。同じ名前へ送り直すと、上書きされる (増えたデモを足すときも、同じ)。
"""

import argparse
from pathlib import Path

from tissue_pickup import config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="Hub のリポジトリ名 (ユーザー名/データセット名)")
    ap.add_argument("--root", default=str(config.DATA / "lerobot" / "soybean_human"))
    ap.add_argument("--public", action="store_true", help="公開する (既定は非公開)")
    ap.add_argument("--allow-other-namespace", action="store_true", help="ログイン中のユーザー以外の名前空間 (組織など) へ送ることを許す")
    args = ap.parse_args()
    root = Path(args.root)
    if not (root / "meta" / "info.json").exists():
        raise SystemExit(f"❌ {root} にデータセットがありません。先に mise run to-lerobot を実行してください")

    from huggingface_hub import HfApi
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # 送り先の名前空間 (repo-id の「/」の前) が、ログイン中の個人のユーザー名と同じか確認する。組織へ誤って送らないため
    me = HfApi().whoami()["name"]
    ns = args.repo_id.split("/")[0]
    if ns != me and not args.allow_other_namespace:
        raise SystemExit(f"❌ 送り先の名前空間 '{ns}' が、ログイン中のユーザー '{me}' と違います。個人へ送るなら --repo-id {me}/名前。組織などへ送るなら --allow-other-namespace")
    print(f"ログイン中: {me} / 送り先の名前空間: {ns}")

    ds = LeRobotDataset(args.repo_id, root=root, video_backend="pyav")
    print(f"送ります: {root} ({ds.num_episodes} エピソード / {ds.num_frames} コマ) → https://huggingface.co/datasets/{args.repo_id} ({'公開' if args.public else '非公開'})")
    ds.push_to_hub(private=not args.public)
    print("完了")


if __name__ == "__main__":
    main()
