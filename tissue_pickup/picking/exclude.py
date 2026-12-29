"""
exclude.py — 学習に入れないエピソードの一覧 (assets/exclude_episodes.json)。理由つき。

to_lerobot と、各確認のスクリプトは、この一覧に従う。一覧に足す: {"bean_20261226_140308": "理由"}。
"""

from __future__ import annotations

import json

from tissue_pickup import config

PATH = config.ROOT / "assets" / "exclude_episodes.json"


def load() -> dict[str, str]:
    try:
        return json.loads(PATH.read_text())
    except (OSError, ValueError):
        return {}


def is_excluded(name: str) -> str | None:
    """除外なら、その理由。そうでなければ None。name は、フォルダ名 (bean_...) でも、パスでもよい。"""
    return load().get(name.rstrip("/").split("/")[-1])
