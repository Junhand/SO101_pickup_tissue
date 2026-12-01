"""
client.py — ログイン済みの Claude Code (`claude -p`) を、定額プランの利用枠で呼ぶ。

利用者は `claude` コマンドを打たない。ツールは画像を読む Read だけ、MCP は読み込まない。
`ANTHROPIC_API_KEY` が環境にあると -p は API 課金になるので、子プロセスからは取り除く。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from tissue_pickup import config

TILE_W, TILE_H, BAR_H, PER_SHEET = 640, 480, 24, 4   # 複数の画像は 1 枚に 4 つまで並べて渡す (読み込み回数を減らす)


class LLMError(RuntimeError):
    pass


def make_sheets(images: list) -> list:
    """[(ラベル, BGR 画像)] を、ラベル付きの 2 列の一覧画像にまとめる。戻り値 [(説明, 画像)]。"""
    sheets = []
    for first in range(0, len(images), PER_SHEET):
        group = images[first:first + PER_SHEET]
        cols, rows = min(len(group), 2), (len(group) + 1) // 2
        sheet = np.full((rows * (TILE_H + BAR_H), cols * TILE_W, 3), 40, np.uint8)
        names = []
        for k, (label, image) in enumerate(group):
            number = first + k + 1
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            scale = min(TILE_W / image.shape[1], TILE_H / image.shape[0])
            tile = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
            y, x = (k // 2) * (TILE_H + BAR_H), (k % 2) * TILE_W
            cv2.putText(sheet, f"[{number}] {label}", (x + 6, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            sheet[y + BAR_H:y + BAR_H + tile.shape[0], x:x + tile.shape[1]] = tile
            if cols == 2 and k % 2:
                cv2.line(sheet, (x, y), (x, y + TILE_H + BAR_H - 1), (0, 255, 255), 2)
            names.append(f"[{number}] {label}")
        sheets.append(("sheet of separate camera images, label printed above each: " + "; ".join(names), sheet))
    return sheets


def ask_json(system: str, text: str, images: list, model: str = "", timeout_s: float = 180.0) -> dict:
    """images: [(ラベル, BGR 画像)]。返答の最初の JSON オブジェクトを返す。"""
    binary = shutil.which("claude")
    if not binary:
        raise LLMError("`claude` が見つかりません (Claude Code のインストールとログインが必要)")
    model = config.claude_model(model)
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    with tempfile.TemporaryDirectory(prefix="tissue_pickup_") as td:
        parts = [text]
        if len(images) > 1:
            images = make_sheets(images)
            parts.append("Read all sheets in one step (call Read for every file at once).")
        for i, (label, image) in enumerate(images, 1):
            path = Path(td) / f"image_{i}.png"
            cv2.imwrite(str(path), image)
            parts.append(f"[image {i}: {label}] {path} — look at it with the Read tool")
        cmd = [binary, "-p", "--system-prompt", system, "--tools", "Read", "--allowedTools", "Read",
               "--strict-mcp-config", "--setting-sources", "user", "--no-session-persistence", "--output-format", "text"]
        if model:
            cmd += ["--model", model]
        try:
            proc = subprocess.run(cmd, input="\n".join(parts), capture_output=True, text=True, cwd=td, env=env,
                                  timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise LLMError(f"claude -p が {timeout_s:.0f} 秒で応答しませんでした") from None
    if proc.returncode != 0:
        detail = "\n".join(t.strip()[:600] for t in (proc.stderr, proc.stdout) if t.strip()) or "(出力なし)"
        raise LLMError(f"claude -p が失敗しました (exit {proc.returncode}): {detail}")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", proc.stdout):
        try:
            value, _ = decoder.raw_decode(proc.stdout[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise LLMError(f"返答に JSON がありません: {proc.stdout.strip()[:300]}")
