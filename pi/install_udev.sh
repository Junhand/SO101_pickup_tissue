#!/usr/bin/env bash
# Orbbec (Gemini) を一般ユーザーで開けるようにする udev ルールを入れる。sudo が必要。`mise run pi:udev` から実行する。
# 実行後は、Gemini の USB を挿し直す。
set -euo pipefail
cd "$(dirname "$0")/.."
rule=$(find "$PWD/pi/.pixi" -name 99-obsensor-libusb.rules | head -1)
[ -n "$rule" ] || { echo "ルールが見つかりません。先に mise run pi:setup を実行してください"; exit 1; }
sudo cp "$rule" /etc/udev/rules.d/99-obsensor-libusb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
echo "✅ 入れました。Gemini の USB を挿し直してください"
