#!/usr/bin/env bash
# Raspberry Pi の準備 (git clone したこのリポジトリの中で実行)。lerobot の環境 (conda activate lerobot) を有効にしてから。
# 何度実行してもよい。
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/4 共通ライブラリ"
python -m pip install pyzmq numpy opencv-python-headless pyserial

echo "== 2/4 RealSense D435 (pyrealsense2)"
python -m pip install pyrealsense2 || echo "⚠️ pip で入りません。librealsense を RSUSB バックエンドでソースからビルドしてください: https://github.com/IntelRealSense/librealsense/blob/master/doc/installation_raspbian.md"

echo "== 3/4 Orbbec Gemini 360 (pyorbbecsdk v2)"
python -m pip install pyorbbecsdk2 || echo "⚠️ pip で入りません。https://github.com/orbbec/pyorbbecsdk の v2 系をビルドし、udev ルール (scripts/install_udev_rules.sh) も入れてください"

echo "== 4/4 YDLIDAR T-mini Plus (YDLidar-SDK の Python 版)"
if ! python -c "import ydlidar" 2>/dev/null; then
  tmp=$(mktemp -d)
  git clone --depth 1 https://github.com/YDLIDAR/YDLidar-SDK.git "$tmp/YDLidar-SDK"
  (cd "$tmp/YDLidar-SDK" && mkdir build && cd build && cmake .. && make -j2 && sudo make install)
  (cd "$tmp/YDLidar-SDK" && python -m pip install .)
fi

sudo usermod -aG dialout,video "$USER" || true
echo "✅ 完了。ログインし直してから ./pi/run_sensors.sh を実行してください"
