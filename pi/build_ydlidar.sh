#!/usr/bin/env bash
# YDLIDAR SDK を取得してビルドし、pixi の環境に入れる (sudo 不要)。`mise run pi:setup` から呼ばれる。
set -euo pipefail
cd "$(dirname "$0")/.."
export CMAKE_POLICY_VERSION_MINIMUM=3.5   # pip のビルド用の cmake (4 系) でも古い CMakeLists を通す
python -c "import ydlidar" 2>/dev/null && { echo "ydlidar は導入済みです"; exit 0; }
mkdir -p tmp   # 一時作業はリポジトリ直下の tmp/ (Git に入れない)
tmp=$(mktemp -d "$PWD/tmp/ydlidar.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
git clone -q --depth 1 https://github.com/YDLIDAR/YDLidar-SDK.git "$tmp/sdk"
mkdir "$tmp/sdk/build"
(cd "$tmp/sdk/build" && cmake .. -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" && make -j3 && make install)
(cd "$tmp/sdk" && CMAKE_PREFIX_PATH="$CONDA_PREFIX" python -m pip install --no-build-isolation .)   # 隔離環境には pixi の cmake が見えないため
python -c "import ydlidar; print('✅ ydlidar')"
