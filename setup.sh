#!/usr/bin/env bash
# Mac の準備: 公式の LeRobot を取得して固定した版にそろえ、必要なパッケージを入れる。
# 先に Python 3.12 の環境を有効にしておくこと (README の手順 1)。何度実行してもよい。
set -euo pipefail
cd "$(dirname "$0")"

LEROBOT_URL=https://github.com/huggingface/lerobot.git
LEROBOT_COMMIT=7957d4e2dc54e6a5c896986f9c85b0073cbd5fd5   # 動作を確認した版

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "❌ Apple Silicon の Mac が必要です (MLX を使うため)"; exit 1
fi
python -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null || {
  echo "❌ Python 3.12 以上の環境を有効にしてください: conda activate tissue"; exit 1; }

echo "== 1/4 公式の LeRobot を取得"
export GIT_LFS_SKIP_SMUDGE=1   # テスト用の大きなファイルは取得しない
if [ ! -d third_party/lerobot/.git ]; then
  git clone --filter=blob:none "$LEROBOT_URL" third_party/lerobot
fi
git -C third_party/lerobot checkout --quiet "$LEROBOT_COMMIT"

echo "== 2/4 LeRobot (LeKiwi) を導入"
python -m pip install "pip==26.0.1"   # 古い pip は依存関係の解決に失敗することがある
python -m pip install -c constraints.txt -e "third_party/lerobot[lekiwi]"

echo "== 3/4 カメラと検出のライブラリを導入"
python -m pip install -c constraints.txt -r requirements.txt

echo "== 4/4 このリポジトリを導入"
python -m pip install -c constraints.txt -e .
mkdir -p data
[ -f config.json ] || cp config.example.json config.json

echo "✅ 完了しました。次は README の手順 2 です"
