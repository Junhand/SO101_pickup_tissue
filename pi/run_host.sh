#!/usr/bin/env bash
# Pi で LeKiwi のモーター制御 (lekiwi_host) を起動する。
# 手首のカメラは Gemini 360 を sensor_server.py で配信するので、lekiwi_host には front だけ渡す (不要なら --robot.cameras='{}')。
# 使い方: PORT=/dev/ttyACM0 ./pi/run_host.sh
set -e
cd "$(dirname "$0")/.."
python -m lerobot.robots.lekiwi.lekiwi_host \
  --robot.id="${ROBOT_ID:-my_follower_kiwi}" --robot.port="${PORT:-/dev/ttyACM0}" \
  --robot.cameras='{}' \
  --host.connection_time_s=86400
