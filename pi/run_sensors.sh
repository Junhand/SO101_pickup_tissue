#!/usr/bin/env bash
# Pi でセンサー (D435 / Gemini / LiDAR) の配信を全て起動する。Ctrl+C で全て止まる。通常は `mise run pi:sensors`。
#   SENSORS="d435 lidar" mise run pi:sensors     一部だけ
#   LIDAR_PORT=/dev/ttyUSB0 BIND=192.168.0.20 mise run pi:sensors
cd "$(dirname "$0")/.."
SENSORS=${SENSORS:-"d435 gemini lidar"}
# LiDAR の USB を抜き差しすると ttyUSB の番号が変わる (開いたままの古い番号が残るため)。by-id (CP2102) を優先する
LIDAR_PORT=${LIDAR_PORT:-$(ls /dev/serial/by-id/*CP210* 2>/dev/null | head -1)}
LIDAR_PORT=${LIDAR_PORT:-/dev/ttyUSB0}
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT INT TERM
for s in $SENSORS; do
  pixi run --manifest-path pi/pixi.toml python pi/sensor_server.py "$s" --bind "${BIND:-0.0.0.0}" --lidar-port "$LIDAR_PORT" &
  PIDS+=($!)
  sleep 3   # 起動時の電流が重ならないようにずらす (USB が 600mA に制限されているため)
done
wait
