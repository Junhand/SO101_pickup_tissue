#!/usr/bin/env bash
# Pi でセンサー (D435 / Gemini 360 / LiDAR) の配信を全て起動する。Ctrl+C で全て止まる。
#   ./pi/run_sensors.sh              全部
#   SENSORS="d435 lidar" ./pi/run_sensors.sh   一部だけ
#   LIDAR_PORT=/dev/ttyUSB0 BIND=192.168.0.20 ./pi/run_sensors.sh
cd "$(dirname "$0")/.."
SENSORS=${SENSORS:-"d435 gemini lidar"}
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT INT TERM
for s in $SENSORS; do
  python pi/sensor_server.py "$s" --bind "${BIND:-0.0.0.0}" --lidar-port "${LIDAR_PORT:-/dev/ttyUSB0}" &
  PIDS+=($!)
done
wait
