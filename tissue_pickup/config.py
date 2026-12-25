"""
config.py — ファイルの置き場所と、機体・部屋ごとに違う値 (config.json)。

    config.json   自分の環境の値 (config.example.json をコピーして書き換える)
    data/         自分の環境で作るファイル (位置合わせ、掴み位置の記録、落とす動作の録画、緊急停止)
    output/       実行中の確認用の画像
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
STOP_FILE = DATA / "STOP"                  # このファイルがある間は緊急停止
DROP_MOTION = DATA / "drop_motion.json"    # 背面の箱へ落とす動作の録画


def load() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    # // で始まる行はコメントとして読み飛ばす (行番号がずれないように空行にする)
    lines = ["" if line.lstrip().startswith("//") else line for line in CONFIG_PATH.read_text().splitlines()]
    try:
        return json.loads("\n".join(lines))
    except json.JSONDecodeError as e:
        raise SystemExit(f"❌ config.json を読めません: {e}") from None


def remote_ip(override: str | None = None) -> str:
    """Pi の IP アドレス。コマンドの --remote-ip が優先。"""
    ip = override or load().get("remote_ip", "")
    if not ip or "X" in ip:
        raise SystemExit('❌ Pi の IP アドレスがありません。config.json の "remote_ip" を書き換えるか、--remote-ip を付けてください')
    return ip


def claude_model(override: str = "") -> str:
    """使う Claude のモデル。コマンドの --model が優先。空なら Claude Code の設定に従う。"""
    return override or str(load().get("model") or "").strip()


def sensor_host(override: str | None = None) -> str:
    """D435 / Gemini 305 / LiDAR を配信している Pi のアドレス。sensors.host が空なら remote_ip と同じ。"""
    return str(load().get("sensors", {}).get("host") or "") or remote_ip(override)


def sensor_addr(name: str) -> str:
    """Pi の pi/sensor_server.py への接続先。name: "d435" | "gemini" | "lidar"。"""
    ports = {"d435": 5600, "gemini": 5601, "lidar": 5602, "battery": 5603}
    port = int(load().get("sensors", {}).get(f"{name}_port", ports[name]))
    return f"tcp://{sensor_host()}:{port}"


def output_dir() -> Path:
    OUTPUT.mkdir(exist_ok=True)
    return OUTPUT


_config = load()
FLOOR_Z = float(_config.get("floor_z", -0.10))                       # 腕の土台から見た床の高さ [m]
DETECT_ROI = tuple(_config.get("detect_roi", (120, 180, 520, 440)))  # カメラ画像でティッシュを置く範囲
CALIBRATION_ROI = tuple(_config.get("calibration_roi", (150, 130, 540, 440)))  # 位置合わせで腕が動く範囲

# 掴む対象 (大豆) と、ピンセットで掴むときの寸法。config.json の "target" で上書きできる
TARGET = {"name": "soybean", "prompts": ["soybean", "small bean"], "size_m": [0.004, 0.016],
          "height_m": 0.008, "surface_h_m": 0.008, **_config.get("target", {})}

# 手首カメラ (Gemini) とピンセットの幾何。config.json の "wrist" で上書きできる。
#   tip_px  : 画像の中で、ピンセットの 2 本の先端の中点の画素 (カメラは腕に固定なので一定)
#   d_tip_m : カメラからピンセットの先端までの、光軸に沿った距離 [m]
#   f_px    : カメラの焦点距離 [画素]、center: 画像の中心 [画素]
WRIST = {"tip_px": [359.0, 150.0], "d_tip_m": 0.140, "f_px": 502.0, "center": [320.0, 240.0],
         "bean_mm": 8.0, **_config.get("wrist", {})}
