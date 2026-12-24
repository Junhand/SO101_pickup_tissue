#!/usr/bin/env python
"""
Pi の 3 つのセンサー (D435 / Gemini 305 / LiDAR) の受信を確認し、画像を output/ に保存する (腕は動かさない)。

    python scripts/check_sensors.py
"""

import cv2
import numpy as np

from tissue_pickup import config, safety, sensors


def main() -> None:
    out = config.output_dir()
    for name in ("d435", "gemini", "lidar"):
        try:
            f = sensors.fetch(name)
        except sensors.SensorError as e:
            print(f"❌ {name}: {e}")
            continue
        streams = {s["name"]: tuple(s["shape"]) for s in f["streams"]}
        print(f"✅ {name}: {streams}")
        if "color" in f:
            cv2.imwrite(str(out / f"sensor_{name}_color.png"), f["color"])
        if "ir" in f:
            cv2.imwrite(str(out / f"sensor_{name}_ir.png"), f["ir"])
        if "depth" in f and f["depth"].ndim == 2:
            d = f["depth"].astype(np.float32)
            cv2.imwrite(str(out / f"sensor_{name}_depth.png"), cv2.applyColorMap(cv2.convertScaleAbs(d, alpha=255 / max(d.max(), 1)), cv2.COLORMAP_JET))
        if name == "lidar":
            cfg = safety.settings()
            hit = safety.intrusion(f["angle_deg"], f["range_m"], cfg)
            print(f"   {len(f['range_m'])} 点, 最近 {f['range_m'].min():.2f}m, 監視範囲の侵入: {'あり ' + str(hit) if hit else 'なし'}")
    print(f"画像を {out}/ に保存しました")


if __name__ == "__main__":
    main()
