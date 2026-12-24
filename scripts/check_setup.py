#!/usr/bin/env python
"""
初期設定がそろっているかを順に調べる (腕は動かさない)。README の手順の途中で何度実行してもよい。

    python scripts/check_setup.py
"""

import importlib
import shutil

from tissue_pickup import config


def report(ok: bool, label: str, fix: str = "") -> bool:
    print(f"{'✅' if ok else '❌'} {label}" + ("" if ok or not fix else f"\n     → {fix}"))
    return ok


def main() -> None:
    results = []
    for module, name in (("lerobot", "LeRobot"), ("zmq", "ZeroMQ"), ("cv2", "OpenCV"), ("scipy", "SciPy"),
                         ("mlx_vlm", "MLX (SAM3.1)")):
        try:
            importlib.import_module(module)
            results.append(report(True, name))
        except ImportError as e:
            results.append(report(False, f"{name}: {e}", "手順 1: ./setup.sh"))
    results.append(report(shutil.which("claude") is not None, "Claude Code (claude コマンド)", "手順 2"))
    ip = config.load().get("remote_ip", "")
    results.append(report(bool(ip) and "X" not in ip, 'config.json の "remote_ip"', "手順 5"))
    from tissue_pickup import sensors

    for name, label in (("d435", "前面 D435"), ("gemini", "手首 Gemini 305"), ("lidar", "LiDAR T-mini Plus")):
        try:
            sensors.fetch(name)
            results.append(report(True, f"Pi の配信: {label}"))
        except Exception as e:  # 調べるだけなので、どんな失敗も表示して続ける
            results.append(report(False, f"Pi の配信 ({label}): {e}", "Pi で ./pi/run_sensors.sh (README の手順 3, 4)"))
    if ip and "X" not in ip:
        try:
            from tissue_pickup.robot import arm, connection

            connection.quiet_client_log()
            robot = connection.connect(ip)
            arm.Arm(robot).measured()
            robot.disconnect()
            results.append(report(True, "Pi の lekiwi_host への接続"))
        except Exception as e:
            results.append(report(False, f"Pi への接続: {e}", "手順 3 (lekiwi_host が起動中か、IP が正しいか)"))
    results.append(report(config.DROP_MOTION.exists(), "落とす動作の録画", "手順 6"))
    results.append(report((config.DATA / "handeye.json").exists(), "カメラと腕の位置合わせ", "手順 7"))
    try:
        from tissue_pickup.picking import correction

        n = len(correction.load())
    except Exception:  # 位置合わせ前は数えられない
        n = 0
    results.append(report(n >= 3, f"掴み位置の記録 {n} 点 (3 点以上)", "手順 8: python scripts/pick.py --allow-motion --learn 3"))
    print(f"\n{sum(results)}/{len(results)} 項目が準備できています")


if __name__ == "__main__":
    main()
