#!/usr/bin/env python
"""
緊急停止。腕が動くプログラムの実行中は、別のターミナルでこれを開いておく。

    python scripts/estop.py          # Enter で停止 / もう一度 Enter で解除 / Ctrl+C で終了
    python scripts/estop.py --on     # すぐ停止状態にする
    python scripts/estop.py --off    # 解除

停止中は data/STOP があり、腕はその場で止まって以後の動作をすべて断る。腕の力は抜けない。
"""

import argparse

from tissue_pickup.config import STOP_FILE as STOP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", action="store_true")
    ap.add_argument("--off", action="store_true")
    args = ap.parse_args()
    STOP.parent.mkdir(exist_ok=True)
    if args.on or args.off:
        STOP.touch() if args.on else STOP.unlink(missing_ok=True)
        print("停止中" if args.on else "解除しました")
        return
    STOP.unlink(missing_ok=True)
    print("監視中。Enter で緊急停止します (このウィンドウを前面にしておく)")
    try:
        while True:
            input()
            if STOP.exists():
                STOP.unlink()
                print("解除しました。Enter で再び停止します")
            else:
                STOP.touch()
                print("■ 停止しました。安全を確認してから Enter で解除します")
    except (KeyboardInterrupt, EOFError):
        print("\n終了します" + (" (停止状態は残ります。--off で解除)" if STOP.exists() else ""))


if __name__ == "__main__":
    main()
