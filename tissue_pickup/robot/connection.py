"""
connection.py — Raspberry Pi で動いている lekiwi_host に、LeRobot のクライアントで接続する。
"""

from __future__ import annotations

import logging
import os

NOISY_LOG = "No new data available within timeout."


def quiet_client_log() -> None:
    """LeKiwiClient の「新しいデータが間に合わなかった」表示だけを消す。直前の値が使われるだけで正常。"""
    logging.getLogger().addFilter(lambda record: record.getMessage() != NOISY_LOG)


def connect(remote_ip: str):
    if os.environ.get("SO101_SIM") == "1":   # 実機の代わりに、MuJoCo の腕 (tissue_pickup/sim/robot.py)
        from tissue_pickup.sim.robot import SimRobot
        print("⚙️ シミュレーターの腕を使います (SO101_SIM=1)。実機は動きません", flush=True)
        return SimRobot()
    from lerobot.robots.lekiwi.config_lekiwi import LeKiwiClientConfig
    from lerobot.robots.lekiwi.lekiwi_client import LeKiwiClient

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=remote_ip, id="my_kiwi"))
    robot.connect()
    return robot
