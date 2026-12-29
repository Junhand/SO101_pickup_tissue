"""
grasp_detect.py — 「豆を掴んだ」を、グリッパーの隙間と、手先の高さで判定する (学習した方策の終わり、学習データの切り出しの終わり)。

掴んだ = (1) グリッパーの実測が、空で閉じた値 (gripper_empty_closed) より grasp_margin 以上開き、かつ grasp_max と 6 未満 (豆の大きさ分の隙間で止まっている)
          状態が hold_s 秒 続き、(2) 手先が、挟み始めた高さから lift_m 以上、上がった。
teleop-record の自動判定と同じ規則。
"""

from __future__ import annotations

import numpy as np

HOLD_S = 0.4
LIFT_M = 0.015
HOLD_MAX = 6.0


def is_hold(cfg, g: float) -> bool:
    return bool(cfg.grasp_margin < g - cfg.gripper_empty_closed and g < min(cfg.grasp_max, HOLD_MAX))


class GraspDetector:
    """時刻 t [秒]、グリッパーの実測 g、手先の高さ z を、順に渡す。掴んだと判定したら True。"""

    def __init__(self, cfg, hold_s: float = HOLD_S, lift_m: float = LIFT_M):
        self.cfg, self.hold_s, self.lift_m = cfg, hold_s, lift_m
        self.since: float | None = None
        self.z0 = 0.0

    def update(self, t: float, g: float, z: float) -> bool:
        if not is_hold(self.cfg, g):
            self.since = None
            return False
        if self.since is None:
            self.since, self.z0 = t, z
            return False
        return t - self.since >= self.hold_s and z - self.z0 >= self.lift_m


def find_grasp_index(cfg, t: np.ndarray, g: np.ndarray, z: np.ndarray, hold_s: float = HOLD_S, lift_m: float = LIFT_M) -> int | None:
    """記録 (時刻、グリッパー、手先の高さの列) から、掴んだと判定される最初のコマの番号。なければ None。"""
    det = GraspDetector(cfg, hold_s, lift_m)
    for i in range(len(t)):
        if det.update(float(t[i]), float(g[i]), float(z[i])):
            return i
    return None
