"""
runlog.py — 1 回の試行ごとに、区間ごとの時間と結果・失敗の理由を、JSONL (1 試行 1 行) で保存する。
速さの改善の基準と、後の自律データ収集のラベルに使う。保存先: output/runs/<開始時刻>.jsonl
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime

from tissue_pickup import config


class Recorder:
    def __init__(self, name: str = "pick", enabled: bool = True):
        self.enabled = enabled
        self.sink = None     # recording.Episode を入れると、区間の開始・終了を、記録の印にする
        self.path = None
        if enabled:
            d = config.output_dir() / "runs"
            d.mkdir(parents=True, exist_ok=True)
            self.path = d / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        self._new()

    def _new(self) -> None:
        self.phases: dict[str, float] = {}
        self.info: dict = {}
        self.reason: str | None = None
        self.t0 = time.monotonic()

    @contextmanager
    def phase(self, name: str):
        t = time.monotonic()
        if self.sink is not None:
            self.sink.event(name + "_start")
        try:
            yield
        finally:
            if self.sink is not None:
                self.sink.event(name + "_end")
            self.phases[name] = round(self.phases.get(name, 0.0) + time.monotonic() - t, 3)

    def count(self, key: str, n: int = 1) -> None:
        self.info[key] = self.info.get(key, 0) + n

    def fail(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason

    def end(self, success: bool, **fields) -> dict:
        row = {"time": datetime.now().isoformat(timespec="seconds"), "success": bool(success),
               "reason": None if success else (self.reason or "unknown"),
               "total_s": round(time.monotonic() - self.t0, 3), "phases": self.phases, **self.info, **fields}
        if self.enabled:
            with self.path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._new()
        return row
