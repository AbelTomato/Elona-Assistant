"""回放：同一份样本，离线重跑感知与策略，和录制时的动作比对。

两种用法：
- 回归：策略改动后，确认没有意外改变行为（diff 出具体帧和动作）。
- 调参：只重跑感知，输出每帧各模板的新旧分数，看阈值该往哪挪。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .models import Action


@dataclass
class FrameDiff:
    index: int
    recorded: Action | None
    replayed: Action | None
    reason: str = ""

    @property
    def same(self) -> bool:
        return self.recorded == self.replayed


@dataclass
class ReplayReport:
    sample: Path
    frames: int = 0
    matched: int = 0
    diffs: list[FrameDiff] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.diffs and not self.errors

    def summary(self) -> str:
        raise NotImplementedError


def replay_sample(dir: Path, *, policy=None, stop_on_diff: bool = False) -> ReplayReport:
    """不给 policy 时只重跑感知，用于模板调参。"""
    raise NotImplementedError
