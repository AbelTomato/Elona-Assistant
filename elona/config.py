"""本机配置：adb 路径、串号、校准值、难度与开关偏好。

优先级：显式参数 > 环境变量 > config.json > 默认值。
config.json 不入库（每台机器不同）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .geometry import Viewport
from .transport import MUMMU_SERIAL


@dataclass(slots=True)
class DeviceProfile:
    viewport: Viewport
    up: tuple[int, int]
    exit_point: tuple[int, int] | None = None
    exit_anchor: tuple[int, int] = (28, 28)

    def validate(self) -> None:
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {
            "viewport": self.viewport.to_dict(),
            "up": list(self.up),
            "exit_point": list(self.exit_point) if self.exit_point else None,
            "exit_anchor": list(self.exit_anchor),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DeviceProfile":
        return cls(
            viewport=Viewport.from_dict(d["viewport"]),
            up=tuple(d["up"]),
            exit_point=tuple(d["exit_point"]) if d.get("exit_point") else None,
            exit_anchor=tuple(d.get("exit_anchor", (28, 28))),
        )


@dataclass(slots=True)
class Config:
    adb: str = ""
    serial: str = MUMMU_SERIAL
    profile: DeviceProfile | None = None
    options: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        raise NotImplementedError


def load(path: Path | None = None) -> Config:
    """缺文件返回默认 Config，不抛异常。"""
    raise NotImplementedError


def save(config: Config, path: Path | None = None) -> Path:
    raise NotImplementedError
