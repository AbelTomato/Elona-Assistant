"""本机配置：adb 路径、串号、校准值、难度与开关偏好。

优先级：显式参数 > 环境变量 > config.json > 默认值。
config.json 不入库（每台机器不同）。

文件结构（version 1）：

    {
      "version": 1,
      "adb": "",
      "serial": "emulator-5554",
      "profiles": {"emulator-5554": {"viewport": {...}, "up": [...], ...}},
      "options": {}
    }

`profiles` 按 serial 分存：模拟器 16416 与 7555 的视口和按键位置互不影响。
旧版本的单 `profile` 字段仍可读，读入时挂到当时的 `serial` 上。

点位坐标是**画布逻辑坐标**（高度恒 900、宽度随视口比例），与 `Hit.center`、
`Action.point` 同一空间，不随截图分辨率变化。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .geometry import CANVAS_H, GeometryError, Viewport
from .transport import MUMMU_SERIAL

VERSION = 1
CONFIG_NAME = "config.json"


class ConfigError(RuntimeError):
    """config.json 存在但读不懂，或校准值不合法。"""


def default_path() -> Path:
    """仓库根目录的 config.json；`ELONA_CONFIG` 可覆盖。"""
    if env := os.environ.get("ELONA_CONFIG"):
        return Path(env)
    return Path(__file__).resolve().parents[1] / CONFIG_NAME


@dataclass(slots=True)
class DeviceProfile:
    """一台设备的校准值。

    `up` / `exit_point` 是画布逻辑坐标，直接可喂 `Frame.to_device`。
    `exit_anchor` 是“命中框左上角 → 可点位置”的偏移，给 P3 用模板命中推算离开键；
    校准直接点了按钮时它不参与计算，只作备用。
    """

    viewport: Viewport
    up: tuple[int, int]
    exit_point: tuple[int, int] | None = None
    exit_anchor: tuple[int, int] = (28, 28)

    @property
    def ready(self) -> bool:
        """三项齐了没：视口 + 上方向键 + 离开键。半成品能存，但不该直接开跑。"""
        return self.up is not None and self.exit_point is not None

    def validate(self) -> None:
        """视口合法 + 点位落在视口推出的画布内。越界说明校准值或分辨率被改过。"""
        vp = self.viewport
        try:
            vp.validate(vp.x + vp.w, vp.y + vp.h)
        except GeometryError as exc:
            raise ConfigError(f"视口不合法：{exc}") from exc
        width = int(round(vp.w * CANVAS_H / vp.h))
        for label, point in (("up", self.up), ("exit", self.exit_point)):
            if point is None:
                continue
            x, y = point
            if not (0 <= x < width and 0 <= y < CANVAS_H):
                raise ConfigError(f"{label} 点 {point} 越出画布 {width}×{CANVAS_H}")
        if self.exit_anchor[0] < 0 or self.exit_anchor[1] < 0:
            raise ConfigError(f"exit_anchor {self.exit_anchor} 不能为负")

    def to_dict(self) -> dict:
        return {
            "viewport": self.viewport.to_dict(),
            "up": list(self.up),
            "exit_point": list(self.exit_point) if self.exit_point else None,
            "exit_anchor": list(self.exit_anchor),
        }

    @classmethod
    def from_dict(cls, d: dict) -> DeviceProfile:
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
    profiles: dict[str, DeviceProfile] = field(default_factory=dict)
    options: dict = field(default_factory=dict)

    @property
    def profile(self) -> DeviceProfile | None:
        """当前 serial 的校准值，没校过返回 None。"""
        return self.profiles.get(self.serial)

    def profile_for(self, serial: str) -> DeviceProfile | None:
        return self.profiles.get(serial)

    def put_profile(self, serial: str, profile: DeviceProfile) -> None:
        """写入并切到该 serial：校准的是哪台，后续就用哪台。"""
        profile.validate()
        self.profiles[serial] = profile
        self.serial = serial

    def to_dict(self) -> dict:
        return {
            "version": VERSION,
            "adb": self.adb,
            "serial": self.serial,
            "profiles": {serial: p.to_dict() for serial, p in self.profiles.items()},
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        if not isinstance(d, dict):
            raise ConfigError(f"config 顶层应为对象，实际 {type(d).__name__}")
        serial = str(d.get("serial") or MUMMU_SERIAL)
        profiles: dict[str, DeviceProfile] = {}
        for name, raw in (d.get("profiles") or {}).items():
            try:
                profiles[str(name)] = DeviceProfile.from_dict(raw)
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigError(f"设备 {name} 的校准值读不出来：{exc}") from exc
        if not profiles and isinstance(d.get("profile"), dict):
            profiles[serial] = DeviceProfile.from_dict(d["profile"])
        options = d.get("options") or {}
        if not isinstance(options, dict):
            raise ConfigError(f"options 应为对象，实际 {type(options).__name__}")
        return cls(
            adb=str(d.get("adb", "")), serial=serial, profiles=profiles, options=dict(options)
        )


def load(path: Path | None = None) -> Config:
    """缺文件返回默认 Config，不抛异常；文件坏了抛 ConfigError（不静默重置校准）。"""
    target = Path(path) if path is not None else default_path()
    if not target.is_file():
        return Config()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{target} 不是合法 JSON：{exc}") from exc
    config = Config.from_dict(raw)
    for serial, profile in config.profiles.items():
        try:
            profile.validate()
        except ConfigError as exc:
            raise ConfigError(f"设备 {serial} 的校准值不合法：{exc}") from exc
    return config


def save(config: Config, path: Path | None = None) -> Path:
    """校验后整体写盘（先写临时文件再替换，避免半截文件）。返回写入路径。"""
    for serial, profile in config.profiles.items():
        try:
            profile.validate()
        except ConfigError as exc:
            raise ConfigError(f"设备 {serial} 的校准值不合法：{exc}") from exc
    target = Path(path) if path is not None else default_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(target)
    return target
