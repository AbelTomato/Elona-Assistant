"""ADB 通道：唯一允许触碰模拟器的地方。

约束：
- 每个动作前后都要能回答“游戏还在前台吗”。
- 不用固定 sleep 等界面，用帧差稳定判定（wait_stable）。
- 所有 adb 调用带超时，超时即中止而不是继续点。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MUMMU_SERIAL = "127.0.0.1:16416"
GAME_PACKAGES = ("com.leiting.elona2.bilibili", "com.leiting.elona.m4399")


class AdbError(RuntimeError):
    """ADB 调用失败 / 超时 / 设备未连接。"""


def find_adb(explicit: str | Path | None = None) -> Path:
    """按 显式路径 → PATH → MuMu 安装目录 → ANDROID_HOME 的顺序找 adb.exe。"""
    raise NotImplementedError


class Adb:
    def __init__(
        self, path: str | Path, serial: str = MUMMU_SERIAL, *, timeout: float = 8.0
    ) -> None:
        self.path = Path(path)
        self.serial = serial
        self.timeout = timeout

    def run(self, *args: str, timeout: float | None = None) -> str:
        """执行一次 adb 命令，返回 stdout 文本；失败抛 AdbError。"""
        raise NotImplementedError

    def connect(self) -> None:
        """connect + get-state 双重确认。"""
        raise NotImplementedError

    def foreground(self) -> str | None:
        """当前前台包名，读 dumpsys activity activities。"""
        raise NotImplementedError

    def verify_game(self) -> None:
        """游戏不在前台就抛 AdbError（上层转暂停）。"""
        raise NotImplementedError

    def screenshot(self) -> np.ndarray:
        """exec-out screencap -p → BGR ndarray。"""
        raise NotImplementedError

    def tap(self, x: int, y: int) -> None:
        raise NotImplementedError

    def swipe(self, start: tuple[int, int], end: tuple[int, int], ms: int = 200) -> None:
        raise NotImplementedError

    def wait_stable(
        self,
        previous: np.ndarray | None = None,
        *,
        timeout: float = 3.0,
        threshold: float = 2.0,
        interval: float = 0.15,
    ) -> np.ndarray:
        """轮询截图直到帧间平均差低于 threshold，返回稳定帧；超时抛 AdbError。"""
        raise NotImplementedError
