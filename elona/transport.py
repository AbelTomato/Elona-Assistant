"""ADB 通道：唯一允许触碰模拟器的地方。

约束：
- 每个动作前后都要能回答“游戏还在前台吗”。
- 不用固定 sleep 等界面，用帧差稳定判定（wait_stable）。
- 所有 adb 调用带超时，超时即中止而不是继续点。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

MUMMU_SERIAL = "127.0.0.1:16416"
GAME_PACKAGES = ("com.leiting.elona2.bilibili", "com.leiting.elona.m4399")
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

_ACTIVITY_RE = re.compile(r"mResumedActivity.*?([A-Za-z0-9_.]+)/")
_FOCUS_RE = re.compile(r"mCurrentFocus=Window\{\S+ \S+ ([A-Za-z0-9_.]+)/")

_MUMU_CANDIDATES = (
    "C:/Program Files/Netease/MuMuPlayer-12.0/shell/adb.exe",
    "C:/Program Files/Netease/MuMu Player 12/shell/adb.exe",
    "D:/Program Files/Netease/MuMuPlayer-12.0/shell/adb.exe",
    "D:/Program Files/Netease/MuMu Player 12/shell/adb.exe",
    "C:/Program Files/Netease/MuMuX/shell/adb.exe",
)


class AdbError(RuntimeError):
    """ADB 调用失败 / 超时 / 设备未连接。"""


def find_adb(explicit: str | Path | None = None) -> Path:
    """按 显式路径 → ELONA_ADB → PATH → MuMu 安装目录 → ANDROID_HOME 找 adb。"""
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise AdbError(f"指定的 adb 不存在：{path}")
        return path

    if env := os.environ.get("ELONA_ADB"):
        if Path(env).is_file():
            return Path(env)

    if found := shutil.which("adb"):
        return Path(found)

    for candidate in _MUMU_CANDIDATES:
        if Path(candidate).is_file():
            return Path(candidate)

    sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    if sdk and (sdk_adb := Path(sdk) / "platform-tools" / "adb.exe").is_file():
        return sdk_adb

    raise AdbError("找不到 adb：请用 --adb 指定，或把 adb 加入 PATH")


class Adb:
    def __init__(
        self, path: str | Path, serial: str = MUMMU_SERIAL, *, timeout: float = 8.0
    ) -> None:
        self.path = Path(path)
        self.serial = serial
        self.timeout = timeout

    def _exec(self, args: list[str], *, timeout: float | None = None, binary: bool = False):
        cmd = [str(self.path), *args]
        try:
            done = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout or self.timeout,
                text=not binary,
                creationflags=NO_WINDOW,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"adb 超时（{timeout or self.timeout}s）：{' '.join(args)}") from exc
        except OSError as exc:
            raise AdbError(f"adb 无法执行：{self.path}（{exc}）") from exc

        if done.returncode != 0:
            err = done.stderr
            if isinstance(err, bytes):
                err = err.decode("utf-8", "replace")
            raise AdbError(
                f"adb 失败（{done.returncode}）：{' '.join(args)}\n{(err or '').strip()}"
            )
        return done.stdout

    def run(self, *args: str, timeout: float | None = None) -> str:
        """执行一次 adb 命令，返回 stdout 文本；失败抛 AdbError。"""
        return str(self._exec(list(args), timeout=timeout))

    def _shell(self, *args: str, timeout: float | None = None) -> str:
        return self.run("-s", self.serial, "shell", *args, timeout=timeout)

    def connect(self) -> None:
        """connect + get-state 双重确认。"""
        if ":" in self.serial:
            self.run("connect", self.serial)
        state = self.run("-s", self.serial, "get-state").strip()
        if state != "device":
            raise AdbError(f"设备 {self.serial} 状态异常：{state or '空'}")

    def devices(self) -> list[tuple[str, str]]:
        """`adb devices` → [(serial, state)]。跳过 daemon 启动等非设备行。"""
        found: list[tuple[str, str]] = []
        for line in self.run("devices").splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] in {"device", "offline", "unauthorized"}:
                found.append((parts[0], parts[1]))
        return found

    def foreground(self) -> str | None:
        """当前前台包名，读 dumpsys activity activities。"""
        dump = self._shell("dumpsys", "activity", "activities")
        for pattern in (_ACTIVITY_RE, _FOCUS_RE):
            if match := pattern.search(dump):
                return match.group(1)
        return None

    def verify_game(self) -> None:
        """游戏不在前台就抛 AdbError（上层转暂停）。"""
        package = self.foreground()
        if package is None:
            raise AdbError("读不到前台应用，拒绝操作")
        if package not in GAME_PACKAGES:
            raise AdbError(f"前台是 {package}，不是游戏；拒绝点击")

    def screenshot(self) -> np.ndarray:
        """exec-out screencap -p → BGR ndarray。"""
        raw = self._exec(["-s", self.serial, "exec-out", "screencap", "-p"], binary=True)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise AdbError(f"截图解码失败（{len(raw)} 字节）")
        return image

    def tap(self, x: int, y: int) -> None:
        self._shell("input", "tap", str(int(x)), str(int(y)))

    def swipe(self, start: tuple[int, int], end: tuple[int, int], ms: int = 200) -> None:
        self._shell(
            "input",
            "swipe",
            str(int(start[0])),
            str(int(start[1])),
            str(int(end[0])),
            str(int(end[1])),
            str(int(ms)),
        )

    def wait_stable(
        self,
        previous: np.ndarray | None = None,
        *,
        timeout: float = 3.0,
        threshold: float = 2.0,
        interval: float = 0.15,
    ) -> np.ndarray:
        """轮询截图直到帧间平均差低于 threshold，返回稳定帧；超时抛 AdbError。"""
        deadline = time.monotonic() + timeout
        baseline = previous
        while time.monotonic() < deadline:
            current = self.screenshot()
            if baseline is not None and frame_delta(baseline, current) < threshold:
                return current
            baseline = current
            time.sleep(interval)
        raise AdbError(f"画面在 {timeout}s 内未稳定（阈值 {threshold}）")


def resolve_serial(adb: Adb, requested: str = "") -> str:
    """定串号：显式给就用；没给就要求**恰好一台**在线设备。

    不猜：0 台或多台都抛 AdbError 并列出候选，让调用方去指定，避免把动作发到
    另一个模拟器上。
    """
    if requested:
        return requested
    online = [serial for serial, state in adb.devices() if state == "device"]
    if len(online) == 1:
        return online[0]
    if not online:
        raise AdbError("没有在线设备：先启动模拟器（adb devices 为空）")
    raise AdbError(f"有 {len(online)} 台在线设备，请用 --serial 指定：{', '.join(online)}")


def frame_delta(a: np.ndarray, b: np.ndarray) -> float:
    """两帧的平均绝对差（灰度）。尺寸不同视为完全不稳定。"""
    if a.shape != b.shape:
        return float("inf")
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    return float(np.mean(cv2.absdiff(ga, gb)))
