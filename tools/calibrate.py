"""校准界面：定游戏视口、方向键中心、离开键。

流程：连接设备 → 截一帧 → 自动检测视口（可手动重划）→ 点方向键「上」→
点离开键 → 保存到 config.json。所有点击都在截图坐标上，保存时换算成逻辑坐标约定。
"""

from __future__ import annotations

import argparse


class CalibrationApp:
    """Tkinter 单窗口。画布按缩放显示截图，点击回调记点。"""

    STEPS = ("viewport", "up", "exit")

    def __init__(self, adb_path: str, serial: str) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self.step = 0
        self.points: dict[str, tuple[int, int]] = {}

    def capture(self) -> None:
        raise NotImplementedError

    def auto_viewport(self) -> None:
        """调用 geometry.detect_viewport 并画出候选框。"""
        raise NotImplementedError

    def on_click(self, x: int, y: int) -> None:
        """按 STEPS 顺序记点，画标记，满三项后启用保存。"""
        raise NotImplementedError

    def save(self) -> None:
        raise NotImplementedError

    def run(self) -> None:
        raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 画面/按键校准")
    parser.add_argument("--adb", default="", help="adb.exe 路径，留空自动查找")
    parser.add_argument("--serial", default="127.0.0.1:16416")
    args = parser.parse_args(argv)
    CalibrationApp(args.adb, args.serial).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
