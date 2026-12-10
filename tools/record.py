"""录制入口：跑一轮真实流程，把原始截图与每帧读数落盘。

真正的落盘逻辑在 `elona.record.Recorder`；这里只负责命令行与循环编排。
P2 之前 `Recorder` 是骨架，本入口暂时只打印计划，不产生文件。
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 录制")
    parser.add_argument("--name", required=True, help="样本名，落盘到 runs/<name>/")
    parser.add_argument("--adb", default="", help="adb.exe 路径，留空自动查找")
    parser.add_argument("--serial", default="127.0.0.1:16416")
    parser.add_argument("--max-frames", type=int, default=600, help="最多录多少帧")
    parser.add_argument("--root", default="runs", help="样本根目录")
    args = parser.parse_args(argv)

    from elona.record import Recorder

    target = Path(args.root) / args.name
    print(f"计划写入：{target}")
    if not hasattr(Recorder, "capture_loop"):
        print("录制循环尚未实现（P2 阶段）。当前只有契约：Recorder.open/add/close。")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
