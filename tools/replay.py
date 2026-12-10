"""回放入口：用当前代码重跑录制样本，逐帧比对读数与动作。

真正的比对逻辑在 `elona.replay.replay_sample`；这里只做参数解析与结果打印。
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 回放")
    parser.add_argument("sample", help="样本目录，例如 runs/first-dungeon-run")
    parser.add_argument("--stop-on-diff", action="store_true", help="首帧不一致即停止")
    args = parser.parse_args(argv)

    from elona.replay import replay_sample

    report = replay_sample(Path(args.sample), stop_on_diff=args.stop_on_diff)
    print(report.summary())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
