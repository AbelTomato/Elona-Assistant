"""回放入口：用当前代码重跑录制样本，逐帧比对读数与动作。

真正的比对逻辑在 `elona.replay.replay_sample`；这里只做参数解析、进度与结果打印。

退出码：0 = 全部一致；1 = 有差异/有错误；2 = 样本目录或资产有问题。

用法：

    python -m tools.replay runs/2026-12-10-city
    python -m tools.replay runs/dungeon --limit 20 --stop-on-diff
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 回放")
    parser.add_argument("sample", help="样本目录，例如 runs/first-dungeon-run")
    parser.add_argument("--assets", default="assets", help="资产目录（含 templates.json）")
    parser.add_argument("--limit", type=int, default=0, help="最多回放多少帧，0 为全部")
    parser.add_argument("--stop-on-diff", action="store_true", help="首帧不一致即停止")
    parser.add_argument(
        "--recheck-viewport",
        action="store_true",
        help="逐帧重检测视口（默认用样本存档值）；验几何改动时用",
    )
    parser.add_argument("--quiet", action="store_true", help="不打印逐帧进度")
    args = parser.parse_args(argv)

    from elona.record import RecordError
    from elona.replay import replay_sample
    from elona.vision import TemplateError

    if args.limit < 0:
        parser.error("--limit 不能为负")

    started = time.monotonic()

    def progress(done: int, total: int) -> None:
        if args.quiet:
            return
        if done % 10 == 0 or done == total:
            rate = (time.monotonic() - started) / done
            print(f"\r[{done:4d}/{total}] {rate:.2f}s/帧", end="", flush=True)

    try:
        report = replay_sample(
            Path(args.sample),
            assets=Path(args.assets),
            limit=args.limit or None,
            stop_on_diff=args.stop_on_diff,
            recheck_viewport=args.recheck_viewport,
            progress=progress,
        )
    except (RecordError, TemplateError) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        print()
    print(report.summary())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
