"""模板自检：给定若干截图，跑全量模板，输出分数表。

用途有两个：
- 换游戏版本后，一眼看出哪些模板失效。
- 调阈值时，看每个模板的分数余量（命中分 - 阈值）。

输出：控制台表格 + 可选 CSV。
"""

from __future__ import annotations

import argparse
from pathlib import Path


def run(frames: list[Path], assets: Path, out_csv: Path | None = None) -> int:
    """返回失效模板数量（分数 < 阈值）。"""
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 模板自检")
    parser.add_argument("frames", nargs="+", help="截图路径或目录")
    parser.add_argument("--assets", default="assets", help="资产目录（含 templates.json）")
    parser.add_argument("--csv", default=None, help="导出 CSV 路径")
    args = parser.parse_args(argv)
    return run([Path(p) for p in args.frames], Path(args.assets),
               Path(args.csv) if args.csv else None)


if __name__ == "__main__":
    raise SystemExit(main())
