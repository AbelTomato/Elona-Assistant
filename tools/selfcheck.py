"""模板自检：给定若干截图，跑全量模板，输出分数表。

用途有三个：
- 换游戏版本后，一眼看出哪些模板失效。
- 调阈值时，看每个模板的分数余量（命中分 - 阈值）。
- CI 里只做配置与图片的一致性校验（`--list`），不依赖截图。

输出：控制台表格 + 可选 CSV。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED_KEYS = ("file", "search")
DEFAULT_THRESHOLD = 0.9


def list_assets(assets: Path) -> int:
    """校验 templates.json 每条配置都有对应图片，且字段合法。返回问题条目数。

    不 import cv2 / numpy：CI 只需要读 JSON 与文件系统。
    """
    spec_path = assets / "templates.json"
    if not spec_path.exists():
        print(f"缺少模板配置：{spec_path}", file=sys.stderr)
        return 1
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    template_dir = assets / "templates"
    problems: list[str] = []
    warnings: list[str] = []

    for name, entry in spec.items():
        missing = [k for k in REQUIRED_KEYS if k not in entry]
        if missing:
            problems.append(f"{name}: 缺少字段 {missing}")
            continue

        image = template_dir / entry["file"]
        if not image.exists():
            problems.append(f"{name}: 图片不存在 {image.name}")

        mask = entry.get("mask_file")
        if mask and not (template_dir / mask).exists():
            problems.append(f"{name}: 掩膜不存在 {mask}")

        box = entry["search"]
        if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
            problems.append(f"{name}: search 矩形非法 {box}")

        if "threshold" not in entry:
            warnings.append(f"{name}: 未写 threshold，按默认 {DEFAULT_THRESHOLD} 处理")
        elif not 0.5 <= float(entry["threshold"]) <= 1.0:
            problems.append(f"{name}: threshold 越界 {entry['threshold']}")

    referenced = {e["file"] for e in spec.values() if "file" in e}
    referenced |= {e["mask_file"] for e in spec.values() if e.get("mask_file")}
    unused = {p.name for p in template_dir.glob("*.png")} - referenced

    print(f"模板配置 {len(spec)} 条，目录图片 {len(list(template_dir.glob('*.png')))} 张")
    if unused:
        print(f"未被引用的图片 {len(unused)} 张：{', '.join(sorted(unused)[:10])}")

    for line in warnings:
        print(f"  ! {line}")
    for line in problems:
        print(f"  ✗ {line}")
    print(f"通过 {len(spec) - len(problems)} 条，问题 {len(problems)} 条")
    return len(problems)


def run(frames: list[Path], assets: Path, out_csv: Path | None = None) -> int:
    """返回失效模板数量（分数 < 阈值）。"""
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 模板自检")
    parser.add_argument("frames", nargs="*", help="截图路径或目录")
    parser.add_argument("--assets", default="assets", help="资产目录（含 templates.json）")
    parser.add_argument("--csv", default=None, help="导出 CSV 路径")
    parser.add_argument(
        "--list", action="store_true", help="只校验配置与图片一致性，不需要截图（CI 用）"
    )
    args = parser.parse_args(argv)
    assets = Path(args.assets)
    if args.list:
        return 1 if list_assets(assets) else 0
    if not args.frames:
        parser.error("需要截图路径，或使用 --list 只做配置校验")
    return run([Path(p) for p in args.frames], assets, Path(args.csv) if args.csv else None)


if __name__ == "__main__":
    raise SystemExit(main())
