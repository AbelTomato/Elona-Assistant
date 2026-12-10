"""模板自检：给定若干截图，跑全量模板，输出分数表。

用途有三个：
- 换游戏版本后，一眼看出哪些模板失效。
- 调阈值时，看每个模板的分数余量（命中分 - 阈值）。
- CI 里只做配置与图片的一致性校验（`--list`），不依赖截图。

输出：控制台表格 + 可选 CSV。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

REQUIRED_KEYS = ("file", "search")
DEFAULT_THRESHOLD = 0.9
_IMAGES = (".png", ".jpg", ".jpeg")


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


def _expand(frames: list[Path]) -> list[Path]:
    """目录展开成 png/jpg 列表，其他路径原样保留。"""
    out: list[Path] = []
    for path in frames:
        if path.is_dir():
            out.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in _IMAGES))
        else:
            out.append(path)
    return out


def run(frames: list[Path], assets: Path, out_csv: Path | None = None) -> int:
    """跑全量模板，输出分数表。返回在所有帧上都没过阈值的模板数量。"""
    paths = _expand(frames)
    if not paths:
        print("没有可用截图", file=sys.stderr)
        return 1

    # 延迟导入：--list 走 CI 时不装 numpy/cv2
    import cv2

    from elona.geometry import Frame, GeometryError
    from elona.vision import TemplateError, Templates

    try:
        templates = Templates(assets).load()
    except TemplateError as exc:
        print(f"模板装载失败：{exc}", file=sys.stderr)
        return 1

    scores: dict[str, list[float]] = {name: [] for name in templates.specs}
    used: list[str] = []
    started = time.perf_counter()

    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"  ! 读不出来，跳过：{path}")
            continue
        try:
            frame = Frame.capture(image)
        except GeometryError as exc:
            print(f"  ! 视口定位失败，跳过 {path.name}：{exc}")
            continue
        used.append(path.name)
        for name in templates.specs:
            hit = templates.best(frame, name)
            scores[name].append(hit.score if hit else -1.0)

    if not used:
        print("所有截图都无法定位视口，无法自检", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - started
    rows = []
    for name, spec in templates.specs.items():
        series = scores[name]
        best = max(series) if series else -1.0
        rows.append((name, spec.threshold, best, series.index(best) if series else -1))
    rows.sort(key=lambda r: r[2] - r[1])

    failing = [r for r in rows if r[2] < r[1]]
    print(f"截图 {len(used)} 张，模板 {len(rows)} 条，耗时 {elapsed:.1f}s")
    print(f"{'模板':<30}{'阈值':>6}{'最高分':>9}{'帧':>4}  状态")
    for name, threshold, best, index in rows:
        mark = "ok" if best >= threshold else "失效"
        print(f"{name:<30}{threshold:>6.2f}{best:>9.3f}{index:>4}  {mark}")

    tight = [r for r in rows if 0 <= r[2] - r[1] < 0.02]
    if tight:
        print("余量不足 0.02：" + "、".join(r[0] for r in tight))
    print(f"通过 {len(rows) - len(failing)} 条，失效 {len(failing)} 条（{', '.join(used)}）")

    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["template", "threshold", "best_score", "frame", "status"])
            for name, threshold, best, index in rows:
                status = "ok" if best >= threshold else "fail"
                writer.writerow([name, f"{threshold:.2f}", f"{best:.4f}", used[index], status])
        print(f"CSV 已写入 {out_csv}")

    return len(failing)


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
