"""地宫列表读取：把一张截图右侧的列表读成结构化行。

用来做两件事：校准列表区域（`--box`）和看 OCR 到底读成了什么（`--raw`）。主循环里
走的是同一个 `elona.dungeon.read`，这里只多一层命令行与预览图。

用法：

    python -m tools.mapread runs/_probe/worldmap.png
    python -m tools.mapread runs/_probe/worldmap.png --raw
    python -m tools.mapread runs/_probe/worldmap.png --box 1935,180,2195,665 --save runs/_probe/list.png
    python -m tools.mapread runs/_probe/worldmap.png --viewport 0,0,2559,1035

`--box` 是**逻辑坐标**（画布高 900、宽随比例），不是截图像素；不给就用
`elona.dungeon.LIST_BOX` 并按 `extra_w // 2` 随面板居中平移。

退出码：0 全部行读清、1 有读不清的行或一条都没读到、2 图/配置/OCR 有问题。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_CONFIG = None


def _ints(raw: str, count: int, name: str, parser: argparse.ArgumentParser) -> list[int]:
    try:
        nums = [int(part) for part in raw.replace("x", ",").split(",")]
    except ValueError:
        parser.error(f"{name} 需要 {count} 个整数")
    if len(nums) != count:
        parser.error(f"{name} 需要 {count} 个整数")
    return nums


def _parse_box(raw: str, parser: argparse.ArgumentParser) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = _ints(raw, 4, "--box", parser)
    if x2 <= x1 or y2 <= y1:
        parser.error("--box 需要 x1,y1,x2,y2，且 x2>x1、y2>y1")
    return x1, y1, x2, y2


def _annotate(frame, read, path: Path) -> None:
    """画区域与行框，只写 ASCII 序号（Hershey 字体没有中文字形）。"""
    import cv2

    from elona.harvest import save_image

    canvas = frame.logical.copy()
    if read.box is not None:
        cv2.rectangle(canvas, read.box[:2], read.box[2:], (255, 0, 255), 2)
    for index, item in enumerate(read.dungeons, start=1):
        cv2.rectangle(canvas, item.box[:2], item.box[2:], (0, 165, 255), 2)
        cv2.putText(
            canvas,
            str(index),
            (item.box[0], max(12, item.box[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
    save_image(path, canvas)


def run(args, parser: argparse.ArgumentParser):
    """读一张图，返回 (退出码, frame, read)。frame/read 留给 --save 复用，避免二次 OCR。"""
    from elona import config as config_mod
    from elona import dungeon
    from elona.geometry import Frame, GeometryError, Viewport
    from elona.harvest import HarvestError, load_image
    from elona.ocr import MIN_SIDE, Ocr, OcrError

    box = _parse_box(args.box, parser) if args.box else None
    viewport = Viewport(*_ints(args.viewport, 4, "--viewport", parser)) if args.viewport else None

    try:
        image = load_image(Path(args.image))
    except HarvestError as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 2, None, None

    if viewport is None:
        try:
            config = config_mod.load(Path(args.config) if args.config else DEFAULT_CONFIG)
            profile = config.profile
            viewport = profile.viewport if profile is not None else None
        except config_mod.ConfigError as exc:
            print(f"失败：{exc}", file=sys.stderr)
            return 2, None, None

    try:
        frame = Frame.capture(image, viewport)
    except GeometryError as exc:
        print(f"失败：视口定位不了（{exc}）；用 --viewport 指定", file=sys.stderr)
        return 2, None, None

    ocr = Ocr()
    if not ocr.available():
        print('失败：没装 OCR 依赖，执行 python -m pip install -e ".[ocr]"', file=sys.stderr)
        return 2, None, None

    try:
        read = dungeon.read(ocr, frame, box=box, max_gap=args.gap, min_score=args.min_score)
    except OcrError as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 2, None, None

    source = "默认（面板居中，已按 extra_w//2 平移）" if box is None else "--box"
    print(
        f"图 {args.image}｜视口 {frame.viewport.x},{frame.viewport.y},"
        f"{frame.viewport.w}x{frame.viewport.h}｜画布 {frame.logical_w}×900"
        f"（extra_w {frame.extra_w}）"
    )
    print(
        f"列表区域 {read.box}｜来源 {source}｜资产空间默认 {dungeon.LIST_BOX}｜"
        f"行距 {args.gap}｜min_score {args.min_score:.2f}"
    )
    if read.box and min(read.box[2] - read.box[0], read.box[3] - read.box[1]) < MIN_SIDE:
        print(f"! 区域短边小于 {MIN_SIDE}px，OCR 基本检不出字；先把区域放大")

    if read.dungeons:
        print(f"{'#':>2}  {'类型':<4}{'难度':>7}  {'中心':<14}名称")
        for index, item in enumerate(read.dungeons, start=1):
            print(
                f"{index:>2}  {item.kind or '?':<4}{item.level:>7}  {str(item.center):<14}{item.label}"
            )

    if args.raw:
        # 走和 read 一样的预处理，否则打印出来的框跟实际识别用的不是同一份
        words = dungeon.read_words(ocr, frame, read.box, min_score=args.min_score)
        print(f"\n原始文字块 {len(words)} 条：")
        for word in words:
            print(f"  {word.score:.2f}  {str(word.box):<24}{word.text}")

    if read.unreadable:
        print(f"读不清 {len(read.unreadable)} 项：")
        for item in read.unreadable:
            print(f"  {item}")
    if read.ok:
        print(f"读清 {len(read.dungeons)} 行")
        return 0, frame, read
    print("没有完整读清：不据此选地宫、不据此刷新")
    return 1, frame, read


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 地宫列表读取")
    parser.add_argument("image", help="截图路径")
    parser.add_argument("--box", default="", help="列表区域 x1,y1,x2,y2（逻辑坐标）")
    parser.add_argument(
        "--viewport", default="", help="视口 x,y,w,h；留空取 config，再不行逐帧检测"
    )
    parser.add_argument("--config", default=None, help="config.json 路径，默认仓库根目录")
    parser.add_argument("--gap", type=int, default=16, help="行内文字块竖直中心差上限")
    parser.add_argument("--min-score", type=float, default=0.5, help="OCR 置信度下限")
    parser.add_argument("--raw", action="store_true", help="打印原始文字块，校准用")
    parser.add_argument("--save", default="", help="把区域与行框画到这张图上")
    args = parser.parse_args(argv)

    code, frame, read = run(args, parser)
    if args.save and frame is not None and read is not None:
        from elona.harvest import HarvestError

        try:
            _annotate(frame, read, Path(args.save))
            print(f"预览图已写入 {args.save}")
        except (HarvestError, OSError) as exc:
            print(f"! 预览图没写成：{exc}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
