"""主循环入口：接真机跑感知 → 策略 → 点击。

真正的循环在 `elona.runner.Runner`；这里只做参数解析、连接确认、进度打印。

退出码：0 = 跑到步数/时限为止（含 dry-run）；1 = 策略叫停（pause/abort）；
2 = 环境或资产有问题（设备不在线、前台不是游戏、模板加载失败）。

用法：

    # 先只看不点：确认它认得清、算得对
    python -m tools.run --dry-run --steps 30

    # 真跑：点一下、等间隔、再点
    python -m tools.run --steps 200 --interval 800

    # 限时跑，午休时挂一会儿
    python -m tools.run --seconds 1800
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # 只给注解用：--help 不该为了一个类型去加载 numpy/opencv
    from elona.geometry import Viewport


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 主循环")
    parser.add_argument("--assets", default="assets", help="资产目录（含 templates.json）")
    parser.add_argument("--config", default="config.json", help="配置文件（取串号与视口）")
    parser.add_argument("--serial", default="", help="设备串号；默认读配置或自动发现")
    parser.add_argument(
        "--phase",
        default="map",
        help="起始相（map/enter/battle/settle/exit/refresh/ferry/scene/event/wild）",
    )
    parser.add_argument("--steps", type=int, default=0, help="最多走多少步，0 为不限")
    parser.add_argument("--seconds", type=float, default=0.0, help="最多跑多少秒，0 为不限")
    parser.add_argument("--interval", type=int, default=800, help="每步最小间隔（毫秒）")
    parser.add_argument("--rounds", type=int, default=0, help="最多几轮副本，0 为不限")
    parser.add_argument(
        "--picked",
        type=int,
        default=0,
        help="已选中的地宫难度（断在找入口时续跑用；给了就跳过选图，直接找入口）",
    )
    parser.add_argument(
        "--started",
        action="store_true",
        help="续跑用：本轮自动战斗已经开过（断在挂机中时不再点左侧入口）",
    )
    parser.add_argument(
        "--viewport",
        default="",
        help="固定视口 x,y,w,h（截图像素）；不给就用配置，再不行首帧检测",
    )
    parser.add_argument("--dry-run", action="store_true", help="只决策不点击")
    parser.add_argument("--evidence", default="runs/evidence", help="被叫停时的留证目录")
    parser.add_argument("--quiet", action="store_true", help="不打印逐帧进度")
    args = parser.parse_args(argv)

    from elona import config as config_mod
    from elona.geometry import GeometryError
    from elona.ocr import Ocr
    from elona.runner import Limits, Runner
    from elona.transport import Adb, AdbError, find_adb, resolve_serial
    from elona.vision import TemplateError, Templates, Vision

    if args.steps < 0 or args.seconds < 0:
        parser.error("--steps / --seconds 不能为负")
    if args.interval < 0:
        parser.error("--interval 不能为负")

    try:
        config = config_mod.load(Path(args.config))
    except config_mod.ConfigError as exc:
        print(f"配置有问题：{exc}", file=sys.stderr)
        return 2

    adb = Adb(find_adb(), args.serial or config.serial or "placeholder")
    try:
        real = resolve_serial(adb, args.serial or config.serial)
        adb.serial = real
        adb.connect()
        adb.verify_game()
    except AdbError as exc:
        print(f"设备不可用：{exc}", file=sys.stderr)
        return 2

    viewport = _resolve_viewport(args.viewport, config, real, parser)

    try:
        templates = Templates(Path(args.assets)).load()
    except TemplateError as exc:
        print(f"资产加载失败：{exc}", file=sys.stderr)
        return 2

    # 地宫列表只能靠 OCR 读；没装就照常跑模板流程，但 map 相会一直读不到列表
    reader = Ocr()
    has_ocr = reader.available()
    vision = Vision(templates, reader if has_ocr else None)

    if not args.quiet:
        print(f"设备 {real} | 起始相 {args.phase} | 视口 {viewport or '首帧检测'}")
        if args.dry_run:
            print("dry-run：只决策不点击")
        if not has_ocr:
            print('! 没装 OCR（python -m pip install -e ".[ocr]"），地宫列表读不了')

    runner = Runner(
        adb,
        vision,
        limits=Limits(
            interval_ms=args.interval,
            max_steps=args.steps,
            max_seconds=args.seconds,
        ),
        ctx=_start_ctx(args.phase, args.rounds, args.picked, args.started, config, real),
        viewport=viewport,
        dry_run=args.dry_run,
        evidence_dir=Path(args.evidence),
        on_turn=None if args.quiet else _printer(),
    )

    try:
        report = runner.run()
    except GeometryError as exc:
        print(f"几何异常：{exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        print()
    print(report.summary())
    return 0 if report.ok else 1


def _printer():
    def show(turn) -> None:
        action = turn.action
        point = f"{action.point}" if action.point else "-"
        print(
            f"[{turn.index:3d}] {turn.phase:7s} {action.kind:5s} {point:12s} "
            f"{turn.seconds:4.2f}s | {action.note}",
            flush=True,
        )

    return show


def _start_ctx(phase: str, rounds: int, picked: int, started: bool, config, serial: str):
    """起始上下文：校准点与视口从配置读，读不到就用策略默认值。

    `picked` 非 0 表示"这一座已经选好、正在找入口"：续跑时不用再开一次世界地图。
    """
    from elona.policy import PhaseCtx

    profile = config.profiles.get(serial)
    kwargs: dict = {"phase": phase, "max_rounds": rounds}
    if picked > 0:
        kwargs["dungeon_picked"] = True
        kwargs["picked_level"] = picked
    if started:
        kwargs["auto_started"] = True
    if profile is not None and profile.ready:
        kwargs["exit_point"] = tuple(profile.exit_point)
    return PhaseCtx(**kwargs)


def _resolve_viewport(
    raw: str, config, serial: str, parser: argparse.ArgumentParser
) -> Viewport | None:
    """命令行 → 配置 → None（交给 Runner 首帧检测）。视口不能逐帧测，只能定一次。"""
    from elona.geometry import Viewport

    text = raw.strip()
    if not text:
        profile = config.profiles.get(serial)
        if profile is not None and profile.viewport is not None:
            return profile.viewport
        return None
    parts = text.replace(" ", "").split(",")
    if len(parts) != 4:
        parser.error("--viewport 要 4 个数：x,y,w,h")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError:
        parser.error("--viewport 只能是整数：x,y,w,h")
    if w <= 0 or h <= 0:
        parser.error("--viewport 的宽高必须为正")
    return Viewport(x, y, w, h)


if __name__ == "__main__":
    raise SystemExit(main())
