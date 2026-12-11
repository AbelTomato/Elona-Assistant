"""录制入口：跑一轮真实流程，把原始截图与每帧读数落盘。

真正的落盘逻辑在 `elona.record.Recorder`；这里只做命令行与循环编排。

现在还不能自己产生动作（策略层是 P3），所以录的是**观察样本**：你手动玩，
它按间隔抓帧并记录 `Observation`（`action` 为 null）。这批样本足够做感知回归与
阈值调参；等 P3 有策略了，同一条命令会带上动作重录。

用法：

    python -m tools.record --name 2026-12-10-city --interval 1.0
    python -m tools.record --name dungeon --phase enter --max-frames 200

Ctrl+C 结束，meta.json 会补上 `frames` 与 `complete`。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from elona.geometry import Viewport

DEFAULT_ROOT = "runs"


def _resolve_viewport(
    raw: str, config, serial: str, parser: argparse.ArgumentParser
) -> Viewport | None:
    """定这一轮的视口：命令行优先，其次 config，都没有才交给逐帧检测。

    逐帧检测靠亮度找黑边，暗场景的底部会被误判成黑边（同一窗口测出过 1051/1080
    两个值）。录制要的是稳定坐标，所以有存档就固定用存档。
    """
    from elona.geometry import Viewport

    if raw:
        try:
            nums = [int(part) for part in raw.replace("x", ",").split(",")]
        except ValueError:
            parser.error("--viewport 需要 x,y,w,h 四个整数")
        if len(nums) != 4:
            parser.error("--viewport 需要 x,y,w,h 四个整数")
        return Viewport(*nums)
    profile = config.profiles.get(serial)
    return profile.viewport if profile is not None else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 录制")
    parser.add_argument("--name", required=True, help="样本名，落盘到 runs/<name>/")
    parser.add_argument("--adb", default="", help="adb.exe 路径，留空自动查找")
    parser.add_argument("--serial", default="", help="设备串号，留空取唯一在线设备")
    parser.add_argument("--assets", default="assets", help="资产目录（含 templates.json）")
    parser.add_argument("--config", default=None, help="config.json 路径，默认仓库根目录")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="样本根目录")
    parser.add_argument("--interval", type=float, default=1.0, help="抓帧间隔（秒）")
    parser.add_argument("--max-frames", type=int, default=600, help="最多录多少帧，0 为不限")
    parser.add_argument("--phase", default="unknown", help="阶段提示（决定查哪些模板）")
    parser.add_argument(
        "--viewport",
        default="",
        help="固定视口 x,y,w,h；留空则从 config 取，都没有才每帧检测",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖同名样本")
    args = parser.parse_args(argv)

    from elona import config as config_mod
    from elona.geometry import Frame, GeometryError
    from elona.record import Recorder, RecordError, templates_digest
    from elona.transport import Adb, AdbError, find_adb, resolve_serial
    from elona.vision import PHASES, TemplateError, Templates, Vision

    if args.max_frames < 0:
        parser.error("--max-frames 不能为负")
    if args.phase not in PHASES and args.phase != "unknown":
        print(f"! 阶段 {args.phase} 不在六相里，按 PROBE 兜底采样")

    try:
        config = config_mod.load(Path(args.config) if args.config else None)
        adb = Adb(find_adb(args.adb or config.adb), "placeholder")
        serial = resolve_serial(adb, args.serial)
        adb.serial = serial
        adb.connect()
        adb.verify_game()
        templates = Templates(Path(args.assets)).load()
    except (AdbError, TemplateError, config_mod.ConfigError) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 1

    vision = Vision(templates)
    fixed_view = _resolve_viewport(args.viewport, config, serial, parser)
    if fixed_view is not None:
        print(f"固定视口 {fixed_view.x},{fixed_view.y},{fixed_view.w}x{fixed_view.h}（不逐帧检测）")
    recorder = Recorder(Path(args.root), args.name, overwrite=args.overwrite)
    try:
        recorder.open(
            {
                "name": args.name,
                "serial": serial,
                "adb": str(adb.path),
                "phase": args.phase,
                "interval": args.interval,
                "templates_sha256": templates_digest(Path(args.assets)),
                "templates": len(templates),
            }
        )
    except RecordError as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"录制到 {recorder.dir}｜阶段 {args.phase}｜间隔 {args.interval}s｜"
        f"上限 {args.max_frames or '不限'} 帧｜Ctrl+C 结束"
    )
    started = time.monotonic()
    skipped = 0
    try:
        while args.max_frames == 0 or recorder.count < args.max_frames:
            tick = time.monotonic()
            try:
                image = adb.screenshot()
            except AdbError as exc:
                skipped += 1
                print(f"! 截图失败：{exc}")
                time.sleep(args.interval)
                continue
            try:
                frame = Frame.capture(image, fixed_view)
            except GeometryError as exc:
                # 加载中/黑屏：不录，也不猜。连续失败说明画面结构变了，交给自检
                skipped += 1
                if skipped % 10 == 1:
                    print(f"! 视口定位失败（已跳过 {skipped} 次）：{exc}")
                time.sleep(args.interval)
                continue
            if recorder.count == 0:
                h, w = image.shape[:2]
                recorder.update_meta(
                    screen=[w, h],
                    viewport=frame.viewport.to_dict(),
                    canvas=[frame.logical_w, 900],
                )
            obs = vision.see(frame, phase_hint=args.phase)
            index = recorder.add(image, obs, None)
            if index % 10 == 0 or index == 1:
                hits = sum(len(v) for v in obs.hits.values())
                elapsed = time.monotonic() - started
                print(f"[{index:4d}] 命中 {hits:2d} 条｜{elapsed / index:.2f}s/帧")
            remain = args.interval - (time.monotonic() - tick)
            if remain > 0:
                time.sleep(remain)
    except KeyboardInterrupt:
        print("\n收到中断，收尾中…")
    finally:
        sample = recorder.close()

    elapsed = time.monotonic() - started
    print(f"结束：{recorder.count} 帧（跳过 {skipped} 次）｜{elapsed:.1f}s｜{sample}")
    if recorder.count == 0:
        print("一帧都没录到：确认游戏在前台且画面不是加载中", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
