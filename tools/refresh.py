"""刷新确认框采集：把「只打开、不确认」那一步的截图变成模板草稿。

链路终点是 `policy._refresh_warning`：确认框一弹出来就 `pause` 留证（刷新次数不可逆，
确认键留给人）。这张截图不是失败记录，是**采集样本**——本工具负责把它拆成三样东西：

1. 整帧 → `runs/harvest/refresh/frames/frame_XXXX.png`，`tools.harvest --review refresh`
   能直接拿它评分；
2. 确认框区域 → `runs/harvest/refresh/dialog.png` + 一张缩放预览，用来圈按钮；
3. 框内**绿色按钮候选**（色相/面积筛连通块）→ 打印成截图坐标，直接喂
   `--box x1,y1,x2,y2`，不用手工对像素。

**不写 `assets/templates.json`**：那里是上过验证表的资产，工具自动追加等于放未校验
数据进生产索引。确认按钮这一版也**不参与决策**（`MISSING["refresh"]` 仍是缺口），
采到之后要先 `--review` 看过区分度再合并。

用法：

    # 取 runs/evidence 里最新一次留证
    python -m tools.refresh

    # 指定哪一次
    python -m tools.refresh --evidence runs/evidence/20261213-194500-pause

    # 拿一张单独的截图（要自己给视口，否则按亮度检测）
    python -m tools.refresh --screen runs/_probe/shot.png --viewport 0,0,2560,1080
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from elona.geometry import CANVAS_H, Frame, GeometryError, Viewport
from elona.harvest import (
    FRAME_DIR,
    HarvestError,
    frame_name,
    load_image,
    save_image,
)
from elona.vision import TemplateError, Templates

EVIDENCE_DIR = Path("runs/evidence")
HARVEST_ROOT = Path("runs/harvest")
PHASE = "refresh"

# 锚点优先级：确认框的标题行（`refresh_warning`）最精确，其次是神像面板标题。
# 神像分南北两座（天之荷鲁斯 / 地之欧巴德斯），标题模板是两条，但版面一样，共用面板展开量。
ANCHORS = ("refresh_warning", "refresh_title_north", "refresh_title")
MIN_ANCHOR = 0.80  # 低于这个分就不当锚点用，宁可不裁

# 对话框相对锚点的展开量（逻辑像素）。真机实测（2026-12-13）：标题 `refresh_warning`
# 在逻辑 y 398..429，两颗按钮在 y 599..682，所以下方留 320 正好把按钮圈进来、又不把
# 地图右下角那两个刷新/列表按钮带进来（它们在 y 760 以下，带进来会污染候选表）。
WARNING_PAD = (-260, -30, 260, 320)
TITLE_PAD = (-120, -40, 400, 700)

# 绿色按钮：H 37–44、S ≥ 130、V ≥ 80（`worldmap_confirm` / `auto_confirm` 实测中位数
# H41 S146 V154，亮边到 243）。只用来"圈候选"，不参与判定，放宽一点没关系。
GREEN_LO = (33, 90, 60)
GREEN_HI = (52, 255, 255)
GREEN_MIN_AREA = 1200  # 一颗 134×54 的按钮约 7k 像素，半填充也远超这个
GREEN_MIN_SIDE = (40, 20)
PREVIEW_SIDE = 1280


def _fail(message: str) -> int:
    print(message)
    return 2


def latest_evidence(root: Path) -> Path | None:
    """最新一次带截图的留证目录。按目录名排序即可：名字是 `时间戳-停因`。"""
    if not root.is_dir():
        return None
    dirs = [p for p in root.iterdir() if (p / "screen.png").is_file()]
    return max(dirs, key=lambda p: p.name) if dirs else None


def read_state(evidence: Path) -> dict:
    path = evidence / "state.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def frame_of(image: np.ndarray, viewport_raw) -> Frame:
    """视口优先用留证里记的那个：中途重检测会让坐标整帧漂，回放必须钉死。"""
    viewport = None
    if viewport_raw and len(viewport_raw) == 4:
        viewport = Viewport(*(int(v) for v in viewport_raw))
    return Frame.capture(image, viewport)


def _clamp(box: tuple[int, int, int, int], frame: Frame) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), frame.logical_w))
    x2 = max(x1 + 8, min(int(x2), frame.logical_w))
    y1 = max(0, min(int(y1), CANVAS_H))
    y2 = max(y1 + 8, min(int(y2), CANVAS_H))
    return x1, y1, x2, y2


def anchor_hit(frame: Frame, templates: Templates, state: dict):
    """确认框/面板标题的命中框。先看留证里的读数，再现场匹配一遍做兜底。"""
    for name in ANCHORS:
        saved = (state.get("hits") or {}).get(name) or []
        if saved:
            best = max(saved, key=lambda h: h.get("score", 0))
            if best.get("score", 0) >= MIN_ANCHOR:
                return name, float(best["score"]), tuple(best["box"])
        hit = templates.best(frame, name)
        if hit is not None and hit.score >= MIN_ANCHOR:
            return name, hit.score, hit.box
    return None, 0.0, None


def dialog_box(
    frame: Frame, name: str, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    pad = WARNING_PAD if name == "refresh_warning" else TITLE_PAD
    return _clamp((box[0] + pad[0], box[1] + pad[1], box[2] + pad[2], box[3] + pad[3]), frame)


def green_candidates(
    frame: Frame, region: tuple[int, int, int, int]
) -> list[tuple[tuple[int, int, int, int], int]]:
    """框内绿色连通块 → [(逻辑框, 面积)]，按面积降序。

    只作候选：真按钮、按钮上的高光、甚至背景里的绿色地形都可能进来，所以不自动裁、
    不自动命名——由人看图选一个框，再交给 `tools.harvest --box`。
    """
    x1, y1, x2, y2 = region
    crop = frame.logical[y1:y2, x1:x2]
    if crop.size == 0:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(GREEN_LO), np.array(GREEN_HI))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    found: list[tuple[tuple[int, int, int, int], int]] = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < GREEN_MIN_AREA or w < GREEN_MIN_SIDE[0] or h < GREEN_MIN_SIDE[1]:
            continue
        found.append(((int(x) + x1, int(y) + y1, int(x + w) + x1, int(y + h) + y1), int(area)))
    return sorted(found, key=lambda item: -item[1])


def _shrink(image: np.ndarray, side: int = PREVIEW_SIDE) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) <= side:
        return image
    k = side / max(h, w)
    return cv2.resize(image, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)


def _next_frame(frames: Path) -> Path:
    indices = []
    for path in frames.glob("frame_*.png"):
        tail = path.stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            indices.append(int(tail))
    return frames / frame_name(max(indices, default=0) + 1)


def collect(
    evidence: Path | None,
    *,
    screen: Path | None,
    viewport_raw: list[int] | None,
    root: Path,
    assets: Path,
    with_ocr: bool,
) -> int:
    if screen is not None:
        if not screen.is_file():
            return _fail(f"截图不存在：{screen}")
        image = load_image(screen)
        state: dict = {}
        source = screen
    else:
        if evidence is None:
            return _fail(f"{EVIDENCE_DIR} 里没有带截图的留证：先跑一次，让策略在刷新框那里停下")
        image = load_image(evidence / "screen.png")
        state = read_state(evidence)
        source = evidence / "screen.png"
        if not state.get("hits", {}).get("refresh_warning"):
            print("! 这张留证里没有 refresh_warning 命中：可能停在了别处，仍按锚点兜底尝试")

    if viewport_raw is None and state.get("viewport"):
        viewport_raw = [int(v) for v in state["viewport"]]
    try:
        frame = frame_of(image, viewport_raw)
    except GeometryError as exc:
        return _fail(f"视口定位失败：{exc}")

    try:
        templates = Templates(assets).load()
    except TemplateError as exc:
        return _fail(f"资产加载失败：{exc}")

    name, score, box = anchor_hit(frame, templates, state)
    if box is None:
        return _fail(
            "这张图里既没有刷新确认框（refresh_warning）也没有面板标题（refresh_title）："
            "确认它确实停在刷新链路上"
        )

    dialog = dialog_box(frame, name, box)
    phase_dir = root / PHASE
    frames = phase_dir / FRAME_DIR
    frames.mkdir(parents=True, exist_ok=True)

    frame_path = _next_frame(frames)
    save_image(frame_path, image)
    crop = frame.crop_logical(dialog)
    dialog_path = save_image(phase_dir / "dialog.png", crop)
    preview = save_image(phase_dir / "preview_dialog.png", _shrink(crop))

    print(f"来源 {source}")
    print(
        f"画布 {frame.logical_w}×{CANVAS_H}（extra_w={frame.extra_w}）· 视口 {frame.viewport.to_dict()}"
    )
    print(f"锚点 {name} {score:.3f} box={list(box)}")
    print(f"对话框 {list(dialog)}（逻辑坐标）")
    print(f"帧 {frame_path}")
    print(f"裁图 {dialog_path}")
    print(f"预览 {preview}")

    if with_ocr:
        from elona.ocr import Ocr

        reader = Ocr()
        if reader.available():
            words = reader.read(frame.logical, box=dialog)
            text = " | ".join(word.text for word in words)
            print(f"文字 {text or '（没读到）'}")
        else:
            print('! 没装 OCR（python -m pip install -e ".[ocr]"）')

    candidates = green_candidates(frame, dialog)
    if not candidates:
        print("\n框内没找到绿色按钮候选：按钮可能不是绿色，或者锚点展开的方向要调（`WARNING_PAD`）")
        return 1

    print("\n绿色按钮候选（截图坐标，可直接喂 --box）：")
    print(f"{'#':<3}{'截图 box':<28}{'逻辑 center':<18}{'面积':>8}")
    for index, (logical, area) in enumerate(candidates, start=1):
        d1 = frame.to_device((logical[0], logical[1]))
        d2 = frame.to_device((logical[2], logical[3]))
        center = ((logical[0] + logical[2]) // 2, (logical[1] + logical[3]) // 2)
        print(f"{index:<3}{f'{d1[0]},{d1[1]},{d2[0]},{d2[1]}':<28}{str(center):<18}{area:>8}")

    first = candidates[0][0]
    d1 = frame.to_device((first[0], first[1]))
    d2 = frame.to_device((first[2], first[3]))
    print("\n下一步（框错了就换上面另一行的坐标）：")
    print(
        f"  python -m tools.harvest --phase {PHASE} \\\n"
        f"      --frame {frame_path.name} --name refresh_confirm \\\n"
        f"      --box {d1[0]},{d1[1]},{d2[0]},{d2[1]}"
    )
    print(f"  python -m tools.harvest --review {PHASE} --truth 1")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 刷新确认框采集")
    parser.add_argument("--evidence", default="", help="留证目录；留空取最新一次")
    parser.add_argument("--screen", default="", help="直接用一张截图（要配 --viewport）")
    parser.add_argument("--viewport", default="", help="视口 x,y,w,h；留空取留证里记的")
    parser.add_argument("--root", default=str(HARVEST_ROOT), help="草稿与会话输出目录")
    parser.add_argument("--assets", default="assets", help="资产目录")
    parser.add_argument("--ocr", action="store_true", help="顺带把对话框里的字读出来")
    args = parser.parse_args(argv)

    viewport_raw = None
    if args.viewport.strip():
        parts = [p.strip() for p in args.viewport.replace(" ", "").split(",")]
        if len(parts) != 4 or not all(p.lstrip("-").isdigit() for p in parts):
            parser.error("--viewport 要 4 个整数：x,y,w,h")
        viewport_raw = [int(p) for p in parts]

    evidence = Path(args.evidence) if args.evidence else latest_evidence(EVIDENCE_DIR)
    if args.evidence and not Path(args.evidence).is_dir():
        return _fail(f"留证目录不存在：{args.evidence}")

    try:
        return collect(
            evidence,
            screen=Path(args.screen) if args.screen else None,
            viewport_raw=viewport_raw,
            root=Path(args.root),
            assets=Path(args.assets),
            with_ocr=args.ocr,
        )
    except (HarvestError, TemplateError) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
