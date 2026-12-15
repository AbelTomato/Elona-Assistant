"""采模板：把游戏点到目标界面，抓帧、框按钮、出草稿，事后复核区分度。

两种用法：

- 采：`python -m tools.harvest --phase battle --names auto_confirm`
  开窗口，点到界面后按 `C` 抓帧（每抓一帧都落盘），拖框圈住按钮即落一条草稿。
- 复核：`python -m tools.harvest --review battle --truth 1,2`
  把草稿丢到该相所有已抓的帧上试分，给出真界面 / 其它界面的分离度与建议阈值。

草稿只写 `runs/harvest/`，**不动 `assets/templates.json`**：那里是上过验证表的资产，
工具自动追加等于放未校验数据进生产索引。确认后用 `--show` 打出来的条目手工合并。

窗口文字只用 ASCII：OpenCV highgui 的 Hershey 字体没有中文字形，中文走窗口标题
与控制台，两者都能正常显示。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from elona.geometry import CANVAS_H, Frame, GeometryError, Viewport
from elona.harvest import (
    DRAFTS_FILE,
    FRAME_DIR,
    TEMPLATE_DIR,
    Draft,
    HarvestError,
    build_draft,
    frame_name,
    load_image,
    read_drafts,
    save_image,
    suggest_name,
    suggest_threshold,
    upsert,
    write_drafts,
)
from elona.transport import Adb, AdbError, find_adb, resolve_serial
from elona.vision import PHASES, TemplateError, Templates

WINDOW = "伊洛纳助手 · 采模板"
PREVIEW_SIDE = 1280  # 预览图长边：看图和贴进对话够用，比 2560 原图省事
BAR_H = 78  # 三行提示条
MAX_WINDOW = (1280, 760)
REVIEW_ASSETS = "_review_assets"
TRUE_MARK = "*"
WARN = "!!"


def _screen_size() -> tuple[int, int]:
    """可用屏幕尺寸（Windows）；取不到就按 1920×1080 退。"""
    try:
        import ctypes

        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except (AttributeError, OSError):
        return 1920, 1080


def shrink(image: np.ndarray, *, side: int = PREVIEW_SIDE) -> np.ndarray:
    """长边缩到 `side`：看图够用，也省得回读 2560 原图。"""
    h, w = image.shape[:2]
    if max(h, w) <= side:
        return image
    k = side / max(h, w)
    return cv2.resize(image, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)


def preview(path: Path, dst: Path, *, side: int = PREVIEW_SIDE) -> Path:
    return save_image(dst, shrink(load_image(path), side=side))


def next_index(frames: Path) -> int:
    """帧序号取已有最大值 +1：删过帧也不会撞名覆盖。"""
    indices = []
    for path in frames.glob("frame_*.png"):
        tail = path.stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            indices.append(int(tail))
    return max(indices, default=0) + 1


def latest_frame(frames: Path) -> Path | None:
    files = sorted(frames.glob("*.png"))
    return files[-1] if files else None


def commit_draft(root: Path, draft: Draft, image: np.ndarray) -> Path:
    """草稿图 + `drafts.json` 一起落盘。窗口和命令行共用这一条路径。"""
    save_image(root / TEMPLATE_DIR / draft.file, image)
    drafts = read_drafts(root / DRAFTS_FILE)
    upsert(drafts, draft)
    return write_drafts(root / DRAFTS_FILE, drafts)


class HarvestApp:
    """单窗口：抓帧 → 拖框裁模板 → 落草稿。

    键盘：`C` 抓帧、`S` 打印草稿条目、`Q`/`Esc` 退出。
    鼠标：左键拖框 = 裁一条模板草稿（框太小按误触忽略）。
    """

    def __init__(
        self,
        adb_path: str = "",
        serial: str = "",
        *,
        phase: str = "misc",
        names: list[str] | None = None,
        root: Path = Path("runs/harvest"),
        assets: Path = Path("assets"),
        threshold: float = 0.90,
    ) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self.phase = phase
        self.names = list(names or [])
        self.root = Path(root)
        self.assets = Path(assets)
        self.threshold = threshold

        self.frames_dir = self.root / phase / FRAME_DIR
        self.templates_dir = self.root / TEMPLATE_DIR
        self.drafts_path = self.root / DRAFTS_FILE

        self.templates = Templates(self.assets).load()
        self.adb: Adb | None = None
        self.image: np.ndarray | None = None
        self.frame: Frame | None = None
        self.drafts = read_drafts(self.drafts_path)

        self.frame_count = 0
        self.last_box: tuple[int, int, int, int] | None = None
        self.last_draft: Draft | None = None
        self.hits: list[tuple[str, float]] = []
        self.note = "按 C 抓帧"
        self.width, self.height, self.zoom = 960, 540, 1.0
        self._press: tuple[int, int] | None = None
        self._drag: tuple[int, int] | None = None

    # ---------- 设备 ----------

    def connect(self) -> None:
        self.adb = Adb(find_adb(self.adb_path), self.serial or "placeholder")
        self.serial = resolve_serial(self.adb, self.serial)
        self.adb.serial = self.serial

    def capture(self) -> None:
        """截一帧、存盘、顺带报出该相已知模板的分数（看这界面认不认得出来）。"""
        if self.adb is None:
            raise HarvestError("还没有连接设备")
        self.adb.connect()
        try:
            self.adb.verify_game()
            guard = ""
        except AdbError as exc:
            guard = f"⚠ {exc}；"
        image = self.adb.screenshot()
        try:
            frame = Frame.capture(image)
        except GeometryError as exc:
            self.note = f"{guard}视口定位失败（加载中？）：{exc}"
            return
        self.image, self.frame = image, frame
        self.frame_count += 1
        name = frame_name(self.frame_count)
        save_image(self.frames_dir / name, image)
        self.hits = self._phase_hits()
        self.note = f"{guard}抓帧 {name} → 画布 {frame.logical_w}×{CANVAS_H}"
        self.width, self.height, self.zoom = self._display_size(image.shape)
        cv2.resizeWindow(WINDOW, self.width, self.height + BAR_H)

    def _phase_hits(self) -> list[tuple[str, float]]:
        """当前相采样集在本帧的最高分，降序取前六个——只作参考，不参与决策。"""
        spec = PHASES.get(self.phase)
        if spec is None or self.frame is None:
            return []
        rows = []
        for name in spec.templates:
            hit = self.templates.best(self.frame, name)
            if hit is not None:
                rows.append((name, hit.score))
        rows.sort(key=lambda row: -row[1])
        return rows[:6]

    # ---------- 裁模板 ----------

    def _next_name(self) -> str:
        used = {draft.name for draft in self.drafts}
        for name in self.names:
            if name not in used:
                return name
        return suggest_name(self.phase, used)

    def take(self, box_device: tuple[int, int, int, int]) -> Draft | None:
        """截图框 → 草稿落盘。框不合格只记 note 返回 None。"""
        if self.frame is None:
            self.note = "先按 C 抓一帧"
            return None
        name = self._next_name()
        try:
            draft, image = build_draft(
                self.frame,
                box_device,
                name=name,
                phase=self.phase,
                threshold=self.threshold,
                source=frame_name(self.frame_count),
            )
        except HarvestError as exc:
            self.note = str(exc)
            return None
        commit_draft(self.root, draft, image)
        self.drafts = read_drafts(self.drafts_path)
        self.last_box, self.last_draft = draft.box, draft
        size = f"{image.shape[1]}×{image.shape[0]}"
        self.note = f"{name} {size} search={draft.search}"
        if draft.unique is not None:
            self.note += f" 其它位置最高 {draft.unique:.2f}"
        print(f"[草稿] {name}: {draft.entry()}")
        return draft

    # ---------- 显示 ----------

    def _display_size(self, shape: tuple[int, ...]) -> tuple[int, int, float]:
        h, w = shape[:2]
        screen_w, screen_h = _screen_size()
        limit_w = min(MAX_WINDOW[0], int(screen_w * 0.8))
        limit_h = min(MAX_WINDOW[1], int((screen_h - BAR_H - 80) * 0.92))
        zoom = min(limit_w / w, limit_h / h, 1.0)
        return int(w * zoom), int(h * zoom), zoom

    def _bar_lines(self) -> list[str]:
        used = len(self.drafts)
        head = f"[{self.serial}] {self.phase} | frames {self.frame_count} | {used} drafts"
        keys = "C=capture  drag=template  S=print  Q=quit"
        last = "last: -"
        if self.last_draft is not None:
            d = self.last_draft
            uniq = f"  off={d.unique:.2f}" if d.unique is not None else ""
            last = f"last: {d.name}  search={list(d.search)}{uniq}"
        hits = "  ".join(f"{name}={score:.2f}" for name, score in self.hits) or "no known hit"
        return [f"{head}  |  {keys}", last, hits]

    def _render(self, rect: tuple[tuple[int, int], tuple[int, int]] | None = None) -> np.ndarray:
        if self.image is None:
            view = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        else:
            view = self.image.copy()
            if self.last_box is not None and self.frame is not None:
                d1 = self.frame.to_device((self.last_box[0], self.last_box[1]))
                d2 = self.frame.to_device((self.last_box[2] - 1, self.last_box[3] - 1))
                cv2.rectangle(view, d1, d2, (60, 200, 255), 2)
            if rect is not None:
                cv2.rectangle(view, rect[0], rect[1], (255, 255, 255), 2)
            view = cv2.resize(view, (self.width, self.height), interpolation=cv2.INTER_AREA)
        bar = np.zeros((BAR_H, self.width, 3), dtype=np.uint8)
        for index, text in enumerate(self._bar_lines()):
            cv2.putText(
                bar,
                text,
                (8, 22 + index * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
        return np.vstack([view, bar])

    # ---------- 交互 ----------

    def _to_device(self, x: int, y: int) -> tuple[int, int]:
        if self.image is None:
            return (0, 0)
        h, w = self.image.shape[:2]
        return (
            min(max(int(round(x / self.zoom)), 0), w - 1),
            min(max(int(round(y / self.zoom)), 0), h - 1),
        )

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._press = self._to_device(x, y)
            self._drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self._press is not None:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self._drag = self._to_device(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            start, self._press, self._drag = self._press, None, None
            if start is None:
                return
            end = self._to_device(x, y)
            if abs(end[0] - start[0]) < 20 or abs(end[1] - start[1]) < 20:
                self.note = "单击不算，请按住拖出按钮范围"
                return
            self.take((start[0], start[1], end[0], end[1]))

    def _print_drafts(self) -> None:
        if not self.drafts:
            self.note = "还没有草稿"
            return
        print("\n--- 合并进 assets/templates.json 时改成这样 ---")
        for draft in self.drafts:
            print(f'"{draft.name}": {draft.entry()}')
        print(f"--- 草稿图在 {self.templates_dir}，条目在 {self.drafts_path} ---\n")
        self.note = f"已打印 {len(self.drafts)} 条条目（看控制台）"

    def run(self) -> None:
        self.connect()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        try:
            self.capture()
        except (AdbError, HarvestError) as exc:
            self.note = f"抓帧失败：{exc}"
        last = ""
        while True:
            title = f"{WINDOW} | {self.phase} | {self.note}"
            if title != last:
                cv2.setWindowTitle(WINDOW, title)
                print(self.note)
                last = title
            rect = (self._press, self._drag) if self._drag else None
            cv2.imshow(WINDOW, self._render(rect))
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                break
            if key in (ord("c"), ord("C")):
                try:
                    self.capture()
                except (AdbError, HarvestError) as exc:
                    self.note = f"抓帧失败：{exc}"
            elif key in (ord("s"), ord("S")):
                self._print_drafts()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


# ---------- 不开窗 ----------


def grab(
    phase: str,
    *,
    root: Path = Path("runs/harvest"),
    adb_path: str = "",
    serial: str = "",
    assets: Path = Path("assets"),
) -> int:
    """抓一帧落盘，并留一张缩放预览。

    不留窗口也能采：定位按钮靠看预览图，裁剪靠 `--box`，坐标换算和窗口共用
    `build_draft`，两条路的产物完全一致。
    """
    adb = Adb(find_adb(adb_path), serial or "placeholder")
    real = resolve_serial(adb, serial)
    adb.serial = real
    adb.connect()
    try:
        adb.verify_game()
    except AdbError as exc:
        print(f"⚠ {exc}")
    image = adb.screenshot()
    try:
        frame = Frame.capture(image)
    except GeometryError as exc:
        print(f"视口定位失败（加载中？）：{exc}")
        return 2

    frames = root / phase / FRAME_DIR
    shot = frames / frame_name(next_index(frames))
    save_image(shot, image)
    print(
        f"设备 {real} · 截图 {image.shape[1]}×{image.shape[0]} → 画布 {frame.logical_w}×{CANVAS_H}"
    )
    print(f"帧 {shot}")

    spec = PHASES.get(phase)
    if spec is not None:
        templates = Templates(assets).load()
        rows = []
        for name in spec.templates:
            hit = templates.best(frame, name)
            if hit is not None:
                rows.append((name, hit.score))
        rows.sort(key=lambda row: -row[1])
        tail = "  ".join(f"{n}={s:.2f}" for n, s in rows[:8]) or "无"
        print(f"该相已知命中：{tail}")

    print(f"预览 {preview(shot, root / phase / 'preview_latest.png')}")
    return 0


def take_box(
    phase: str,
    name: str,
    box: tuple[int, int, int, int],
    *,
    root: Path = Path("runs/harvest"),
    assets: Path = Path("assets"),
    threshold: float = 0.90,
    frame_file: str = "",
    viewport: tuple[int, int, int, int] | None = None,
) -> int:
    """给截图框，直接裁一条草稿（`--box` 走这里，不开窗）。"""
    frames = root / phase / FRAME_DIR
    shot = (frames / frame_file) if frame_file else latest_frame(frames)
    if shot is None or not shot.is_file():
        print(f"{frames} 里没有帧：先 --auto 抓一帧")
        return 2
    image = load_image(shot)
    try:
        frame = Frame.capture(image, Viewport(*viewport) if viewport else None)
    except GeometryError as exc:
        print(f"视口定位失败（加载中？）：{exc}")
        return 2

    if not name:
        used = {draft.name for draft in read_drafts(root / DRAFTS_FILE)}
        name = suggest_name(phase, used)
    try:
        draft, crop = build_draft(
            frame, box, name=name, phase=phase, threshold=threshold, source=shot.name
        )
    except HarvestError as exc:
        print(f"裁不了：{exc}")
        return 1

    commit_draft(root, draft, crop)
    print(f"[草稿] {draft.name}: {draft.entry()}")
    print(
        f"  裁剪 {crop.shape[1]}×{crop.shape[0]}  box={list(draft.box)}  "
        f"来源 {shot.name}  其它位置最高 {draft.unique}"
    )

    view = image.copy()
    v = frame.viewport
    cv2.rectangle(view, (v.x, v.y), (v.x + v.w - 1, v.y + v.h - 1), (80, 220, 80), 3)
    b = draft.box
    cv2.rectangle(
        view, frame.to_device((b[0], b[1])), frame.to_device((b[2] - 1, b[3] - 1)), (0, 220, 255), 3
    )
    s = draft.search
    right = min(s[2] + frame.extra_w, frame.logical_w)
    cv2.rectangle(
        view,
        frame.to_device((s[0], s[1])),
        frame.to_device((right - 1, s[3] - 1)),
        (255, 180, 0),
        2,
    )
    out = save_image(root / phase / f"preview_{name}.png", shrink(view))
    print(f"  预览 {out}")
    return 0


# ---------- 复核 ----------


def build_review_assets(root: Path, drafts: list[Draft]) -> Path:
    """用草稿拼一个临时资产目录，走生产的 `Templates` 路径试分。

    不直接往 `assets/` 塞：试分的是草稿，不是资产；顺手也验证了条目本身能不能过
    `_parse` 的校验（越界、阈值范围）。
    """
    assets = root / REVIEW_ASSETS
    templates = assets / TEMPLATE_DIR
    if assets.exists():
        shutil.rmtree(assets)
    templates.mkdir(parents=True)
    index: dict[str, dict] = {}
    for draft in drafts:
        source = root / TEMPLATE_DIR / draft.file
        if not source.is_file():
            raise HarvestError(f"草稿图不见了：{source}")
        shutil.copyfile(source, templates / draft.file)
        index[draft.name] = draft.entry()
    (assets / "templates.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return assets


def review(
    phase: str,
    *,
    root: Path = Path("runs/harvest"),
    names: list[str] | None = None,
    truth: list[int] | None = None,
) -> int:
    """把草稿在本相已抓的帧上跑一遍，出分数矩阵与建议阈值。"""
    drafts = read_drafts(root / DRAFTS_FILE)
    if names:
        wanted = set(names)
        drafts = [draft for draft in drafts if draft.name in wanted]
        unknown = wanted - {draft.name for draft in drafts}
        if unknown:
            print(f"草稿表里没有：{'、'.join(sorted(unknown))}")
    if not drafts:
        print(f"{root / DRAFTS_FILE} 里没有可复核的草稿")
        return 2

    frames_dir = root / phase / FRAME_DIR
    files = sorted(frames_dir.glob("*.png"))  # 不卡命名：record 的样本直接丢进来也能评
    if not files:
        print(f"{frames_dir} 里没有帧：先用 --phase {phase} 采几帧")
        return 2

    try:
        templates = Templates(build_review_assets(root, drafts)).load()
    except TemplateError as exc:
        print(f"草稿条目不能过校验：{exc}")
        return 2

    truth_set = set(truth or [])
    print(f"采模板复核 · phase={phase} · {len(files)} 帧 · {len(drafts)} 条草稿")
    header = f"{'frame':<20}" + "".join(f"{draft.name:>16}" for draft in drafts)
    print(header)
    scores: dict[str, dict[int, float | None]] = {draft.name: {} for draft in drafts}
    skipped = 0
    for index, path in enumerate(files, start=1):
        try:
            image = load_image(path)
        except HarvestError as exc:
            print(f"{path.name:<20} 读不出来：{exc}")
            skipped += 1
            continue
        try:
            frame = Frame.capture(image)
        except GeometryError as exc:
            print(f"{path.name:<20} 视口失败：{exc}")
            skipped += 1
            continue
        cells = []
        for draft in drafts:
            hit = templates.best(frame, draft.name)
            score = None if hit is None else hit.score
            scores[draft.name][index] = score
            cells.append(f"{score:>16.3f}" if score is not None else f"{'-':>16}")
        mark = TRUE_MARK if index in truth_set else " "
        print(f"{path.name + mark:<20}" + "".join(cells))

    if skipped:
        print(f"跳过 {skipped} 帧（读不出或视口失败）")

    truth_ids = truth_set or set(range(1, len(files) + 1))
    verdict = 0
    print("\n建议：")
    for draft in drafts:
        rows = scores[draft.name]
        inside = [v for i, v in rows.items() if i in truth_ids and v is not None]
        outside = [v for i, v in rows.items() if i not in truth_ids and v is not None]
        missed = [i for i in truth_ids if rows.get(i) is None]
        if not inside:
            print(f"  {draft.name}: 真界面帧上一个都没命中——模板或 search 不对")
            verdict = 1
            continue
        suggested = suggest_threshold(inside, outside)
        low = f"{min(inside):.3f}"
        if not outside:
            extra = f"，真界面漏 {len(missed)} 帧" if missed else ""
            print(f"  {draft.name}: 真最低 {low}{extra}；没有其它界面帧，补 --truth 或再采几张")
            continue
        tail = f"  真 {low} · 其它 {max(outside):.3f}"
        if missed:
            tail += f" · 真界面漏 {len(missed)} 帧"
        if suggested is None:
            print(f"  {draft.name}: {WARN} 区分度不足，换框或加掩膜（{tail.strip()}）")
            verdict = 1
        else:
            print(f"  {draft.name}: thr={suggested}{tail}")
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 采模板草稿")
    parser.add_argument("--adb", default="", help="adb.exe 路径，留空自动查找")
    parser.add_argument("--serial", default="", help="设备串号，留空取唯一在线设备")
    parser.add_argument("--assets", default="assets", help="资产目录（读已知模板用）")
    parser.add_argument("--root", default="runs/harvest", help="草稿与会话输出目录")
    parser.add_argument("--phase", default="misc", help="这轮采的是哪个相（仅作标签）")
    parser.add_argument("--names", default="", help="预排模板名，逗号分隔；用完自动编号")
    parser.add_argument("--threshold", type=float, default=0.90, help="草稿默认阈值")
    parser.add_argument("--auto", action="store_true", help="不开窗：抓一帧存盘并出预览")
    parser.add_argument("--box", default="", help="不开窗：给定截图框 x1,y1,x2,y2，直接裁草稿")
    parser.add_argument("--name", default="", help="配合 --box 的草稿名，留空自动编号")
    parser.add_argument("--frame", default="", help="配合 --box 的来源帧文件名，默认取最新一帧")
    parser.add_argument(
        "--viewport",
        default="",
        help="视口 x,y,w,h；留空自动检测。**要和运行时用同一个**：底边黑条会被当成黑边，"
        "逻辑宽会从 2133 漂到 2180（差两成里的一小截），长文字模板在错的那一版上只有 0.4 分",
    )
    parser.add_argument("--review", default="", help="复核模式：给相名，例如 --review battle")
    parser.add_argument("--truth", default="", help="复核模式：真界面帧序号，逗号分隔")
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.names.split(",") if n.strip()]
    root = Path(args.root)
    try:
        if args.review:
            truth = [int(v) for v in args.truth.split(",") if v.strip().isdigit()]
            return review(args.review, root=root, names=names, truth=truth)
        if args.box:
            values = [v.strip() for v in args.box.split(",")]
            if len(values) != 4 or not all(v.lstrip("-").isdigit() for v in values):
                print("--box 要四个整数：x1,y1,x2,y2")
                return 1
            box = tuple(int(v) for v in values)
            vp = None
            if args.viewport.strip():
                parts = [v.strip() for v in args.viewport.replace(" ", "").split(",")]
                if len(parts) != 4 or not all(v.lstrip("-").isdigit() for v in parts):
                    print("--viewport 要四个整数：x,y,w,h")
                    return 1
                vp = tuple(int(v) for v in parts)
            return take_box(
                args.phase,
                args.name,
                box,  # type: ignore[arg-type]
                root=root,
                assets=Path(args.assets),
                threshold=args.threshold,
                frame_file=args.frame,
                viewport=vp,  # type: ignore[arg-type]
            )
        if args.auto:
            return grab(
                args.phase,
                root=root,
                adb_path=args.adb,
                serial=args.serial,
                assets=Path(args.assets),
            )
        app = HarvestApp(
            args.adb,
            args.serial,
            phase=args.phase,
            names=names,
            root=root,
            assets=Path(args.assets),
            threshold=args.threshold,
        )
        app.run()
        return 0
    except (AdbError, TemplateError, HarvestError) as exc:
        print(f"失败：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
