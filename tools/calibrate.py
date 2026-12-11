"""校准：定游戏视口、方向键「上」、离开键，写 config.json。

三种用法：

- `python -m tools.calibrate`：开窗口，自动定位视口并按模板预填点位，人可点改。
- `python -m tools.calibrate --auto`：不开窗口，只做检测并打印，不写盘。
- `python -m tools.calibrate --auto --save`：检测完直接落盘（换设备复校用）。

窗口用 OpenCV highgui（已有依赖），不引入 tkinter：本机托管的 Python 没有 tkinter。

点位一律换算到**画布逻辑坐标**（高度 900、宽度随视口比例）再存，和 `Hit.center`、
`Action.point` 同一空间：换截图分辨率只要重跑视口检测，按键位置不用重校。

自动填点用两条模板：`dpad_up_arrow`（方向键上）与 `exit_shortcut`（离开/下楼）。
找不到就留空，让人点——不猜坐标。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from elona import config as config_mod
from elona.config import ConfigError, DeviceProfile
from elona.geometry import CANVAS_H, Frame, GeometryError, Viewport
from elona.transport import Adb, AdbError, find_adb, resolve_serial
from elona.vision import TemplateError, Templates

UP_TEMPLATE = "dpad_up_arrow"
EXIT_TEMPLATE = "exit_shortcut"
WINDOW = "伊洛纳助手 · 校准"
STEPS = ("viewport", "up", "exit")
HINTS = {
    "viewport": "拖框圈住游戏画面（只圈画面，不圈黑边）",
    "up": "点一下方向键的「上」箭头中心",
    "exit": "点一下「离开」键中心（地宫里的下楼图标）",
}
# 窗口内文字用 ASCII：Highgui 的 Hershey 字体没有中文字形，中文走窗口标题与控制台。
ASCII_HINTS = {
    "viewport": "drag a box around the game frame",
    "up": "click the UP arrow center",
    "exit": "click the EXIT button center",
}
MAX_WINDOW = (1280, 760)
BAR_H = 58  # 底部两行提示条高度
GREEN = (80, 220, 80)
UP_COLOR = (60, 200, 255)
EXIT_COLOR = (255, 140, 60)
WHITE = (255, 255, 255)


class CalibrationError(RuntimeError):
    """点位不全或视口不可用，无法生成校准值。"""


@dataclass(slots=True)
class Points:
    """自动/手动得到的可点位置（画布逻辑坐标）与匹配分数。"""

    up: tuple[int, int] | None = None
    exit: tuple[int, int] | None = None
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return self.up is not None and self.exit is not None


def auto_points(templates: Templates, frame: Frame) -> Points:
    """按模板预填点位：过阈值才采用，分数无论如何都记下来供人判断。"""
    points = Points()
    for key, name in (("up", UP_TEMPLATE), ("exit", EXIT_TEMPLATE)):
        if name not in templates.specs:
            continue
        hit = templates.best(frame, name)
        if hit is None:
            continue
        points.scores[name] = hit.score
        if hit.score >= templates.specs[name].threshold:
            setattr(points, key, hit.center)
    return points


def build_profile(frame: Frame, points: Points) -> DeviceProfile:
    """视口 + 点位 → 待落盘的校准值。缺方向键直接失败（没有它走不动）。"""
    if points.up is None:
        raise CalibrationError("还没有「上」方向键的位置")
    return DeviceProfile(viewport=frame.viewport, up=points.up, exit_point=points.exit)


def logical_point(frame: Frame, device: tuple[int, int]) -> tuple[int, int]:
    """窗口里点到的截图像素 → 画布逻辑坐标（越界收敛到画布内）。"""
    return frame.to_logical(device)


def _screen_size() -> tuple[int, int]:
    """可用屏幕尺寸（Windows）；取不到就按 1920×1080 退。"""
    try:
        import ctypes

        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except (AttributeError, OSError):
        return 1920, 1080


class CalibrationApp:
    """OpenCV 单窗口：截图 → 视口 → 点两个键 → 保存。

    交互：左键单击记当前步骤的点；按住拖框重划视口。
    键盘：R 重截、A 自动填点、S 保存、Q/Esc 退出。
    """

    STEPS = STEPS

    def __init__(
        self,
        adb_path: str = "",
        serial: str = "",
        *,
        config_path: Path | None = None,
        assets: Path = Path("assets"),
    ) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self.config_path = config_path
        self.assets = Path(assets)
        self.templates = Templates(self.assets).load()
        self.adb: Adb | None = None
        self.image: np.ndarray | None = None
        self.frame: Frame | None = None
        self.points = Points()
        self.step = 0
        self.note = ""
        self.width, self.height = 960, 540
        self.zoom = 1.0
        self._press: tuple[int, int] | None = None
        self._drag: tuple[int, int] | None = None

    # ---------- 设备 ----------

    def connect(self) -> None:
        """建立 ADB 通道并确认真实串号（未指定时取唯一在线设备）。"""
        self.adb = Adb(find_adb(self.adb_path), self.serial or "placeholder")
        self.serial = resolve_serial(self.adb, self.serial)
        self.adb.serial = self.serial

    def capture(self) -> None:
        """截一帧并自动定位视口/预填点位；定位失败只记 note，等人工拖框。"""
        if self.adb is None:
            raise CalibrationError("还没有连接设备")
        self.adb.connect()
        try:
            self.adb.verify_game()
            guard = ""
        except AdbError as exc:
            guard = f"⚠ {exc}；"
        self.image = self.adb.screenshot()
        self.points = Points()
        try:
            self.frame = Frame.capture(self.image)
        except GeometryError as exc:
            self.frame = None
            self.step = 0
            self.note = f"{guard}视口自动定位失败：{exc}。请拖框圈住画面"
            return
        self.points = auto_points(self.templates, self.frame)
        self.step = 1 if self.points.up is None else 2
        view = self.frame.viewport
        self.note = (
            f"{guard}视口 ({view.x},{view.y},{view.w},{view.h}) → 画布 "
            f"{self.frame.logical_w}×{CANVAS_H}"
        )

    # ---------- 纯逻辑（可测） ----------

    def auto_viewport(self, box: tuple[int, int, int, int]) -> None:
        """拖框得到的截图像素矩形 → 新视口（比例不合格就保留原视口）。"""
        if self.image is None:
            raise CalibrationError("还没有截图")
        x1, y1, x2, y2 = box
        left, right = sorted((int(x1), int(x2)))
        top, bottom = sorted((int(y1), int(y2)))
        if right - left < 32 or bottom - top < 32:
            self.note = "框太小，忽略；请从画面左上拖到右下"
            return
        view = Viewport(left, top, right - left, bottom - top)
        try:
            self.frame = Frame.capture(self.image, view)
        except GeometryError as exc:
            self.note = f"这个框不可用：{exc}"
            return
        self.points = Points()
        self.step = 1
        self.note = f"视口已改为 ({left},{top},{view.w},{view.h})，请点方向键「上」"

    def on_click(self, device: tuple[int, int]) -> None:
        """按 STEPS 顺序记点（截图像素入，画布逻辑坐标存）。"""
        if self.frame is None:
            self.note = "先圈视口：从画面左上拖到右下"
            return
        point = logical_point(self.frame, device)
        if self.step <= 0:
            self.step = 1
        if self.step == 1:
            self.points.up = point
            self.step = 2
            self.note = f"上方向键 → {point}；再点「离开」键"
        else:
            self.points.exit = point
            self.note = f"离开键 → {point}；按 S 保存"

    def save(self) -> Path:
        if self.frame is None:
            raise CalibrationError("还没有可用视口，无法保存")
        profile = build_profile(self.frame, self.points)
        config = config_mod.load(self.config_path)
        config.put_profile(self.serial, profile)
        if self.adb_path:
            config.adb = str(self.adb_path)
        return config_mod.save(config, self.config_path)

    # ---------- 显示 ----------

    def _display_size(self, shape: tuple[int, ...]) -> tuple[int, int, float]:
        """等比缩到屏幕上：留出提示条高度，最多 1280×760。"""
        h, w = shape[:2]
        screen_w, screen_h = _screen_size()
        limit_w = min(MAX_WINDOW[0], int(screen_w * 0.8))
        limit_h = min(MAX_WINDOW[1], int((screen_h - BAR_H - 80) * 0.92))
        zoom = min(limit_w / w, limit_h / h, 1.0)
        return int(w * zoom), int(h * zoom), zoom

    def _render(self, rect: tuple[tuple[int, int], tuple[int, int]] | None = None) -> np.ndarray:
        """画叠加层并缩放，返回可直接 imshow 的图（含底部提示条）。"""
        if self.image is None:
            raise CalibrationError("还没有截图")
        view = self.image.copy()
        if self.frame is not None:
            v = self.frame.viewport
            cv2.rectangle(view, (v.x, v.y), (v.x + v.w - 1, v.y + v.h - 1), GREEN, 3)
            cv2.putText(
                view,
                f"viewport {v.w}x{v.h} -> canvas {self.frame.logical_w}x{CANVAS_H}",
                (v.x + 10, max(26, v.y + 34)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                GREEN,
                2,
            )
        for key, color in (("up", UP_COLOR), ("exit", EXIT_COLOR)):
            point = getattr(self.points, key)
            if point is None or self.frame is None:
                continue
            device = self.frame.to_device(point)
            cv2.circle(view, device, 14, color, 3)
            cv2.line(view, (device[0] - 22, device[1]), (device[0] + 22, device[1]), color, 1)
            cv2.line(view, (device[0], device[1] - 22), (device[0], device[1] + 22), color, 1)
            cv2.putText(
                view,
                f"{key} {point}",
                (device[0] + 24, device[1] + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )
        if rect is not None:
            cv2.rectangle(view, rect[0], rect[1], WHITE, 2)

        disp = cv2.resize(view, (self.width, self.height), interpolation=cv2.INTER_AREA)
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
        return np.vstack([disp, bar])

    def _bar_lines(self) -> list[str]:
        """提示条文字：Highgui 的 Hershey 字体没有中文，这里只用 ASCII。

        中文提示走窗口标题（`run` 里 `setWindowTitle`）与控制台，两者都能正常显示。
        """
        hint = ASCII_HINTS[self.STEPS[self.step]] if self.step < len(self.STEPS) else "ready"
        view = "viewport ?"
        if self.frame is not None:
            v = self.frame.viewport
            view = f"viewport {v.x},{v.y},{v.w},{v.h} -> canvas {self.frame.logical_w}x{CANVAS_H}"
        points = f"up {self.points.up}  exit {self.points.exit}"
        scores = "  ".join(f"{k}={v:.2f}" for k, v in self.points.scores.items())
        return [f"[{self.serial}] step {self.step}: {hint}", f"{view}  |  {points}  |  {scores}"]

    # ---------- 交互 ----------

    def _to_device(self, x: int, y: int) -> tuple[int, int]:
        if self.image is None:
            raise CalibrationError("还没有截图")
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
            end = self._to_device(x, y)
            start = self._press
            self._press = None
            self._drag = None
            if start is None:
                return
            if abs(end[0] - start[0]) < 20 or abs(end[1] - start[1]) < 20:
                self.on_click(end)
            else:
                self.auto_viewport((start[0], start[1], end[0], end[1]))

    def _do_capture(self) -> None:
        try:
            self.capture()
        except (AdbError, CalibrationError) as exc:
            self.note = f"截图失败：{exc}"
            return
        self.width, self.height, self.zoom = self._display_size(self.image.shape)
        cv2.resizeWindow(WINDOW, self.width, self.height + BAR_H)

    def _do_auto(self) -> None:
        if self.frame is None:
            self.note = "先圈视口再自动填点"
            return
        self.points = auto_points(self.templates, self.frame)
        self.step = 2 if self.points.up else 1
        found = "、".join(f"{k} {v:.2f}" for k, v in self.points.scores.items()) or "无"
        self.note = f"模板预填完成（{found}）；没找到的请手点"

    def _do_save(self) -> None:
        try:
            path = self.save()
        except (CalibrationError, ConfigError) as exc:
            self.note = f"保存失败：{exc}"
        else:
            tail = "" if self.points.complete else "；离开键仍为空，需补点"
            self.note = f"已写入 {path}（serial {self.serial}）{tail}"

    def run(self) -> None:
        self.connect()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        self._do_capture()
        last = ""
        while True:
            hint = HINTS[self.STEPS[self.step]] if self.step < len(self.STEPS) else "三项齐了"
            title = f"{WINDOW} | {hint}"
            if self.note:
                title += f" | {self.note}"
            if title != last:
                cv2.setWindowTitle(WINDOW, title)
                if self.note:
                    print(self.note)
                last = title
            rect = (self._press, self._drag) if self._drag else None
            cv2.imshow(WINDOW, self._render(rect))
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                break
            if key in (ord("r"), ord("R")):
                self._do_capture()
            elif key in (ord("a"), ord("A")):
                self._do_auto()
            elif key in (ord("s"), ord("S")):
                self._do_save()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


def auto_calibrate(
    adb_path: str,
    serial: str,
    *,
    assets: Path = Path("assets"),
    save: bool = False,
    config_path: Path | None = None,
) -> int:
    """无窗口模式：检测并打印；`save=True` 且点位齐全时落盘。"""
    templates = Templates(assets).load()
    adb = Adb(find_adb(adb_path), serial or "placeholder")
    real = resolve_serial(adb, serial)
    adb.serial = real
    adb.connect()
    try:
        adb.verify_game()
    except AdbError as exc:
        print(f"⚠ {exc}")

    image = adb.screenshot()
    h, w = image.shape[:2]
    print(f"设备 {real} · 截图 {w}×{h}")
    try:
        frame = Frame.capture(image)
    except GeometryError as exc:
        print(f"视口定位失败：{exc}")
        return 1
    view = frame.viewport
    print(f"视口 ({view.x},{view.y},{view.w},{view.h}) → 画布 {frame.logical_w}×{CANVAS_H}")

    points = auto_points(templates, frame)
    for key, name in (("up", UP_TEMPLATE), ("exit", EXIT_TEMPLATE)):
        point = getattr(points, key)
        score = points.scores.get(name)
        if point is None:
            tail = f"分数 {score:.3f}，低于阈值" if score is not None else "画面里没有"
            print(f"{name}: 未采用（{tail}）")
        else:
            print(f"{name}: {point}（分数 {score:.3f}）")

    try:
        profile = build_profile(frame, points)
    except CalibrationError as exc:
        print(f"校准未完成：{exc}")
        return 1
    if not profile.ready:
        print("离开键未校准：存了也用不了，要么开窗口补点，要么到地宫界面再跑 --auto")

    if save:
        config = config_mod.load(config_path)
        config.put_profile(real, profile)
        if adb_path:
            config.adb = str(adb_path)
        path = config_mod.save(config, config_path)
        print(f"已写入 {path}（serial {real}）")
    else:
        print("未写盘：加 --save 保存")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="伊洛纳助手 · 画面/按键校准")
    parser.add_argument("--adb", default="", help="adb.exe 路径，留空自动查找")
    parser.add_argument("--serial", default="", help="设备串号，留空取唯一在线设备")
    parser.add_argument("--assets", default="assets", help="资产目录（含 templates.json）")
    parser.add_argument("--config", default=None, help="config.json 路径，默认仓库根目录")
    parser.add_argument("--auto", action="store_true", help="不开窗口，只检测并打印")
    parser.add_argument("--save", action="store_true", help="配合 --auto：检测完写入 config.json")
    args = parser.parse_args(argv)

    config_path = Path(args.config) if args.config else None
    try:
        if args.auto:
            return auto_calibrate(
                args.adb,
                args.serial,
                assets=Path(args.assets),
                save=args.save,
                config_path=config_path,
            )
        app = CalibrationApp(
            args.adb, args.serial, config_path=config_path, assets=Path(args.assets)
        )
        app.run()
        return 0
    except (AdbError, TemplateError, ConfigError, CalibrationError) as exc:
        print(f"失败：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
