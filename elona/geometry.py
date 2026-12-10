"""逻辑坐标系与视口映射。

契约：
- 业务坐标在 **1600×900 资产空间**里书写（LOGICAL_W/H），所有模板 `search`、`anchor`
  偏移、OCR 区域、策略点位都用它。
- 运行时画布 **高度固定 900、宽度随视口比例变化**（`Frame.logical_w`）。等比缩放，
  绝不拉伸：21:9 拉伸到 16:9 后方向键模板分从 0.996 掉到 0.78（阈值 0.9）。
- 宽出来的部分记在 `Frame.extra_w` 里。游戏 UI 是左右各自贴边的，所以模板对位分两类：
  左贴边（dx=0）与右贴边（dx=extra_w）。实测 21:9 下左贴边模板 0.99、右贴边模板 0.97。
- 视口定位失败一律抛 GeometryError，由上层转成“暂停并留证”。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import LOGICAL_H, LOGICAL_W

ASPECT = LOGICAL_W / LOGICAL_H
MIN_CONSECUTIVE = 3
CANVAS_H = LOGICAL_H


class GeometryError(RuntimeError):
    """找不到可信的游戏视口。"""


@dataclass(frozen=True, slots=True)
class Viewport:
    """游戏画面在截图中的位置（截图像素）。"""

    x: int
    y: int
    w: int
    h: int

    def validate(
        self,
        frame_w: int,
        frame_h: int,
        *,
        min_size: tuple[int, int] = (320, 180),
        tolerance: float = 0.02,
    ) -> None:
        """越界、过小、比 16:9 还窄（竖屏/异形）都算不可信，抛 GeometryError。

        比 16:9 宽是允许的：画布按高度归一化，宽出来的部分由 `extra_w` 交给对位处理。
        """
        if self.w <= 0 or self.h <= 0:
            raise GeometryError(f"视口尺寸非法：{self.w}×{self.h}")
        if self.w < min_size[0] or self.h < min_size[1]:
            raise GeometryError(f"视口过小：{self.w}×{self.h}，下限 {min_size}")
        if self.x < 0 or self.y < 0 or self.x + self.w > frame_w or self.y + self.h > frame_h:
            raise GeometryError(f"视口越界：{self.to_dict()}，帧 {frame_w}×{frame_h}")
        if self.aspect < ASPECT - tolerance:
            raise GeometryError(
                f"视口比例 {self.aspect:.3f} 比 16:9（{ASPECT:.3f}）还窄；"
                f"横屏游戏画面至少要有 16:9，检查是否取到了竖屏或异形窗口"
            )

    @property
    def aspect(self) -> float:
        return self.w / self.h

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_dict(cls, d: dict[str, int]) -> Viewport:
        return cls(x=int(d["x"]), y=int(d["y"]), w=int(d["w"]), h=int(d["h"]))


def _runs(hits: np.ndarray) -> list[tuple[int, int]]:
    """把命中下标切成连续区间 [start, stop)。"""
    if hits.size == 0:
        return []
    breaks = np.where(np.diff(hits) > 1)[0]
    edges = np.concatenate(([-1], breaks, [hits.size - 1]))
    return [
        (int(hits[lo + 1]), int(hits[hi]) + 1) for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]


def _bounds_from_mask(profile: np.ndarray, floor: int, min_run: int) -> tuple[int, int] | None:
    """取首个与末个“够长”的连续段，中间的暗缝不算边界。

    画面内部会出现纯黑竖缝/横带（实测某帧 x=1809 起有 5px 全黑），
    这类内部断点必须忽略：视口是外面那圈黑边，不是画面里的暗部。
    """
    runs = [r for r in _runs(np.where(profile > floor)[0]) if r[1] - r[0] >= min_run]
    if not runs:
        return None
    return runs[0][0], runs[-1][1]


def _content_bounds(gray: np.ndarray, luminance_floor: int) -> tuple[int, int, int, int] | None:
    """按行/列亮度投影找内容矩形。

    用 99 分位而不是均值：暗场景整幅均值很低，但一定有亮部；均值会把
    黑底暗色的有效画面误判成全黑。
    """
    rows = np.percentile(gray, 99, axis=1)
    cols = np.percentile(gray, 99, axis=0)
    ys = _bounds_from_mask(rows, luminance_floor, MIN_CONSECUTIVE)
    xs = _bounds_from_mask(cols, luminance_floor, MIN_CONSECUTIVE)
    if ys is None or xs is None:
        return None
    return xs[0], ys[0], xs[1], ys[1]


def detect_viewport(
    image: np.ndarray,
    *,
    min_size: tuple[int, int] = (320, 180),
    luminance_floor: int = 8,
    tolerance: float = 0.02,
    flat_std: float = 15.0,
) -> Viewport:
    """投影法找游戏画面：按行/列亮度定位内容矩形，等比交给 `Frame`。

    失败抛 GeometryError（画面全黑 = 加载中，应等待而不是乱点）。
    """
    if image is None or image.size == 0:
        raise GeometryError("空帧")
    frame_h, frame_w = image.shape[:2]
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3
        else np.asarray(image, dtype=np.uint8)
    )

    # 先判“有没有内容”再判“比例对不对”：黑屏时按比例报错会把人引到改分辨率上，
    # 而真正该做的是等它加载完。实测正常帧 std≈60，黑屏只剩背景渐变 std≈12.6。
    std = float(gray.std())
    if std < flat_std:
        raise GeometryError(f"画面没有对比度（std={std:.1f}），按加载中处理")

    bounds = _content_bounds(gray, luminance_floor)
    if bounds is None:
        raise GeometryError("画面全黑或没有有效内容（加载中？）")
    x1, y1, x2, y2 = bounds

    view = Viewport(x1, y1, x2 - x1, y2 - y1)
    view.validate(frame_w, frame_h, min_size=min_size, tolerance=tolerance)
    return view


class Frame:
    """一帧截图 + 视口。

    逻辑画布高度恒为 900，宽度按视口比例等比推出（`logical_w`）。业务坐标在
    1600×900 资产空间里书写，宽屏多出来的 `extra_w` 由对位策略消费。
    """

    def __init__(self, image: np.ndarray, viewport: Viewport) -> None:
        self.image = image
        self.viewport = viewport
        self._logical: np.ndarray | None = None
        self._gray: np.ndarray | None = None

    @classmethod
    def capture(cls, image: np.ndarray, viewport: Viewport | None = None) -> Frame:
        """未给视口时自动检测。"""
        if viewport is None:
            viewport = detect_viewport(image)
        else:
            h, w = image.shape[:2]
            viewport.validate(w, h)
        return cls(image, viewport)

    @property
    def scale(self) -> float:
        """截图像素 → 逻辑画布的比例（等比，横纵一致）。"""
        return CANVAS_H / self.viewport.h

    @property
    def logical_w(self) -> int:
        """当前画布宽度：16:9 时正好 1600，21:9 时会更大。"""
        return int(round(self.viewport.w * self.scale))

    @property
    def extra_w(self) -> int:
        """比资产空间多出来的宽度，右贴边模板按它平移（0 表示 16:9）。"""
        return self.logical_w - LOGICAL_W

    @property
    def logical(self) -> np.ndarray:
        """视口等比缩放到 (logical_w, 900)，供模板/OCR 统一消费。"""
        if self._logical is None:
            v = self.viewport
            crop = self.image[v.y : v.y + v.h, v.x : v.x + v.w]
            interp = cv2.INTER_AREA if v.w >= self.logical_w else cv2.INTER_LINEAR
            self._logical = cv2.resize(crop, (self.logical_w, CANVAS_H), interpolation=interp)
        return self._logical

    @property
    def logical_gray(self) -> np.ndarray:
        """logical 的灰度版，模板匹配与 OCR 共用，按帧缓存。"""
        if self._gray is None:
            image = self.logical
            self._gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return self._gray

    def to_device(self, point: tuple[int, int]) -> tuple[int, int]:
        """逻辑点 → 截图像素点（执行层点击用）。越界收敛到视口内。"""
        v = self.viewport
        k = self.scale
        dx = v.x + (point[0] + 0.5) / k
        dy = v.y + (point[1] + 0.5) / k
        return (
            int(np.clip(round(dx), v.x, v.x + v.w - 1)),
            int(np.clip(round(dy), v.y, v.y + v.h - 1)),
        )

    def to_logical(self, point: tuple[int, int]) -> tuple[int, int]:
        """截图像素点 → 逻辑点（命中回填用）。"""
        v = self.viewport
        k = self.scale
        lx = (point[0] - v.x) * k
        ly = (point[1] - v.y) * k
        return (
            int(np.clip(round(lx), 0, self.logical_w - 1)),
            int(np.clip(round(ly), 0, CANVAS_H - 1)),
        )

    def crop_logical(self, box: tuple[int, int, int, int]) -> np.ndarray:
        """按逻辑矩形裁剪（在 logical 图上做，边界自动收敛）。"""
        x1, y1, x2, y2 = box
        x1 = max(0, min(int(x1), self.logical_w))
        y1 = max(0, min(int(y1), CANVAS_H))
        x2 = max(x1, min(int(x2), self.logical_w))
        y2 = max(y1, min(int(y2), CANVAS_H))
        return self.logical[y1:y2, x1:x2]
