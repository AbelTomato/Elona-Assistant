"""逻辑坐标系与视口映射。

契约：
- 全部业务坐标写死为 1600×900（LOGICAL_W/H）。
- 每帧先定位游戏画面（Viewport），再做逻辑 ↔ 截图像素的双向映射。
- 视口定位失败一律抛 GeometryError，由上层转成“暂停并留证”。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import LOGICAL_W, LOGICAL_H

ASPECT = LOGICAL_W / LOGICAL_H


class GeometryError(RuntimeError):
    """找不到可信的游戏视口。"""


@dataclass(frozen=True, slots=True)
class Viewport:
    """游戏画面在截图中的位置（截图像素）。"""

    x: int
    y: int
    w: int
    h: int

    def validate(self, frame_w: int, frame_h: int) -> None:
        raise NotImplementedError

    @property
    def aspect(self) -> float:
        return self.w / self.h

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_dict(cls, d: dict[str, int]) -> "Viewport":
        return cls(x=int(d["x"]), y=int(d["y"]), w=int(d["w"]), h=int(d["h"]))


def detect_viewport(image: np.ndarray, *, min_size: tuple[int, int] = (320, 180),
                    luminance_floor: int = 8, tolerance: float = 0.02) -> Viewport:
    """投影法找游戏画面：先按行/列亮度找起止，再修正到 16:9。

    失败抛 GeometryError（画面全黑 = 加载中，应等待而不是乱点）。
    """
    raise NotImplementedError


class Frame:
    """一帧截图 + 视口，提供逻辑坐标读写。"""

    def __init__(self, image: np.ndarray, viewport: Viewport) -> None:
        self.image = image
        self.viewport = viewport

    @classmethod
    def capture(cls, image: np.ndarray, viewport: Viewport | None = None) -> "Frame":
        """未给视口时自动检测。"""
        raise NotImplementedError

    @property
    def logical(self) -> np.ndarray:
        """把视口区域重采样为 1600×900，供模板/OCR 统一消费。"""
        raise NotImplementedError

    def to_device(self, point: tuple[int, int]) -> tuple[int, int]:
        """逻辑点 → 截图像素点（执行层点击用）。"""
        raise NotImplementedError

    def to_logical(self, point: tuple[int, int]) -> tuple[int, int]:
        """截图像素点 → 逻辑点（命中回填用）。"""
        raise NotImplementedError

    def crop_logical(self, box: tuple[int, int, int, int]) -> np.ndarray:
        """按逻辑矩形裁剪（在 logical 图上做，边界自动收敛）。"""
        raise NotImplementedError
