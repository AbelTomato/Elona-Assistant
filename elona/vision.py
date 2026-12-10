"""模板匹配感知。

templates.json 每条含：file / search(ROI，逻辑坐标) / threshold / 可选 mask_file、
anchor(可点偏移)、role、direction、city、region、kind。

匹配策略：
- 有 mask → TM_CCORR_NORMED + mask（能屏蔽动态元素）；无 mask → TM_CCOEFF_NORMED。
- 只在 search ROI 内搜，减少误命中并提速。
- 阈值默认取配置，调用方可覆盖（降级重试时放宽）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import Frame
from .models import Hit


class TemplateError(RuntimeError):
    """模板缺失或配置非法。"""


@dataclass(frozen=True, slots=True)
class Spec:
    name: str
    path: Path
    search: tuple[int, int, int, int]
    threshold: float
    mask: Path | None = None
    anchor: tuple[int, int] | None = None
    meta: dict[str, str] = field(default_factory=dict)


class Templates:
    """资产装载与匹配。图片只在首次使用时读入。"""

    def __init__(self, assets: Path) -> None:
        self.assets = Path(assets)
        self.specs: dict[str, Spec] = {}
        self._images: dict[str, np.ndarray] = {}

    def load(self) -> "Templates":
        """读 templates.json，校验每个 file 存在，失败抛 TemplateError。"""
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.specs)

    def match(self, frame: Frame, name: str, *, threshold: float | None = None,
              limit: int = 1) -> list[Hit]:
        """单模板匹配，按分数降序返回至多 limit 条。"""
        raise NotImplementedError

    def match_any(self, frame: Frame, names: list[str]) -> dict[str, list[Hit]]:
        """批量匹配，用于一帧的一次性概览。"""
        raise NotImplementedError

    def directions(self, frame: Frame) -> dict[str, Hit]:
        """读方向键（dpad_arrow + direction 元数据），返回 上/下/左/右 → Hit。"""
        raise NotImplementedError


class Vision:
    """感知门面：模板 + OCR 合成一帧 Observation。"""

    def __init__(self, templates: Templates, ocr=None) -> None:
        self.templates = templates
        self.ocr = ocr

    def see(self, frame: Frame, *, phase_hint: str = "unknown") -> "Observation":  # noqa: F821
        """产出一帧 Observation：命中的模板、可读文字、不可读项清单。"""
        raise NotImplementedError
