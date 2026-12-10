"""文字读取（可选依赖）。

RapidOCR 未安装时 available() 为 False，调用方必须降级（只靠模板，或判定不可读）
而不是崩溃。
"""

from __future__ import annotations

import numpy as np

from .models import Word


def available() -> bool:
    """rapidocr-onnxruntime 是否可用。"""
    raise NotImplementedError


class Ocr:
    def __init__(self, languages: tuple[str, ...] = ("ch",)) -> None:
        self.languages = languages

    def read(
        self,
        image: np.ndarray,
        *,
        box: tuple[int, int, int, int] | None = None,
        min_score: float = 0.5,
    ) -> list[Word]:
        """读一块逻辑图（或整帧），返回按 y 再 x 排序的文字块。

        `box` 只用于裁剪，返回的 `Word.box` 始终是**传入图像**的坐标系。当前唯一
        调用方 `vision.Vision._read` 传的是 `Frame.logical`，所以出来的就是逻辑坐标，
        不需要再偏移——实现时别把裁剪偏移漏掉，也别在这里自己补。
        """
        raise NotImplementedError

    def row(
        self, image: np.ndarray, box: tuple[int, int, int, int], *, max_gap: int = 18
    ) -> list[list[Word]]:
        """把文字块聚成行，供列表类界面（地宫列表/设施列表）消费。"""
        raise NotImplementedError
