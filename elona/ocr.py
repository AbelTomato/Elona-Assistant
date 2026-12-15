"""文字读取（可选依赖）。

RapidOCR 未安装时 `available()` 为 False，调用方必须降级（只靠模板，或判定不可读）
而不是崩溃：`vision.Vision` 在拿不到 OCR 时把 `ocr` 记进 `unreadable`。

两条实测出来的行为，实现和调用都按它来：

1. **区域太小就检不出**：同一帧顶部条带 1600×120 检出 0 条，放宽到 1600×200 检出 19 条；
   把 120×1600 放大 2/3/4 倍、或上下补到 200 高，都仍然是 0 条。det 模型会按短边
   收缩再送进网络，薄条带里的字直接被抹掉。所以调用方给区域时短边要 ≥200px
   （`MIN_SIDE`），不要指望后处理补救。
2. **坐标契约**：`box` 只负责裁剪，返回的 `Word.box` 始终是传入图像的坐标系。
   补齐裁剪偏移是实现的责任，调用方不需要二次换算。
"""

from __future__ import annotations

import importlib.util

import numpy as np

from .models import Word

MIN_SIDE = 200  # 区域短边下限：低于这个值 det 模型基本检不出字（实测见模块 docstring）
_ENGINE_MODULE = "rapidocr_onnxruntime"
_PIP_NAME = "rapidocr-onnxruntime"
_default_engine = None  # 模型加载一次就够，跨实例复用


class OcrError(RuntimeError):
    """OCR 不可用或调用失败。"""


def available() -> bool:
    """rapidocr-onnxruntime 是否可用（只查模块能不能导入，不加载模型）。"""
    return importlib.util.find_spec(_ENGINE_MODULE) is not None


def _build_engine():
    """懒加载 RapidOCR。模型初始化约 1s，不该在 import 时付。"""
    global _default_engine
    if _default_engine is None:
        if not available():
            raise OcrError(
                f"缺少 {_PIP_NAME}（模块 {_ENGINE_MODULE}），"
                f'请执行 python -m pip install -e ".[ocr]"'
            )
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:  # 装了但坏掉
            raise OcrError(f"{_ENGINE_MODULE} 导入失败：{exc}") from exc
        _default_engine = RapidOCR()
    return _default_engine


class Ocr:
    """RapidOCR 封装。`engine` 可注入，单测不需要装模型。"""

    def __init__(self, languages: tuple[str, ...] = ("ch",), *, engine=None) -> None:
        self.languages = languages
        self._engine = engine

    def available(self) -> bool:
        """注入引擎时视为可用，否则看依赖是否装上。"""
        return self._engine is not None or available()

    def read(
        self,
        image: np.ndarray,
        *,
        box: tuple[int, int, int, int] | None = None,
        min_score: float = 0.5,
    ) -> list[Word]:
        """读一块逻辑图（或整帧），返回按 y 再 x 排序的文字块。

        `box` 只用于裁剪，返回的 `Word.box` 始终是**传入图像**的坐标系。当前唯一
        调用方 `vision.Vision._read` 传的是 `Frame.logical`，所以出来的就是逻辑坐标。
        """
        crop, ox, oy = _crop(image, box)
        if crop is None:
            return []

        words: list[Word] = []
        for points, text, score in _parse(self._engine_for_read()(crop)):
            label = str(text).strip()
            if not label or float(score) < min_score:
                continue
            words.append(Word(text=label, box=_bbox(points, ox, oy), score=round(float(score), 4)))
        words.sort(key=lambda w: (w.box[1], w.box[0]))
        return words

    def row(
        self, image: np.ndarray, box: tuple[int, int, int, int], *, max_gap: int = 18
    ) -> list[list[Word]]:
        """把文字块聚成行，供列表类界面（地宫列表/设施列表）消费。"""
        return group_rows(self.read(image, box=box), max_gap=max_gap)

    def _engine_for_read(self):
        if self._engine is None:
            self._engine = _build_engine()
        return self._engine


def group_rows(words: list[Word], *, max_gap: int = 18, max_x_gap: int = 0) -> list[list[Word]]:
    """把文字块聚成行，行内按 x 排序。

    按竖直中心聚类：与当前行中心差超过 `max_gap` 就另起一行。`max_gap` 是**中心差**
    阈值而不是框边距——同一行字高度不一，用边距会把大小字拆成两行。

    `max_x_gap > 0` 时再把同一行里横向隔得远的块拆开。屏幕上同一个 y 带经常并排放着
    互不相关的东西：大世界顶部「难度2399」和右边的「4月10日黄昏」中心只差 10px，
    不分家就会被当成一行——文本拼成「…难度23994月10日…」，难度读成 `23994`，
    合框还横跨整个屏幕，反推出来的点位落在两者中间（实测落点 x=493、y=-60）。

    单独拿出来是因为 `dungeon.read` 要先拿到整块词表再分行（`Ocr.row` 会自己再跑一遍
    OCR，同一区域读两次既慢又可能给出不同结果）。
    """
    rows: list[list[Word]] = []
    centers: list[float] = []
    for word in sorted(words, key=lambda w: (w.center[1], w.center[0])):
        cy = word.center[1]
        if rows and abs(cy - centers[-1]) <= max_gap:
            rows[-1].append(word)
            centers[-1] = sum(w.center[1] for w in rows[-1]) / len(rows[-1])
        else:
            rows.append([word])
            centers.append(float(cy))
    for row in rows:
        row.sort(key=lambda w: w.box[0])
    if max_x_gap > 0:
        return _split_runs(rows, max_x_gap)
    return rows


def _split_runs(rows: list[list[Word]], max_x_gap: int) -> list[list[Word]]:
    """按横向间距把每行切成若干段：隔得远的两块本来就不是一句话。"""
    runs: list[list[Word]] = []
    for row in rows:
        run = [row[0]]
        for word in row[1:]:
            if word.box[0] - run[-1].box[2] > max_x_gap:
                runs.append(run)
                run = [word]
            else:
                run.append(word)
        runs.append(run)
    return runs


def _crop(
    image: np.ndarray, box: tuple[int, int, int, int] | None
) -> tuple[np.ndarray | None, int, int]:
    """裁剪并统一成三通道 BGR。返回 (图, x 偏移, y 偏移)；区域为空时返回 None。"""
    if image is None or image.size == 0:
        return None, 0, 0
    canvas = image
    if canvas.ndim == 2:
        canvas = np.stack([canvas] * 3, axis=-1)
    elif canvas.ndim == 3 and canvas.shape[2] == 4:
        canvas = canvas[:, :, :3]

    if box is None:
        return np.ascontiguousarray(canvas), 0, 0

    h, w = canvas.shape[:2]
    x1 = max(0, min(int(box[0]), w))
    y1 = max(0, min(int(box[1]), h))
    x2 = max(x1, min(int(box[2]), w))
    y2 = max(y1, min(int(box[3]), h))
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None, 0, 0
    return np.ascontiguousarray(canvas[y1:y2, x1:x2]), x1, y1


def _parse(raw) -> list[tuple[object, str, float]]:
    """把引擎输出统一成 [(框, 文本, 分数)]。

    兼容三种形态：`(结果, 耗时)` 元组（1.x）、带 `boxes/txts/scores` 的对象（2.x）、
    以及裸列表。引擎版本会变，解析在这里收口，别让版本差异渗到调用方。
    """
    if isinstance(raw, tuple):
        raw = raw[0] if raw else None
    if raw is None:
        return []
    if hasattr(raw, "boxes") and hasattr(raw, "txts"):
        scores = getattr(raw, "scores", None)
        if scores is None:
            scores = [1.0] * len(raw.txts)
        return [
            (box, text, score)
            for box, text, score in zip(raw.boxes, raw.txts, scores, strict=False)
        ]
    items = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            items.append((item[0], item[1], item[2]))
    return items


def _bbox(points, ox: int, oy: int) -> tuple[int, int, int, int]:
    """四点（或多点）框 → (x1, y1, x2, y2)，并加上裁剪偏移。"""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return (
        int(round(min(xs))) + ox,
        int(round(min(ys))) + oy,
        int(round(max(xs))) + ox,
        int(round(max(ys))) + oy,
    )
