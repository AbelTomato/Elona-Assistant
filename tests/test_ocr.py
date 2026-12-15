"""OCR 封装测试：注入假引擎，验证裁剪偏移、过滤、排序、分行与降级。"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from cv2 import imread  # noqa: F401  (仅为保持与其它测试一致的依赖面)

from elona import ocr as ocr_mod
from elona.geometry import Frame, Viewport
from elona.models import Word
from elona.ocr import Ocr, OcrError, available, group_rows
from elona.vision import PhaseSpec, Templates, Vision


def box(x1: int, y1: int, x2: int, y2: int) -> list[list[float]]:
    """四点框（左上、右上、右下、左下），与引擎输出一致。"""
    return [
        [float(x1), float(y1)],
        [float(x2), float(y1)],
        [float(x2), float(y2)],
        [float(x1), float(y2)],
    ]


class FakeEngine:
    """按预定结果返回的假引擎，同时记录被喂进来的图像尺寸。"""

    def __init__(self, items, *, wrap="tuple"):
        self.items = items
        self.wrap = wrap
        self.shapes = []

    def __call__(self, image):
        self.shapes.append(image.shape)
        if self.wrap == "tuple":
            return self.items, 0.01
        if self.wrap == "object":
            return _FakeOutput(self.items)
        return self.items


class _FakeOutput:
    """模仿 rapidocr 2.x 的返回对象。"""

    def __init__(self, items):
        self.boxes = [item[0] for item in items]
        self.txts = [item[1] for item in items]
        self.scores = [item[2] for item in items]


def image(h: int = 900, w: int = 1600) -> np.ndarray:
    return np.zeros((h, w, 3), np.uint8)


# ---------- 依赖探测 ----------


def test_available_mirrors_import_capability():
    expected = importlib.util.find_spec("rapidocr_onnxruntime") is not None
    assert available() is expected


def test_injected_engine_counts_as_available():
    assert Ocr(engine=FakeEngine([])).available() is True


def test_read_raises_when_engine_missing(monkeypatch):
    monkeypatch.setattr(ocr_mod, "available", lambda: False)
    monkeypatch.setattr(ocr_mod, "_default_engine", None)
    with pytest.raises(OcrError, match="rapidocr-onnxruntime"):
        Ocr().read(image())


# ---------- 坐标与过滤 ----------


def test_read_applies_crop_offset():
    engine = FakeEngine([(box(10, 20, 60, 44), "韦尔尼斯", 0.92)])
    words = Ocr(engine=engine).read(image(), box=(300, 400, 900, 700))

    assert engine.shapes == [(300, 600, 3)]
    assert words[0].box == (310, 420, 360, 444)
    assert words[0].text == "韦尔尼斯"


def test_read_without_box_keeps_image_coordinates():
    engine = FakeEngine([(box(10, 20, 60, 44), "HP", 0.9)])
    words = Ocr(engine=engine).read(image())
    assert words[0].box == (10, 20, 60, 44)


def test_read_filters_low_score_and_blank_text():
    engine = FakeEngine(
        [
            (box(0, 0, 40, 20), "确定", 0.95),
            (box(0, 30, 40, 50), "取消", 0.21),
            (box(0, 60, 40, 80), "   ", 0.99),
        ]
    )
    words = Ocr(engine=engine).read(image(), min_score=0.5)
    assert [w.text for w in words] == ["确定"]


def test_read_sorts_by_y_then_x():
    engine = FakeEngine(
        [
            (box(500, 300, 560, 330), "第二行右", 0.9),
            (box(100, 100, 160, 130), "第一行右", 0.9),
            (box(0, 100, 80, 130), "第一行左", 0.9),
        ]
    )
    words = Ocr(engine=engine).read(image())
    assert [w.text for w in words] == ["第一行左", "第一行右", "第二行右"]


def test_read_clamps_box_and_returns_empty_when_outside():
    engine = FakeEngine([(box(0, 0, 10, 10), "x", 0.9)])
    reader = Ocr(engine=engine)

    reader.read(image(100, 200), box=(150, 50, 500, 500))
    assert engine.shapes[-1] == (50, 50, 3)

    assert reader.read(image(100, 200), box=(500, 500, 600, 600)) == []
    assert engine.shapes == [(50, 50, 3)]


def test_read_accepts_gray_and_rgba():
    engine = FakeEngine([(box(0, 0, 10, 10), "x", 0.9)])
    reader = Ocr(engine=engine)

    reader.read(np.zeros((40, 40), np.uint8))
    reader.read(np.zeros((40, 40, 4), np.uint8))
    assert [shape[2] for shape in engine.shapes] == [3, 3]


def test_read_parses_all_engine_output_shapes():
    items = [(box(0, 0, 30, 20), "数字", 0.88)]
    for wrap in ("tuple", "object", "list"):
        words = Ocr(engine=FakeEngine(items, wrap=wrap)).read(image())
        assert [w.text for w in words] == ["数字"], wrap


def test_read_handles_empty_result():
    for raw in (None, ([], 0.0)):
        engine = FakeEngine(raw, wrap="list")
        assert Ocr(engine=engine).read(image()) == []


# ---------- 分行 ----------


def test_row_groups_by_vertical_center():
    engine = FakeEngine(
        [
            (box(0, 100, 120, 130), "苹果", 0.9),
            (box(200, 104, 320, 134), "3", 0.9),
            (box(0, 140, 120, 170), "面包", 0.9),
            (box(200, 144, 320, 174), "12", 0.9),
        ]
    )
    rows = Ocr(engine=engine).row(image(), (0, 0, 1600, 900), max_gap=18)

    assert [[w.text for w in row] for row in rows] == [["苹果", "3"], ["面包", "12"]]


def test_row_splits_when_gap_exceeds_threshold():
    engine = FakeEngine(
        [
            (box(0, 100, 120, 130), "上", 0.9),
            (box(0, 200, 120, 230), "下", 0.9),
        ]
    )
    rows = Ocr(engine=engine).row(image(), (0, 0, 1600, 900), max_gap=18)
    assert len(rows) == 2


def test_group_rows_splits_a_row_on_a_wide_horizontal_gap():
    """同一 y 带上的两句话不是一行：顶部「难度2399」和右边「4月10日」合在一起会把
    难度粘成 23994，合框还横跨全屏、点位落到两者中间。"""
    words = [
        Word(text="难度2399", box=(758, 10, 903, 44)),
        Word(text="4月10日黄昏", box=(1500, 12, 1967, 46)),
    ]
    assert len(group_rows(words, max_gap=16, max_x_gap=80)) == 2
    # 不给横向阈值时保持旧行为（按 y 归一行）
    assert len(group_rows(words, max_gap=16)) == 1


def test_group_rows_keeps_a_split_label_together():
    """「难度」「2398」被 OCR 拆成两块时横向只差几个像素，必须仍是一行。"""
    words = [
        Word(text="难度", box=(758, 10, 820, 44)),
        Word(text="2398", box=(822, 12, 903, 44)),
    ]
    assert len(group_rows(words, max_gap=16, max_x_gap=80)) == 1


# ---------- 与感知层联调 ----------


def test_vision_uses_real_ocr_through_frame(monkeypatch):
    """走 Ocr（假引擎）→ Frame.logical → Observation，确认偏移与逻辑坐标一致。"""
    templates = Templates("assets").load()
    engine = FakeEngine([(box(10, 10, 90, 40), "托马特", 0.91)])
    vision = Vision(
        templates,
        Ocr(engine=engine),
        phases={"map": PhaseSpec(name="map", templates=("hud",), text=((0, 0, 1600, 240),))},
    )
    frame = Frame(np.full((900, 1600, 3), 40, np.uint8), Viewport(0, 0, 1600, 900))

    obs = vision.see(frame, phase_hint="map", read_text=True)
    assert engine.shapes == [(240, 1600, 3)]
    assert [w.text for w in obs.words] == ["托马特"]
    assert obs.words[0].box == (10, 10, 90, 40)
