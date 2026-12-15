"""采模板测试：收紧裁剪、搜索区对位、草稿往返、复核建议阈值。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from elona import harvest as h
from elona.geometry import Frame, Viewport
from elona.harvest import Draft, HarvestError
from tools import harvest as tool


def noise(shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 256, shape, dtype=np.uint8), (3, 3), 0)


def canvas(width: int = 1600, height: int = 900, level: int = 60) -> np.ndarray:
    rng = np.random.default_rng(7)
    # 视口检测要求画面 std >= 15，噪声幅度别太小，否则帧会被当成加载中
    gray = rng.integers(max(0, level - 45), min(255, level + 45), (height, width), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def gray_of(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ---------- 收紧 ----------


def test_tighten_drops_background():
    """真实背景是地板/天空这类低频面，收紧靠的是内容边缘，不是噪声。"""
    img = np.full((900, 1600, 3), 70, np.uint8)
    img[160:240, 150:250] = 220
    x1, y1, x2, y2 = h.tighten(gray_of(img), (120, 130, 290, 270))

    assert x1 > 120 and y1 > 130 and x2 < 290 and y2 < 270, "没收掉背景"
    assert x1 <= 150 and y1 <= 160 and x2 >= 250 and y2 >= 240, "把内容裁掉了"


def test_tighten_keeps_box_when_flat():
    flat = np.full((900, 1600), 90, np.uint8)
    assert h.tighten(flat, (100, 100, 300, 300)) == (100, 100, 300, 300)


def test_tighten_rejects_over_shrink():
    """亮块只占框一小块时按收紧结果裁会只剩几十像素，反而不好用——回退原框。"""
    flat = np.full((900, 1600), 90, np.uint8)
    flat[300:340, 300:340] = 220
    assert h.tighten(flat, (100, 100, 500, 500)) == (100, 100, 500, 500)


def test_tighten_ignores_tiny_box():
    flat = np.full((900, 1600), 90, np.uint8)
    assert h.tighten(flat, (10, 10, 16, 16)) == (10, 10, 16, 16)


# ---------- 搜索区 ----------


def test_expand_search_clamps_to_canvas():
    assert h.expand_search((0, 0, 100, 100)) == (0, 0, 160, 160)
    assert h.expand_search((1500, 830, 1600, 900)) == (1440, 770, 1600, 900)


def test_fit_search_shifts_right_edge_back():
    """贴右的按钮在画布上是 1700..1780，资产空间只有 1600——按 extra_w 左移回去。"""
    assert h.fit_search((1700, 200, 1780, 280), extra_w=625) == (1520, 200, 1600, 280)


def test_fit_search_keeps_box_without_extra():
    assert h.fit_search((800, 200, 900, 280), extra_w=0) == (800, 200, 900, 280)


def test_fit_search_still_covers_original_after_roi_expand():
    """`Templates._roi` 会把右边界展开 extra_w，左移之后再展开必须覆盖原位。"""
    original = (1700, 200, 1780, 280)
    fitted = h.fit_search(original, extra_w=625)
    right = min(fitted[2] + 625, 2225)

    assert fitted[0] <= original[0] and right >= original[2]


def test_crop_draft_uses_logical_scale():
    """21:9 截图裁出来的是逻辑尺寸（2559×1035 画布 2225×900，缩放约 0.87）。"""
    frame = Frame(canvas(2559, 1035), Viewport(0, 0, 2559, 1035))
    p1 = frame.to_logical((1500, 200))
    p2 = frame.to_logical((2300, 900))
    crop, tight = h.crop_draft(frame, (p1[0], p1[1], p2[0], p2[1]))

    assert frame.logical_w == 2225
    assert crop.shape[:2] == (tight[3] - tight[1], tight[2] - tight[0])
    assert crop.shape[1] == pytest.approx(800 * frame.scale, rel=0.05), (
        "裁下来的还是截图像素尺寸，说明没走逻辑画布"
    )


# ---------- 唯一性 ----------


def test_off_peak_finds_duplicate_icon():
    gray = np.full((300, 1000), 70, np.uint8)
    template = noise((40, 40), 3)
    gray[100:140, 100:140] = template
    gray[100:140, 900:940] = template

    peak = h.off_peak(gray, template, (0, 0, 1000, 300), (100, 100, 140, 140))

    assert peak is not None and peak > 0.95


def test_off_peak_low_when_unique():
    gray = np.full((300, 1000), 70, np.uint8)
    gray[100:140, 100:140] = noise((40, 40), 3)
    template = gray[100:140, 100:140].copy()

    peak = h.off_peak(gray, template, (0, 0, 1000, 300), (100, 100, 140, 140))

    assert peak is not None and peak < 0.6


# ---------- 建议阈值 ----------


def test_suggest_threshold_picks_between():
    assert h.suggest_threshold([0.96, 0.98], [0.40]) == 0.68


def test_suggest_threshold_none_when_overlap():
    assert h.suggest_threshold([0.88], [0.87]) is None


def test_suggest_threshold_needs_truth():
    assert h.suggest_threshold([], [0.5]) is None


# ---------- 草稿表 ----------


def draft(name: str = "confirm", search=(340, 240, 510, 400)) -> Draft:
    return Draft(
        name=name, file=f"{name}.png", search=search, phase="battle", frame="frame_0001.png"
    )


def test_drafts_roundtrip(tmp_path):
    path = tmp_path / h.DRAFTS_FILE
    h.write_drafts(path, [draft(), draft("back")])

    loaded = h.read_drafts(path)

    assert [d.name for d in loaded] == ["confirm", "back"]
    assert loaded[0].search == (340, 240, 510, 400)
    assert loaded[0].phase == "battle"


def test_missing_drafts_file_is_empty(tmp_path):
    assert h.read_drafts(tmp_path / "nope.json") == []


def test_broken_drafts_file_raises(tmp_path):
    path = tmp_path / h.DRAFTS_FILE
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(HarvestError):
        h.read_drafts(path)


def test_draft_entry_is_templates_json_shape():
    assert draft().entry() == {
        "file": "confirm.png",
        "search": [340, 240, 510, 400],
        "threshold": 0.90,
    }


def test_upsert_replaces_same_name():
    drafts = [draft()]
    h.upsert(drafts, draft(search=(1, 2, 3, 4)))

    assert len(drafts) == 1
    assert drafts[0].search == (1, 2, 3, 4)


def test_suggest_name_skips_used():
    assert h.suggest_name("battle", set()) == "battle_a"
    assert h.suggest_name("battle", {"battle_a", "battle_b"}) == "battle_c"


def test_save_and_load_image_with_chinese_path(tmp_path):
    path = tmp_path / "样本" / "a.png"
    h.save_image(path, canvas(64, 48))

    assert h.load_image(path).shape == (48, 64, 3)


# ---------- 复核 ----------


def put_sample(root, *, frames: int = 2, truth_has_icon: bool = True):
    """两帧：第 1 帧带按钮，第 2 帧纯噪声底。"""
    template = noise((40, 50), 11)
    for index in range(1, frames + 1):
        image = canvas(1600, 900, level=60 if index == 1 else 85)
        if index == 1 and truth_has_icon:
            image[300:340, 400:450] = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
        h.save_image(root / "battle" / h.FRAME_DIR / h.frame_name(index), image)
    h.save_image(root / h.TEMPLATE_DIR / "confirm.png", template)
    h.write_drafts(
        root / h.DRAFTS_FILE,
        [Draft("confirm", "confirm.png", (330, 230, 520, 410), phase="battle")],
    )
    return root


def test_review_reports_threshold(tmp_path, capsys):
    root = put_sample(tmp_path / "harvest")

    code = tool.review("battle", root=root, truth=[1])
    out = capsys.readouterr().out

    assert code == 0
    assert "confirm" in out and "thr=" in out


def test_review_flags_overlap_as_failure(tmp_path, capsys):
    """第 2 帧也放同一个按钮：真界面与"其它界面"分不开，必须报出来。"""
    root = put_sample(tmp_path / "harvest")
    frame2 = h.load_image(root / "battle" / h.FRAME_DIR / h.frame_name(2))
    frame2[300:340, 400:450] = h.load_image(root / h.TEMPLATE_DIR / "confirm.png")
    h.save_image(root / "battle" / h.FRAME_DIR / h.frame_name(2), frame2)

    code = tool.review("battle", root=root, truth=[1])
    out = capsys.readouterr().out

    assert code == 1
    assert tool.WARN in out


def test_review_needs_other_frames(tmp_path, capsys):
    """不给真界面序号时所有帧都算真，没有对照——只报最低分，不给阈值。"""
    root = put_sample(tmp_path / "harvest")

    code = tool.review("battle", root=root)
    out = capsys.readouterr().out

    assert code == 0
    assert "没有其它界面帧" in out


def test_review_without_drafts(tmp_path, capsys):
    code = tool.review("battle", root=tmp_path / "empty")

    assert code == 2
    assert "没有可复核的草稿" in capsys.readouterr().out


def test_review_without_frames(tmp_path, capsys):
    root = tmp_path / "harvest"
    h.write_drafts(root / h.DRAFTS_FILE, [Draft("x", "x.png", (0, 0, 10, 10))])
    h.save_image(root / h.TEMPLATE_DIR / "x.png", canvas(20, 20))

    code = tool.review("battle", root=root)

    assert code == 2
    assert "没有帧" in capsys.readouterr().out


# ---------- 不开窗：--box ----------


def scene_with_button(tmp_path, phase: str = "battle"):
    """一帧 1600×900（视口 1:1，设备坐标 == 逻辑坐标），按钮在 (400,300)-(450,340)。"""
    root = tmp_path / "harvest"
    image = canvas()
    image[300:340, 400:450] = cv2.cvtColor(noise((40, 50), 11), cv2.COLOR_GRAY2BGR)
    h.save_image(root / phase / h.FRAME_DIR / "frame_0001.png", image)
    return root


def test_take_box_writes_draft_and_preview(tmp_path):
    root = scene_with_button(tmp_path)

    code = tool.take_box("battle", "confirm", (390, 290, 460, 350), root=root)

    assert code == 0
    drafts = h.read_drafts(root / h.DRAFTS_FILE)
    assert [d.name for d in drafts] == ["confirm"]
    assert (root / h.TEMPLATE_DIR / "confirm.png").is_file()
    assert (root / "battle" / "preview_confirm.png").is_file()
    crop = h.load_image(root / h.TEMPLATE_DIR / "confirm.png")
    assert crop.shape[0] < 60 and crop.shape[1] < 70, "没收紧到按钮本体"


def test_take_box_names_automatically(tmp_path):
    root = scene_with_button(tmp_path)

    tool.take_box("battle", "", (390, 290, 460, 350), root=root)
    tool.take_box("battle", "", (390, 290, 460, 350), root=root)

    names = [d.name for d in h.read_drafts(root / h.DRAFTS_FILE)]
    assert names == ["battle_a", "battle_b"]


def test_take_box_viewport_pins_the_logical_scale(tmp_path):
    """留空自动检测时，底边黑条会被当成黑边（逻辑宽会漂 5%）；钉死视口才对得上运行时。

    2026-12-13 真机：模拟器截图底边有 23 px 黑条，`detect_viewport` 把画布读成 2559×1057，
    逻辑宽从 2133 漂到 2180；长文字模板在错的那一版上只有 0.46 分（对的那版 1.0）。
    """
    root = scene_with_button(tmp_path)
    clean = tool.take_box("battle", "clean", (390, 290, 460, 350), root=root)
    assert clean == 0
    shot = root / "battle" / h.FRAME_DIR / "frame_0001.png"
    image = h.load_image(shot)
    image[-45:, :] = 0
    h.save_image(shot, image)

    assert tool.take_box("battle", "auto", (390, 290, 460, 350), root=root) == 0
    assert (
        tool.take_box(
            "battle", "pinned", (390, 290, 460, 350), root=root, viewport=(0, 0, 1600, 900)
        )
        == 0
    )

    boxes = {d.name: d.box for d in h.read_drafts(root / h.DRAFTS_FILE)}
    assert boxes["pinned"] == boxes["clean"], "钉死视口后应与没有黑条时完全一致"
    assert boxes["auto"] != boxes["clean"], "自动检测被黑条带偏，框会整体漂"


def test_take_box_without_frames(tmp_path):
    assert tool.take_box("battle", "x", (0, 0, 20, 20), root=tmp_path / "empty") == 2


def test_take_box_rejects_tiny_box(tmp_path):
    root = scene_with_button(tmp_path)

    assert tool.take_box("battle", "x", (400, 300, 408, 308), root=root) == 1


def test_build_draft_rejects_tiny_box():
    frame = Frame(canvas(), Viewport(0, 0, 1600, 900))

    with pytest.raises(HarvestError):
        h.build_draft(frame, (10, 10, 18, 18), name="x")


def test_build_draft_box_is_crop_size():
    frame = Frame(canvas(), Viewport(0, 0, 1600, 900))

    draft, crop = h.build_draft(frame, (390, 290, 460, 350), name="x")

    assert draft.box is not None
    assert crop.shape[:2] == (draft.box[3] - draft.box[1], draft.box[2] - draft.box[0])
    assert draft.file == "x.png"
