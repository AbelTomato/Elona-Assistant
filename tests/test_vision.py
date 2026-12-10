"""模板匹配层测试：用合成资产验证装载校验、ROI 展开、掩膜与多命中。"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from elona.geometry import Frame, Viewport
from elona.models import LOGICAL_W
from elona.vision import TemplateError, Templates

ASSETS = "assets"


# ---------- 夹具 ----------


def patch(h: int = 40, w: int = 60, seed: int = 7) -> np.ndarray:
    """有纹理、可区分的灰度小块，用作模板。"""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (h, w), dtype=np.uint8)
    return cv2.GaussianBlur(raw, (3, 3), 0)


def canvas(width: int = 1600, height: int = 900, seed: int = 1) -> np.ndarray:
    """噪声底图：避免 CCOEFF 在平坦区域出现伪高分。"""
    rng = np.random.default_rng(seed)
    gray = rng.integers(30, 90, (height, width), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def paste(img: np.ndarray, block: np.ndarray, x: int, y: int) -> None:
    h, w = block.shape[:2]
    img[y : y + h, x : x + w] = cv2.cvtColor(block, cv2.COLOR_GRAY2BGR)


def frame_of(img: np.ndarray) -> Frame:
    h, w = img.shape[:2]
    return Frame(img, Viewport(0, 0, w, h))


def build(tmp_path, entries: dict, images: dict[str, np.ndarray]):
    """落一份最小资产：templates/ 目录 + templates.json。"""
    tdir = tmp_path / "templates"
    tdir.mkdir(parents=True)
    for name, image in images.items():
        cv2.imwrite(str(tdir / name), image)
    (tmp_path / "templates.json").write_text(json.dumps(entries), encoding="utf-8")
    return tmp_path


def spec(file: str, search, **extra) -> dict:
    entry = {"file": file, "search": list(search), "threshold": 0.9}
    entry.update(extra)
    return entry


# ---------- 装载 ----------


def test_load_real_assets():
    templates = Templates(ASSETS).load()
    assert len(templates) == 117
    assert templates.specs["dpad_up_arrow"].direction == "up"


def test_load_rejects_missing_image(tmp_path):
    assets = build(tmp_path, {"ghost": spec("ghost.png", (0, 0, 100, 100))}, {})
    with pytest.raises(TemplateError, match="图片不存在"):
        Templates(assets).load()


def test_load_rejects_search_outside_asset_space(tmp_path):
    assets = build(tmp_path, {"wide": spec("t.png", (1500, 0, 1700, 100))}, {"t.png": patch()})
    with pytest.raises(TemplateError, match="逻辑空间"):
        Templates(assets).load()


def test_load_rejects_bad_threshold(tmp_path):
    assets = build(
        tmp_path, {"bad": spec("t.png", (0, 0, 100, 100), threshold=1.5)}, {"t.png": patch()}
    )
    with pytest.raises(TemplateError, match="threshold"):
        Templates(assets).load()


def test_load_collects_all_problems(tmp_path):
    assets = build(
        tmp_path,
        {
            "a": spec("ghost.png", (0, 0, 100, 100)),
            "b": spec("b.png", (0, 0, 100, 100), threshold=0),
        },
        {"b.png": patch()},
    )
    with pytest.raises(TemplateError, match="2 处问题"):
        Templates(assets).load()


# ---------- 匹配 ----------


def test_match_reports_box_of_known_position(tmp_path):
    block = patch()
    img = canvas()
    paste(img, block, 300, 200)
    assets = build(tmp_path, {"t": spec("t.png", (200, 150, 700, 500))}, {"t.png": block})
    templates = Templates(assets).load()

    hits = templates.match(frame_of(img), "t")
    assert len(hits) == 1
    assert hits[0].box == (300, 200, 360, 240)
    assert hits[0].score > 0.99


def test_match_filters_by_threshold_but_best_does_not(tmp_path):
    block = patch()
    img = canvas()
    paste(img, block, 300, 200)
    rng = np.random.default_rng(3)
    noise = rng.integers(-6, 7, (40, 60, 1)).astype(np.int16)
    img[200:240, 300:360] = np.clip(img[200:240, 300:360].astype(np.int16) + noise, 0, 255)

    assets = build(
        tmp_path, {"t": spec("t.png", (200, 150, 700, 500), threshold=1.0)}, {"t.png": block}
    )
    templates = Templates(assets).load()
    frame = frame_of(img)

    assert templates.match(frame, "t") == []
    best = templates.best(frame, "t")
    assert best is not None and 0.8 < best.score < 1.0


def test_match_limit_returns_distinct_peaks(tmp_path):
    block = patch()
    img = canvas()
    paste(img, block, 260, 300)
    paste(img, block, 520, 300)
    assets = build(tmp_path, {"t": spec("t.png", (200, 250, 800, 400))}, {"t.png": block})
    templates = Templates(assets).load()

    hits = templates.match(frame_of(img), "t", limit=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score
    assert {h.box[:2] for h in hits} == {(260, 300), (520, 300)}


def test_hit_center_uses_anchor(tmp_path):
    block = patch()
    img = canvas()
    paste(img, block, 300, 200)
    assets = build(
        tmp_path, {"t": spec("t.png", (200, 150, 700, 500), anchor=[10, 5])}, {"t.png": block}
    )
    templates = Templates(assets).load()

    hit = templates.match(frame_of(img), "t")[0]
    assert hit.center == (310, 205)


def test_roi_smaller_than_template_yields_nothing(tmp_path):
    block = patch(40, 60)
    img = canvas()
    paste(img, block, 320, 320)
    assets = build(tmp_path, {"t": spec("t.png", (300, 300, 340, 330))}, {"t.png": block})
    templates = Templates(assets).load()
    frame = frame_of(img)

    assert templates.best(frame, "t") is None
    assert templates.match(frame, "t") == []


def test_unknown_template_raises(tmp_path):
    assets = build(tmp_path, {"t": spec("t.png", (0, 0, 100, 100))}, {"t.png": patch()})
    templates = Templates(assets).load()
    with pytest.raises(TemplateError, match="未知模板"):
        templates.match(frame_of(canvas()), "nope")


# ---------- 宽画布对位 ----------


def test_wide_canvas_finds_right_pinned_template(tmp_path):
    block = patch()
    img = canvas(width=2225)
    paste(img, block, 2100, 150)
    assets = build(tmp_path, {"t": spec("t.png", (1500, 100, 1600, 300))}, {"t.png": block})
    templates = Templates(assets).load()
    frame = frame_of(img)

    assert frame.extra_w == 625
    hits = templates.match(frame, "t")
    assert hits and hits[0].box[0] == 2100


def test_wide_canvas_finds_left_pinned_template(tmp_path):
    block = patch()
    img = canvas(width=2225)
    paste(img, block, 30, 150)
    assets = build(tmp_path, {"t": spec("t.png", (10, 100, 120, 300))}, {"t.png": block})
    templates = Templates(assets).load()

    hits = templates.match(frame_of(img), "t")
    assert hits and hits[0].box[0] == 30


def test_wide_canvas_finds_centered_template(tmp_path):
    """ROI 在中间时，元素可能落在任意对位，展开窗口要覆盖到。"""
    block = patch()
    img = canvas(width=2225)
    paste(img, block, 800 + 312, 400)
    assets = build(tmp_path, {"t": spec("t.png", (760, 350, 900, 520))}, {"t.png": block})
    templates = Templates(assets).load()

    hits = templates.match(frame_of(img), "t")
    assert hits and hits[0].box[0] == 1112


# ---------- 掩膜 ----------


def test_mask_ignores_dynamic_element(tmp_path):
    base = patch(40, 60, seed=11)
    plain = canvas(seed=5)
    paste(plain, base, 300, 200)

    runtime = plain.copy()
    rng = np.random.default_rng(21)
    runtime[200:240, 330:360] = rng.integers(0, 255, (40, 30, 3), dtype=np.uint8)

    mask = np.zeros((40, 60), np.uint8)
    mask[:, :30] = 255

    plain_assets = build(
        tmp_path / "a", {"t": spec("t.png", (200, 150, 700, 500))}, {"t.png": base}
    )
    masked_assets = build(
        tmp_path / "b",
        {"t": spec("t.png", (200, 150, 700, 500), mask_file="mask.png")},
        {"t.png": base, "mask.png": mask},
    )
    plain_t = Templates(plain_assets).load()
    masked_t = Templates(masked_assets).load()
    frame = frame_of(runtime)

    assert plain_t.best(frame, "t").score < 0.9
    assert masked_t.match(frame, "t")[0].score > 0.95


def test_mask_size_mismatch_raises(tmp_path):
    base = patch(40, 60)
    bad_mask = np.full((20, 30), 255, np.uint8)
    assets = build(
        tmp_path,
        {"t": spec("t.png", (200, 150, 700, 500), mask_file="m.png")},
        {"t.png": base, "m.png": bad_mask},
    )
    templates = Templates(assets).load()
    img = canvas()
    paste(img, base, 300, 200)
    with pytest.raises(TemplateError, match="尺寸不一致"):
        templates.match(frame_of(img), "t")


def test_flat_region_is_never_a_hit(tmp_path):
    """近常数块上 cv2 的归一化会数值爆炸（实测给暗区报 0.97），必须复核后丢弃。"""
    assets = build(
        tmp_path, {"t": spec("t.png", (0, 0, 600, 600), threshold=0.5)}, {"t.png": patch()}
    )
    templates = Templates(assets).load()
    flat = np.full((600, 600, 3), 5, np.uint8)

    assert templates.best(frame_of(flat), "t") is None


def test_masked_match_rejects_low_contrast_region(tmp_path):
    """掩膜路径用 CCORR（不减均值），亮度整体缩放的暗区会给高分，按对比度拦掉。"""
    base = patch(40, 60, seed=13)
    mask = np.full((40, 60), 255, np.uint8)
    assets = build(
        tmp_path,
        {"t": spec("t.png", (0, 0, 600, 600), threshold=0.5, mask_file="m.png")},
        {"t.png": base, "m.png": mask},
    )
    templates = Templates(assets).load()
    flat = np.full((600, 600, 3), 5, np.uint8)

    assert templates.best(frame_of(flat), "t") is None


# ---------- 批量与方向 ----------


def test_match_any_keeps_only_hits(tmp_path):
    found = patch(seed=31)
    missing = patch(seed=32)
    img = canvas()
    paste(img, found, 300, 200)
    assets = build(
        tmp_path,
        {
            "found": spec("found.png", (200, 150, 700, 500)),
            "missing": spec("missing.png", (200, 150, 700, 500)),
        },
        {"found.png": found, "missing.png": missing},
    )
    templates = Templates(assets).load()

    out = templates.match_any(frame_of(img), ["found", "missing"])
    assert list(out) == ["found"]


def test_directions_picks_best_per_direction(tmp_path):
    strong = patch(seed=41)
    weak = patch(seed=42)
    img = canvas()
    paste(img, strong, 300, 400)
    assets = build(
        tmp_path,
        {
            "dpad_up_arrow": spec(
                "up.png", (250, 350, 600, 550), threshold=0.85, role="dpad_arrow"
            ),
            "alt_up": spec("alt.png", (250, 350, 600, 550), threshold=0.5, role="dpad_arrow"),
            "dpad_left_arrow": spec(
                "left.png", (250, 350, 600, 550), threshold=0.5, role="dpad_arrow"
            ),
        },
        {"up.png": strong, "alt.png": weak, "left.png": weak},
    )
    templates = Templates(assets).load()

    found = templates.directions(frame_of(img))
    assert "up" in found
    assert found["up"].name == "dpad_up_arrow"


def test_directions_ignores_exit_markers(tmp_path):
    """出口标记带 direction 但语义不是按键位置，不能混进方向键集合。"""
    block = patch()
    img = canvas()
    paste(img, block, 300, 400)
    assets = build(
        tmp_path,
        {"city_exit_down": spec("t.png", (250, 350, 600, 550), direction="down", role="city_exit")},
        {"t.png": block},
    )
    templates = Templates(assets).load()

    assert templates.directions(frame_of(img)) == {}
    assert templates.specs["city_exit_down"].direction == "down"


def test_direction_inferred_from_dpad_name(tmp_path):
    block = patch()
    assets = build(
        tmp_path,
        {"dpad_right_arrow": spec("t.png", (0, 0, 300, 300), role="dpad_arrow")},
        {"t.png": block},
    )
    templates = Templates(assets).load()
    assert templates.specs["dpad_right_arrow"].direction == "right"


def test_asset_space_constant_matches_config():
    assert LOGICAL_W == 1600
