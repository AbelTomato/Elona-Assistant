"""模板匹配层测试：用合成资产验证装载校验、ROI 展开、掩膜与多命中。"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from elona.geometry import Frame, Viewport
from elona.models import LOGICAL_W, Hit, Observation, Word
from elona.vision import PHASES, PROBE, PhaseSpec, TemplateError, Templates, Vision, _verify_score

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
    assert len(templates) == 140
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


def test_masked_match_rejects_brightness_only_region(tmp_path):
    """亮度接近、图案不对的地面不许命中。

    实测：城市空地对着 `tomat_world_portal` 报 0.990，去均值只有 0.209；同一帧上
    34 条掩膜模板有 23 条靠这个偏差过了阈值。所以掩膜路径也必须去均值。
    """
    rows = np.linspace(90, 150, 40, dtype=np.uint8)  # 竖直渐变模板，std≈17
    base = np.tile(rows[:, None], (1, 60))
    mask = np.full((40, 60), 255, np.uint8)
    rng = np.random.default_rng(9)
    ground = np.clip(120 + rng.integers(-10, 11, (40, 60, 3), dtype=np.int16), 0, 255).astype(
        np.uint8
    )
    img = np.full((900, 1600, 3), 120, np.uint8)  # 与模板同亮度的平底，避免边界梯度干扰
    img[200:240, 300:360] = ground

    assets = build(
        tmp_path,
        {"t": spec("t.png", (0, 0, 1600, 900), threshold=0.5, mask_file="m.png")},
        {"t.png": base, "m.png": mask},
    )
    templates = Templates(assets).load()

    assert templates.best(frame_of(img), "t") is None


def test_verify_score_ignores_brightness_level():
    """复核函数本身必须去均值：同亮度、不同图案的相关只能是 0 附近。

    这是上一条的微观版本——直接钉住 `_verify_score`。旧口径（不减均值）在同样输入上
    给出 0.988，是那 23 条伪命中的直接来源。
    """
    rows = np.linspace(90, 150, 40, dtype=np.uint8)
    template = np.tile(rows[:, None], (1, 60))
    rng = np.random.default_rng(9)
    ground = np.clip(120 + rng.integers(-10, 11, (40, 60), dtype=np.int16), 0, 255).astype(np.uint8)
    mask = np.full((40, 60), 255, np.uint8)

    assert abs(_verify_score(template, ground, mask)) < 0.3
    # 真命中仍应满分：同一块贴上去，相关≈1
    assert _verify_score(template, template, mask) > 0.99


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


# ---------- 阶段采样（Vision.see） ----------


class FakeOcr:
    """只回填固定词的假 OCR，记录被问到的区域。"""

    def __init__(self, words):
        self.words = words
        self.calls = []

    def read(self, image, *, box=None, min_score=0.5):
        self.calls.append(box)
        return list(self.words)


class StubTemplates:
    """只回放"哪几个模板命中"的假模板集：用来验按需读取的分支，不依赖真实素材。"""

    def __init__(self, real, hits):
        self.specs = real.specs
        self._hits = hits

    def match(self, frame, name, *, limit=1):
        return self._hits.get(name, [])[:limit]


def see_assets(tmp_path, extra_entries=None):
    """两个阶段的资产：alpha 查 a.png / b.png，beta 查 b.png。"""
    a, b = patch(seed=11), patch(seed=12)
    img = canvas()
    paste(img, a, 200, 200)
    entries = {
        "alpha_tpl": spec("a.png", (150, 150, 500, 400)),
        "beta_tpl": spec("b.png", (600, 600, 1000, 850)),
    }
    entries.update(extra_entries or {})
    assets = build(tmp_path, entries, {"a.png": a, "b.png": b})
    return Templates(assets).load(), frame_of(img)


def test_see_only_samples_phase_subset(tmp_path):
    templates, frame = see_assets(tmp_path)
    phases = {
        "alpha": PhaseSpec(name="alpha", templates=("alpha_tpl",)),
        "beta": PhaseSpec(name="beta", templates=("beta_tpl",)),
    }
    vision = Vision(templates, phases=phases)

    obs = vision.see(frame, phase_hint="alpha")
    assert list(obs.hits) == ["alpha_tpl"]
    assert obs.phase == "alpha"
    assert obs.viewport == (0, 0, 1600, 900)
    assert obs.ts > 0


def test_see_unknown_phase_falls_back_to_probe(tmp_path):
    templates, frame = see_assets(tmp_path)
    vision = Vision(templates, phases={"alpha": PhaseSpec(name="alpha", templates=("alpha_tpl",))})

    obs = vision.see(frame, phase_hint="nowhere")
    assert obs.unreadable[0] == "phase:nowhere"
    # PROBE 里的模板这份资产没有，必须报出来而不是静默返回空
    assert all(item.startswith("template:") for item in obs.unreadable[1:])


def test_see_reports_template_missing_from_bundle(tmp_path):
    templates, frame = see_assets(tmp_path)
    phases = {"alpha": PhaseSpec(name="alpha", templates=("alpha_tpl", "ghost"))}
    obs = Vision(templates, phases=phases).see(frame, phase_hint="alpha")
    assert "template:ghost" in obs.unreadable


def test_see_flags_follow_hits(tmp_path):
    templates, frame = see_assets(tmp_path)
    phases = {
        "alpha": PhaseSpec(
            name="alpha",
            templates=("alpha_tpl", "beta_tpl"),
            flags=(("has_alpha", "alpha_tpl"), ("has_beta", "beta_tpl")),
        )
    }
    obs = Vision(templates, phases=phases).see(frame, phase_hint="alpha")
    assert obs.flags == {"has_alpha": True, "has_beta": False}


def test_see_skips_ocr_by_default(tmp_path):
    """默认不读文字：一次识别 1.6–3.2s，不能塞进每帧。"""
    templates, frame = see_assets(tmp_path)
    ocr = FakeOcr([Word(text="韦尔尼斯", box=(600, 40, 760, 70))])
    phases = {"alpha": PhaseSpec(name="alpha", templates=("alpha_tpl",), text=((0, 0, 1600, 240),))}

    obs = Vision(templates, ocr, phases=phases).see(frame, phase_hint="alpha")
    assert obs.words == []
    assert ocr.calls == []
    assert "ocr" not in obs.unreadable


def test_see_reads_text_regions_on_request(tmp_path):
    templates, frame = see_assets(tmp_path)
    words = [Word(text="韦尔尼斯", box=(600, 40, 760, 70), score=0.93)]
    ocr = FakeOcr(words)
    phases = {"alpha": PhaseSpec(name="alpha", templates=("alpha_tpl",), text=((0, 0, 1600, 240),))}
    obs = Vision(templates, ocr, phases=phases).see(frame, phase_hint="alpha", read_text=True)

    assert [w.text for w in obs.words] == ["韦尔尼斯"]
    assert obs.text() == "韦尔尼斯"
    assert ocr.calls == [(0, 0, 1600, 240)]
    assert "ocr" not in obs.unreadable


def test_see_text_box_overrides_phase_regions(tmp_path):
    templates, frame = see_assets(tmp_path)
    ocr = FakeOcr([Word(text="地宫", box=(700, 500, 760, 530))])
    phases = {"alpha": PhaseSpec(name="alpha", templates=("alpha_tpl",), text=((0, 0, 1600, 240),))}
    obs = Vision(templates, ocr, phases=phases).see(
        frame, phase_hint="alpha", read_text=True, text_box=(300, 400, 1200, 700)
    )
    assert ocr.calls == [(300, 400, 1200, 700)]
    assert obs.text() == "地宫"


def test_see_marks_missing_ocr_without_crashing(tmp_path):
    templates, frame = see_assets(tmp_path)
    phases = {"alpha": PhaseSpec(name="alpha", templates=("alpha_tpl",), text=((0, 0, 1600, 240),))}
    obs = Vision(templates, phases=phases).see(frame, phase_hint="alpha", read_text=True)
    assert obs.words == []
    assert "ocr" in obs.unreadable


def test_see_marks_unknown_text_region(tmp_path):
    """要求读文字但阶段没声明区域，也不能静默返回空。"""
    templates, frame = see_assets(tmp_path)
    phases = {"alpha": PhaseSpec(name="alpha", templates=("alpha_tpl",))}
    obs = Vision(templates, FakeOcr([]), phases=phases).see(
        frame, phase_hint="alpha", read_text=True
    )
    assert "text" in obs.unreadable


def test_see_reads_the_confirm_title_only_when_the_dialog_is_up():
    """两种绿确认框共用一个按钮，只能读标题区分；没框的时候不该花这次 OCR。"""
    real = Templates(ASSETS).load()
    confirm = Hit(name="worldmap_confirm", score=0.9, box=(1174, 608, 1308, 662))
    ocr = FakeOcr([Word(text="这个地宫的门已经消失了", box=(881, 361, 1263, 397), score=0.77)])
    frame = frame_of(canvas())

    quiet = Vision(StubTemplates(real, {}), ocr).see(frame, phase_hint="map")
    assert quiet.words == [] and ocr.calls == []

    loud = Vision(StubTemplates(real, {"worldmap_confirm": [confirm]}), ocr).see(
        frame, phase_hint="map"
    )
    assert loud.text() == "这个地宫的门已经消失了"
    assert ocr.calls == [(560, 340, 1050, 415)]


def test_see_reads_the_battle_dialog_body_only_when_auto_confirm_is_up():
    """挂机中的「自动战斗」弹窗要靠正文认（大爹地出现 vs 正常开挂机）；没框不读。"""
    real = Templates(ASSETS).load()
    confirm = Hit(name="auto_confirm", score=0.93, box=(1030, 606, 1185, 659))
    ocr = FakeOcr(
        [
            Word(text="当前地图出现大爹地", box=(782, 406, 1114, 457), score=0.9),
            Word(text="自动战斗结束", box=(1137, 408, 1360, 457), score=0.9),
        ]
    )
    frame = frame_of(canvas())

    quiet = Vision(StubTemplates(real, {}), ocr).see(frame, phase_hint="enter")
    assert quiet.words == [] and ocr.calls == []

    loud = Vision(StubTemplates(real, {"auto_confirm": [confirm]}), ocr).see(
        frame, phase_hint="enter"
    )
    assert "大爹地" in loud.text()
    assert ocr.calls == [(480, 340, 1110, 480)]


def test_see_only_narrows_and_skips_ocr(tmp_path):
    templates, frame = see_assets(tmp_path)
    ocr = FakeOcr([Word(text="不该被读", box=(0, 0, 10, 10))])
    phases = {
        "alpha": PhaseSpec(
            name="alpha", templates=("alpha_tpl", "beta_tpl"), text=((0, 0, 1600, 240),)
        )
    }
    obs = Vision(templates, ocr, phases=phases).see(frame, phase_hint="alpha", only=["alpha_tpl"])

    assert list(obs.hits) == ["alpha_tpl"]
    assert ocr.calls == []
    assert obs.words == []


def test_observation_roundtrip():
    obs = Observation(
        phase="map",
        viewport=(0, 0, 2225, 1035),
        hits={"hud": [Hit(name="hud", score=0.91, box=(0, 0, 10, 10), anchor=(4, 5))]},
        words=[Word(text="托马特", box=(1, 2, 30, 40), score=0.8)],
        flags={"hud": True},
        unreadable=["ocr"],
        ts=1.5,
    )
    again = Observation.from_dict(obs.to_dict())
    assert again.to_dict() == obs.to_dict()


def test_phase_sets_match_real_assets():
    """阶段表里点到的模板必须都在资产里，且每个模板都归属至少一个阶段。"""
    templates = Templates(ASSETS).load()
    used = set()
    for phase, phase_spec in PHASES.items():
        unknown = [n for n in phase_spec.templates if n not in templates.specs]
        assert not unknown, f"{phase} 引用了不存在的模板：{unknown}"
        used.update(phase_spec.templates)
    assert set(PROBE) <= set(templates.specs)
    assert used == set(templates.specs), f"未归入阶段的模板：{sorted(set(templates.specs) - used)}"


# ---------- 高通：夜间压暗的精灵也要认得出 ----------


def test_highpass_finds_a_sprite_that_the_night_dimmed(tmp_path):
    """夜里大世界整片压暗：入口建筑均值 13/标准差 7.8，白天是 100/33。

    掩膜路径的 `TM_CCORR_NORMED` 不减均值，暗处那座城堡掉到 0.31、连候选峰都进不去，
    策略于是退化成"按标签偏移猜点位"，猜进右侧图标列就点开面板。高通把整体亮度拿掉后
    同一帧上它是 0.89。这条用例直接钉住"暗的也要认出来"。
    """
    base = patch(40, 60, seed=13)
    mask = np.full((40, 60), 255, np.uint8)
    mask[:2, :] = mask[-2:, :] = mask[:, :2] = mask[:, -2:] = 0

    plain = canvas(seed=6)
    paste(plain, base, 300, 200)
    dark = plain.copy()
    # 只有入口那块被压到 25% 亮度（夜间地图：玩家周围一圈亮、远处压暗）
    dark[200:240, 300:360] = (dark[200:240, 300:360] * 0.25).astype(np.uint8)

    assets = build(
        tmp_path,
        {
            "dim": spec("t.png", (200, 150, 700, 500), mask_file="mask.png", threshold=0.85),
            "dim_hp": spec(
                "t.png",
                (200, 150, 700, 500),
                mask_file="mask.png",
                threshold=0.85,
                highpass=True,
            ),
        },
        {"t.png": base, "mask.png": mask},
    )
    templates = Templates(assets).load()
    frame = frame_of(dark)

    assert templates.specs["dim_hp"].highpass is True
    assert templates.specs["dim"].highpass is False
    assert templates.match(frame, "dim") == []
    hit = templates.match(frame, "dim_hp")[0]
    assert hit.score > 0.85 and hit.center[0] > 300


def test_highpass_does_not_make_flat_darkness_a_hit(tmp_path):
    """高通不等于"随便给分"：纯黑区域对同一个精灵仍不许命中。"""
    base = patch(40, 60, seed=13)
    mask = np.full((40, 60), 255, np.uint8)
    img = canvas(seed=6)
    img[:] = 6  # 整块压到近黑
    assets = build(
        tmp_path,
        {"hp": spec("t.png", (0, 0, 800, 600), mask_file="m.png", highpass=True)},
        {"t.png": base, "m.png": mask},
    )
    assert Templates(assets).load().match(frame_of(img), "hp") == []


def test_entrance_sprites_report_several_hits(tmp_path):
    """一屏可以好几座地宫：入口精灵按 role 放开到 4 颗，别只看见最亮那颗。"""
    block = patch(40, 60, seed=17)
    img = canvas(seed=8)
    for x in (120, 520, 900):
        paste(img, block, x, 300)
    assets = build(
        tmp_path,
        {"ent": spec("t.png", (0, 150, 1600, 800), role="entrance")},
        {"t.png": block},
    )
    vision = Vision(Templates(assets).load(), phases={"p": PhaseSpec(name="p", templates=("ent",))})

    obs = vision.see(frame_of(img), phase_hint="p")
    assert len(obs.hits["ent"]) == 3
