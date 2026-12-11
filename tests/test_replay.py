"""回放测试：一致 / 分数漂移 / 缺命中 / 文字 / 视口容差 / 动作 / 早停 / 半截样本。

大部分用 `FakeVision` 钉住比对口径，最后一条跑真模板与真 `Vision`，确认"同图同代码
能逐像素复现"，以及改 ROI 后回放确实报差异。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from elona.geometry import Frame
from elona.models import Action, Hit, Observation, Word
from elona.record import Recorder, RecordError
from elona.replay import (
    Mismatch,
    brief_action,
    compare_observations,
    replay_sample,
)
from elona.vision import PhaseSpec, Templates, Vision


def canvas(width: int = 1600, height: int = 900, seed: int = 1) -> np.ndarray:
    """视口检测能认的全屏噪声图：std≈17（高于 15 的加载中门限），内容铺满四边。"""
    rng = np.random.default_rng(seed)
    gray = rng.integers(30, 90, (height, width), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def obs(
    *,
    score: float | None = 0.9,
    flags: dict | None = None,
    words: list | None = None,
    unreadable: list | None = None,
    viewport: tuple[int, int, int, int] = (0, 0, 1600, 900),
    phase: str = "map",
) -> Observation:
    hits = (
        {"hud": [Hit(name="hud", score=score, box=(10, 10, 50, 30))]} if score is not None else {}
    )
    return Observation(
        phase=phase,
        viewport=viewport,
        hits=hits,
        words=list(words or []),
        flags={"hud": score is not None} if flags is None else dict(flags),
        unreadable=list(unreadable or []),
    )


class FakeVision:
    """只吐固定读数，记录每次调用的 (phase_hint, read_text)。"""

    def __init__(self, result: Observation) -> None:
        self.result = result
        self.calls: list[tuple[str, bool]] = []

    def see(self, frame, *, phase_hint="unknown", read_text=False, **kw):
        self.calls.append((phase_hint, read_text))
        return copy.deepcopy(self.result)


def make_sample(tmp_path: Path, frames: list, *, meta: dict | None = None) -> Path:
    rec = Recorder(tmp_path, "sample")
    rec.open({"serial": "emulator-5554", **(meta or {})})
    for image, observation, action in frames:
        rec.add(image, observation, action)
    return rec.close()


@pytest.fixture
def solo(tmp_path):
    """单帧样本 + 一份可用的假识别结果。"""
    image = canvas()
    recorded = obs()
    sample = make_sample(tmp_path, [(image, recorded, None)])
    return sample, recorded


def test_identical_replay_passes(solo, tmp_path):
    sample, recorded = solo
    report = replay_sample(sample, vision=FakeVision(recorded), assets=tmp_path / "none")
    assert report.ok, report.summary()
    assert (report.frames, report.matched) == (1, 1)
    assert report.mismatch_count == 0 and not report.warnings


def test_score_drift_is_reported(solo, tmp_path):
    sample, _ = solo
    fake = FakeVision(obs(score=0.402))
    report = replay_sample(sample, vision=fake, assets=tmp_path / "none")
    assert not report.ok
    (diff,) = report.diffs
    assert diff.index == 1 and not diff.same
    (m,) = diff.mismatches
    assert (m.kind, m.item) == ("hits", "hud")
    assert m.recorded == 0.9 and m.replayed == pytest.approx(0.402)


def test_small_score_drift_is_tolerated(solo, tmp_path):
    """1e-3 的漂移在容差内：宁可漏报噪声，也不要每次回放都被浮点误差刷屏。"""
    sample, _ = solo
    report = replay_sample(sample, vision=FakeVision(obs(score=0.901)), assets=tmp_path / "none")
    assert report.ok, report.summary()


def test_missing_hit_is_reported(solo, tmp_path):
    sample, _ = solo
    # flags 显式给 True：真实场景里 flags 由 hits 推出，这里只测 hits 这一项
    fake = FakeVision(obs(score=None, flags={"hud": True}))
    report = replay_sample(sample, vision=fake, assets=tmp_path / "none")
    (m,) = report.diffs[0].mismatches
    assert m == Mismatch("hits", "hud", 0.9, None)
    assert str(m) == "hits.hud: 0.900 → 无"


def test_extra_hit_is_reported(tmp_path):
    image = canvas()
    sample = make_sample(tmp_path, [(image, obs(score=None, flags={"hud": True}), None)])
    report = replay_sample(sample, vision=FakeVision(obs(score=0.95)), assets=tmp_path / "none")
    (m,) = report.diffs[0].mismatches
    assert m == Mismatch("hits", "hud", None, 0.95)


def test_box_move_is_reported_even_if_score_holds(tmp_path):
    image = canvas()
    moved = Hit(name="hud", score=0.9, box=(12, 10, 52, 30))
    recorded = Observation(
        phase="map",
        viewport=(0, 0, 1600, 900),
        hits={"hud": [moved]},
        flags={"hud": True},
    )
    sample = make_sample(tmp_path, [(image, recorded, None)])
    report = replay_sample(sample, vision=FakeVision(obs()), assets=tmp_path / "none")
    (m,) = report.diffs[0].mismatches
    assert m.kind == "hits" and m.recorded == (12, 10, 52, 30) and m.replayed == (10, 10, 50, 30)


def test_flags_and_unreadable_are_reported(solo, tmp_path):
    sample, _ = solo
    fake = FakeVision(obs(flags={"hud": False}, unreadable=["template:x"]))
    report = replay_sample(sample, vision=fake, assets=tmp_path / "none")
    kinds = {(m.kind, m.item) for m in report.diffs[0].mismatches}
    assert kinds == {("flags", "hud"), ("unreadable", "template:x")}


def test_words_compare_and_read_text_follows_record(tmp_path):
    image = canvas()
    recorded = obs(words=[Word(text="HP 12/30", box=(10, 10, 90, 30), score=0.9)])
    sample = make_sample(tmp_path, [(image, recorded, None)])
    fake = FakeVision(obs())  # 没有文字
    report = replay_sample(sample, vision=fake, assets=tmp_path / "none")
    assert fake.calls == [("map", True)]
    (m,) = report.diffs[0].mismatches
    assert m.kind == "words"
    assert "1 词" in str(m) and "0 词" in str(m)


def test_read_text_stays_off_when_record_has_no_words(solo, tmp_path):
    sample, recorded = solo
    fake = FakeVision(recorded)
    replay_sample(sample, vision=fake, assets=tmp_path / "none")
    assert fake.calls == [("map", False)]


def test_viewport_within_tolerance_is_ignored(tmp_path):
    image = canvas()
    sample = make_sample(tmp_path, [(image, obs(viewport=(0, 0, 1600, 901)), None)])
    report = replay_sample(sample, vision=FakeVision(obs()), assets=tmp_path / "none")
    assert report.ok, report.summary()


def test_viewport_drift_is_reported(tmp_path):
    image = canvas()
    sample = make_sample(tmp_path, [(image, obs(viewport=(0, 0, 1540, 900)), None)])
    report = replay_sample(sample, vision=FakeVision(obs()), assets=tmp_path / "none")
    (m,) = report.diffs[0].mismatches
    assert m.kind == "viewport"


def test_action_compared_when_policy_given(tmp_path):
    image = canvas()
    tap = Action(kind="tap", point=(20, 20))
    sample = make_sample(tmp_path, [(image, obs(), tap)])
    report = replay_sample(
        sample,
        vision=FakeVision(obs()),
        assets=tmp_path / "none",
        policy=lambda view: Action(kind="tap", point=(21, 20)),
    )
    assert report.compared_actions == 1
    (m,) = report.diffs[0].mismatches
    assert m.kind == "action" and m.recorded == "tap (20, 20)" and m.replayed == "tap (21, 20)"


def test_action_note_does_not_count_as_diff(tmp_path):
    image = canvas()
    tap = Action(kind="tap", point=(20, 20), ms=40)
    sample = make_sample(tmp_path, [(image, obs(), tap)])
    report = replay_sample(
        sample,
        vision=FakeVision(obs()),
        assets=tmp_path / "none",
        policy=lambda view: Action(kind="tap", point=(20, 20), ms=40, note="换个说法"),
    )
    assert report.ok, report.summary()
    assert report.compared_actions == 1


def test_listen_policy_error_is_frame_error(tmp_path):
    image = canvas()
    sample = make_sample(tmp_path, [(image, obs(), None)])

    def boom(view):
        raise RuntimeError("策略写崩了")

    report = replay_sample(sample, vision=FakeVision(obs()), assets=tmp_path / "none", policy=boom)
    assert not report.ok and not report.diffs
    assert "策略抛错" in report.errors[0]


def test_no_policy_skips_action_and_warns(tmp_path):
    image = canvas()
    sample = make_sample(tmp_path, [(image, obs(), Action(kind="wait", ms=500))])
    report = replay_sample(sample, vision=FakeVision(obs()), assets=tmp_path / "none")
    assert report.ok
    assert report.compared_actions == 0
    assert any("动作未比对" in w for w in report.warnings)


def test_stop_on_diff_breaks_after_first(tmp_path):
    image = canvas()
    same = obs()
    sample = make_sample(tmp_path, [(image, same, None), (image, same, None), (image, same, None)])
    fake = FakeVision(obs(score=0.2))
    report = replay_sample(
        sample, vision=fake, assets=tmp_path / "none", stop_on_diff=True, progress=None
    )
    assert report.frames == 1 and len(report.diffs) == 1


def test_limit_caps_frames(tmp_path):
    image = canvas()
    same = obs()
    sample = make_sample(tmp_path, [(image, same, None) for _ in range(3)])
    report = replay_sample(sample, vision=FakeVision(same), assets=tmp_path / "none", limit=2)
    assert report.frames == 2 and report.matched == 2


def test_incomplete_sample_warns(tmp_path):
    image = canvas()
    same = obs()
    sample = make_sample(tmp_path, [(image, same, None)])
    meta = json.loads((sample / "meta.json").read_text(encoding="utf-8"))
    meta["complete"] = False
    (sample / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    report = replay_sample(sample, vision=FakeVision(same), assets=tmp_path / "none")
    assert report.ok
    assert any("不完整" in w for w in report.warnings)


def test_templates_digest_change_warns(tmp_path):
    image = canvas()
    same = obs()
    sample = make_sample(tmp_path, [(image, same, None)], meta={"templates_sha256": "deadbeef"})
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "templates.json").write_text("{}", encoding="utf-8")

    report = replay_sample(sample, vision=FakeVision(same), assets=assets)
    assert report.ok
    assert report.digest_recorded == "deadbeef" and report.digest_current
    assert any("模板表已变" in w for w in report.warnings)


def test_missing_frame_file_is_error_not_crash(tmp_path):
    image = canvas()
    same = obs()
    sample = make_sample(tmp_path, [(image, same, None), (image, same, None)])
    (sample / "frames" / "000002.png").unlink()

    report = replay_sample(sample, vision=FakeVision(same), assets=tmp_path / "none")
    assert not report.ok
    assert report.frames == 2 and report.matched == 1
    assert report.errors and "帧 2" in report.errors[0]


def test_blank_image_is_error(tmp_path):
    """全黑帧（录制时不该出现，但硬盘上什么都可能有）按帧报错，不猜坐标。"""
    image = canvas()
    same = obs()
    sample = make_sample(tmp_path, [(image, same, None)])
    black = np.zeros_like(image)
    ok, buffer = cv2.imencode(".png", black)
    (sample / "frames" / "000001.png").write_bytes(buffer.tobytes())

    report = replay_sample(sample, vision=FakeVision(same), assets=tmp_path / "none")
    assert not report.ok and report.errors
    assert "视口" in report.errors[0] or "对比度" in report.errors[0]


def test_bad_sample_dir_raises(tmp_path):
    with pytest.raises(RecordError):
        replay_sample(tmp_path / "nope", assets=tmp_path / "none")


def test_summary_mentions_counts_and_first_diff(tmp_path):
    image = canvas()
    sample = make_sample(tmp_path, [(image, obs(), None)])
    report = replay_sample(sample, vision=FakeVision(obs(score=0.1)), assets=tmp_path / "none")
    text = report.summary()
    assert "1 帧" in text and "差异 1 帧" in text
    assert "帧 1: hits.hud" in text
    assert "结论：1 处不一致" in text


def test_brief_action_shapes():
    assert brief_action(None) == "无动作"
    assert brief_action(Action(kind="tap", point=(1, 2))) == "tap (1, 2)"
    assert brief_action(Action(kind="swipe", point=(1, 2), end=(3, 4), ms=200)) == (
        "swipe (1, 2)→(3, 4) 200ms"
    )
    assert brief_action(Action(kind="wait", ms=500)) == "wait 500ms"
    assert brief_action(Action(kind="pause")) == "pause"


def test_compare_is_symmetric(tmp_path):
    a = obs()
    b = obs(score=0.3, flags={"hud": False}, unreadable=["ocr"], words=[])
    forward = compare_observations(a, b)
    backward = compare_observations(b, a)
    assert len(forward) == len(backward)
    assert {(m.kind, m.item) for m in forward} == {(m.kind, m.item) for m in backward}


# ---- 真模板端到端：同图同代码必须复现，改 ROI 必须报差异 ----


def build_assets(root: Path, search: list[int]) -> Path:
    tdir = root / "templates"
    tdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, (20, 40), dtype=np.uint8)
    patch = cv2.GaussianBlur(raw, (3, 3), 0)
    cv2.imwrite(str(tdir / "hud.png"), patch)
    (root / "templates.json").write_text(
        json.dumps({"hud": {"file": "hud.png", "search": search, "threshold": 0.7}}),
        encoding="utf-8",
    )
    return root


def test_real_vision_replay_reproduces_and_catches_roi_change(tmp_path):
    assets = build_assets(tmp_path / "assets", [0, 0, 800, 600])
    image = canvas()
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, (20, 40), dtype=np.uint8)
    image[300:320, 400:440] = cv2.cvtColor(cv2.GaussianBlur(raw, (3, 3), 0), cv2.COLOR_GRAY2BGR)

    phases = {"map": PhaseSpec(name="map", templates=("hud",), flags=(("hud", "hud"),))}
    templates = Templates(assets).load()
    vision = Vision(templates, phases=phases)
    frame = Frame.capture(image)
    recorded = vision.see(frame, phase_hint="map")
    assert recorded.hits["hud"][0].score > 0.9

    sample = make_sample(tmp_path, [(image, recorded, None)])
    report = replay_sample(sample, vision=Vision(templates, phases=phases), assets=assets)
    assert report.ok, report.summary()
    assert report.diffs == [] and report.errors == []

    # 把搜索框挪走：同一帧应当报"命中消失"
    moved = build_assets(tmp_path / "assets2", [800, 0, 1600, 600])
    report = replay_sample(
        sample, vision=Vision(Templates(moved).load(), phases=phases), assets=moved
    )
    assert not report.ok
    # flags.hud 由 hits 推出，命中没了它也会翻——两条都算对，这里只钉 hits
    m = next(x for x in report.diffs[0].mismatches if x.kind == "hits")
    assert m.item == "hud" and m.replayed is None and m.recorded is not None
