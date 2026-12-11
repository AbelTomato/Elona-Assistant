"""录制测试：目录结构、逐帧写盘、JSON 往返、半截样本与拒绝覆盖。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from elona.models import Action, Hit, Observation, Word
from elona.record import (
    Recorder,
    RecordError,
    iter_frames,
    load_sample,
    templates_digest,
)


def image(value: int = 40, w: int = 64, h: int = 32) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def obs(ts: float = 1.0, phase: str = "map") -> Observation:
    return Observation(
        phase=phase,
        viewport=(0, 0, 1600, 900),
        hits={"hud": [Hit(name="hud", score=0.95, box=(0, 0, 40, 20))]},
        words=[Word(text="HP", box=(10, 10, 60, 40), score=0.9)],
        flags={"hud": True},
        unreadable=["template:x"],
        ts=ts,
    )


def test_open_add_close_writes_structure(tmp_path):
    rec = Recorder(tmp_path, "sample")
    rec.open({"serial": "emulator-5554"})
    assert rec.add(image(), obs()) == 1
    assert rec.add(image(80), obs(2.0)) == 2
    sample = rec.close()

    assert sample == tmp_path / "sample"
    assert (sample / "frames" / "000001.png").is_file()
    assert (sample / "frames" / "000002.png").is_file()
    meta = json.loads((sample / "meta.json").read_text(encoding="utf-8"))
    assert meta["frames"] == 2
    assert meta["complete"] is True
    assert meta["serial"] == "emulator-5554"
    assert meta["created"] and meta["ended"]
    lines = (sample / "frames.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_record_fields_and_roundtrip(tmp_path):
    rec = Recorder(tmp_path, "sample")
    rec.open({})
    rec.add(image(), obs(), Action(kind="tap", point=(10, 20), note="进图"), note="第一帧")
    rec.add(image(80), obs(2.0))
    rec.close()

    meta, records = load_sample(tmp_path / "sample")
    assert meta["frames"] == 2
    first, second = records
    assert first["index"] == 1 and first["frame"] == "frames/000001.png"
    assert first["note"] == "第一帧"
    assert isinstance(first["obs"], Observation)
    assert first["obs"].hits["hud"][0].score == pytest.approx(0.95)
    assert first["obs"].words[0].text == "HP"
    assert first["obs"].unreadable == ["template:x"]
    assert isinstance(first["action"], Action)
    assert first["action"].kind == "tap" and first["action"].point == (10, 20)
    assert second["action"] is None


def test_iter_frames_streams_images(tmp_path):
    rec = Recorder(tmp_path, "sample")
    rec.open({})
    rec.add(image(10), obs())
    rec.add(image(200), obs(2.0))
    rec.close()

    seen = [
        (record["index"], int(img[0, 0, 0])) for record, img in iter_frames(tmp_path / "sample")
    ]
    assert seen == [(1, 10), (2, 200)]


def test_meta_incomplete_until_close(tmp_path):
    rec = Recorder(tmp_path, "sample")
    rec.open({})
    rec.add(image(), obs())
    meta = json.loads((tmp_path / "sample" / "meta.json").read_text(encoding="utf-8"))
    assert meta["complete"] is False  # 半截样本：崩溃后能看出来
    assert meta["frames"] == 0  # 还没收尾，计数只在 close 时落定


def test_update_meta_persists(tmp_path):
    rec = Recorder(tmp_path, "sample")
    rec.open({"serial": "x"})
    rec.update_meta(viewport={"x": 0, "y": 0, "w": 2559, "h": 1035})
    rec.close()
    meta = json.loads((tmp_path / "sample" / "meta.json").read_text(encoding="utf-8"))
    assert meta["viewport"]["w"] == 2559
    assert meta["serial"] == "x"


def test_refuses_non_empty_dir(tmp_path):
    target = tmp_path / "taken"
    target.mkdir()
    (target / "old.txt").write_text("x", encoding="utf-8")
    rec = Recorder(tmp_path, "taken")
    with pytest.raises(RecordError, match="已有内容"):
        rec.open({})


def test_overwrite_allows_reuse(tmp_path):
    target = tmp_path / "taken"
    target.mkdir()
    (target / "old.txt").write_text("x", encoding="utf-8")
    rec = Recorder(tmp_path, "taken", overwrite=True)
    rec.open({})
    rec.add(image(), obs())
    rec.close()
    assert (target / "frames" / "000001.png").is_file()


def test_add_before_open_raises(tmp_path):
    with pytest.raises(RecordError, match="先 open"):
        Recorder(tmp_path, "x").add(image(), obs())


def test_close_is_idempotent(tmp_path):
    rec = Recorder(tmp_path, "sample")
    rec.open({})
    rec.add(image(), obs())
    first = rec.close()
    assert rec.close() == first
    meta = json.loads((first / "meta.json").read_text(encoding="utf-8"))
    assert meta["frames"] == 1


def test_load_sample_rejects_broken_dir(tmp_path):
    with pytest.raises(RecordError, match="不是完整样本"):
        load_sample(tmp_path / "nope")


def test_templates_digest_tracks_content(tmp_path):
    blank = tmp_path
    assert templates_digest(blank) == ""
    index = blank / "templates.json"
    index.write_text("{}", encoding="utf-8")
    first = templates_digest(blank)
    assert len(first) == 16
    index.write_text('{"a": 1}', encoding="utf-8")
    assert templates_digest(blank) != first


def test_context_manager_closes(tmp_path):
    with Recorder(tmp_path, "sample") as rec:
        rec.open({})
        rec.add(image(), obs())
    meta = json.loads((tmp_path / "sample" / "meta.json").read_text(encoding="utf-8"))
    assert meta["complete"] is True


def test_non_ascii_sample_name(tmp_path):
    """Windows 上 imwrite 遇中文路径会失败，写盘走的是 encode + write_bytes。"""
    rec = Recorder(tmp_path, "样本一", overwrite=True)
    rec.open({})
    rec.add(image(66), obs())
    rec.close()
    records = list(iter_frames(tmp_path / "样本一"))
    assert len(records) == 1


# ---------- CLI：视口取值顺序 ----------


def _parser():
    import argparse

    return argparse.ArgumentParser(prog="record")


def _viewport(x: int, y: int, w: int, h: int):
    from elona.geometry import Viewport

    return Viewport(x, y, w, h)


def test_resolve_viewport_prefers_cli():
    """命令行优先于存档，存档优先于逐帧检测。逐帧检测靠亮度猜黑边，暗场景会判小。"""
    from tools.record import _resolve_viewport

    class Profile:
        viewport = _viewport(0, 0, 2559, 1035)

    class Config:
        profiles = {"emulator-5554": Profile()}

    got = _resolve_viewport("0,0,2560,1034", Config(), "emulator-5554", _parser())
    assert (got.x, got.y, got.w, got.h) == (0, 0, 2560, 1034)


def test_resolve_viewport_falls_back_to_profile():
    from tools.record import _resolve_viewport

    class Profile:
        viewport = _viewport(0, 0, 2559, 1035)

    class Config:
        profiles = {"emulator-5554": Profile()}

    got = _resolve_viewport("", Config(), "emulator-5554", _parser())
    assert (got.x, got.y, got.w, got.h) == (0, 0, 2559, 1035)


def test_resolve_viewport_none_without_any_record():
    from tools.record import _resolve_viewport

    class Config:
        profiles = {}

    assert _resolve_viewport("", Config(), "emulator-5554", _parser()) is None


def test_resolve_viewport_rejects_bad_shape():
    from tools.record import _resolve_viewport

    class Config:
        profiles = {}

    with pytest.raises(SystemExit):
        _resolve_viewport("0,0,2560", Config(), "emulator-5554", _parser())
