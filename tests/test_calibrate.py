"""校准测试：自动填点、点位换算、拖框改视口、落盘。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from elona.config import load
from elona.geometry import Frame, Viewport
from elona.vision import Templates
from tools import calibrate

UP_IMAGE = (47, 55)
EXIT_IMAGE = (56, 55)
UP_AT = (1400, 700)  # 设备像素左上角
EXIT_AT = (1050, 780)


def patch(shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, shape, dtype=np.uint8)
    return cv2.GaussianBlur(raw, (3, 3), 0)


def canvas(width: int = 1600, height: int = 900, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gray = rng.integers(30, 90, (height, width), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def paste(img: np.ndarray, block: np.ndarray, x: int, y: int) -> None:
    h, w = block.shape[:2]
    img[y : y + h, x : x + w] = cv2.cvtColor(block, cv2.COLOR_GRAY2BGR)


def build_assets(tmp_path: Path) -> Path:
    """最小资产：只要校准用到的两条模板。"""
    tdir = tmp_path / "templates"
    tdir.mkdir(parents=True)
    cv2.imwrite(str(tdir / "dpad_up_arrow.png"), patch(UP_IMAGE, 1))
    cv2.imwrite(str(tdir / "exit_shortcut.png"), patch(EXIT_IMAGE, 2))
    entries = {
        "dpad_up_arrow": {"file": "dpad_up_arrow.png", "search": [0, 0, 1600, 900]},
        "exit_shortcut": {"file": "exit_shortcut.png", "search": [1000, 700, 1200, 900]},
    }
    (tmp_path / "templates.json").write_text(json.dumps(entries), encoding="utf-8")
    return tmp_path


@pytest.fixture
def scene(tmp_path):
    assets = build_assets(tmp_path / "assets")
    img = canvas()
    paste(img, patch(UP_IMAGE, 1), *UP_AT)
    paste(img, patch(EXIT_IMAGE, 2), *EXIT_AT)
    frame = Frame(img, Viewport(0, 0, 1600, 900))
    return assets, img, frame


def center_of(origin: tuple[int, int], shape: tuple[int, int]) -> tuple[int, int]:
    h, w = shape
    return origin[0] + w // 2, origin[1] + h // 2


def test_auto_points_finds_both(scene):
    assets, _, frame = scene
    points = calibrate.auto_points(Templates(assets).load(), frame)
    assert points.complete
    assert points.scores["dpad_up_arrow"] > 0.99
    assert points.scores["exit_shortcut"] > 0.99
    for key, origin, shape in (("up", UP_AT, UP_IMAGE), ("exit", EXIT_AT, EXIT_IMAGE)):
        want = center_of(origin, shape)
        got = getattr(points, key)
        assert abs(got[0] - want[0]) <= 2 and abs(got[1] - want[1]) <= 2


def test_auto_points_keeps_low_score_out(scene, tmp_path):
    """分数不上阈值就不采用点位，但分数留着给人看。"""
    _, _, frame = scene
    assets2 = build_assets(tmp_path / "strict")
    index = json.loads((assets2 / "templates.json").read_text(encoding="utf-8"))
    index["exit_shortcut"]["threshold"] = 1.0
    index["exit_shortcut"]["search"] = [0, 0, 200, 200]  # 该区域没有模板
    (assets2 / "templates.json").write_text(json.dumps(index), encoding="utf-8")
    points = calibrate.auto_points(Templates(assets2).load(), frame)
    assert points.up is not None
    assert points.exit is None


def test_logical_point_uses_canvas_scale():
    """21:9：设备点 → 画布逻辑点按高度 900 等比换算。"""
    frame = Frame(canvas(2559, 1035), Viewport(0, 0, 2559, 1035))
    assert frame.logical_w == 2225
    x, y = calibrate.logical_point(frame, (1200, 600))
    assert (x, y) == (round(1200 * 900 / 1035), round(600 * 900 / 1035))


def test_build_profile_requires_up(scene):
    _, _, frame = scene
    with pytest.raises(calibrate.CalibrationError):
        calibrate.build_profile(frame, calibrate.Points())


def test_on_click_records_in_order(scene, tmp_path):
    assets, img, frame = scene
    app = calibrate.CalibrationApp("", "emulator-5554", assets=assets)
    app.image = img
    app.frame = frame
    app.on_click((1400, 700))
    assert app.points.up == (1400, 700)
    assert app.step == 2
    app.on_click((1080, 830))
    assert app.points.exit == (1080, 830)
    assert app.points.complete


def test_on_click_without_viewport_is_ignored(scene):
    assets, img, _ = scene
    app = calibrate.CalibrationApp("", "emulator-5554", assets=assets)
    app.image = img
    app.on_click((1400, 700))
    assert app.points.up is None
    assert "圈视口" in app.note


def test_auto_viewport_applies_and_resets_points(scene):
    assets, img, frame = scene
    app = calibrate.CalibrationApp("", "emulator-5554", assets=assets)
    app.image = img
    app.frame = frame
    app.points.up = (10, 10)
    app.auto_viewport((0, 0, 1600, 900))
    assert app.frame.viewport == Viewport(0, 0, 1600, 900)
    assert app.points.up is None
    assert app.step == 1


def test_auto_viewport_rejects_narrow_box(scene):
    assets, img, frame = scene
    app = calibrate.CalibrationApp("", "emulator-5554", assets=assets)
    app.image = img
    app.frame = frame
    app.auto_viewport((0, 0, 800, 900))  # 比 16:9 窄
    assert app.frame.viewport == Viewport(0, 0, 1600, 900)
    assert "不可用" in app.note


def test_auto_viewport_ignores_tiny_box(scene):
    assets, img, frame = scene
    app = calibrate.CalibrationApp("", "emulator-5554", assets=assets)
    app.image = img
    app.frame = frame
    app.auto_viewport((10, 10, 20, 20))
    assert app.frame.viewport == Viewport(0, 0, 1600, 900)
    assert "太小" in app.note


def test_save_writes_profile_for_serial(scene, tmp_path):
    assets, img, frame = scene
    path = tmp_path / "config.json"
    app = calibrate.CalibrationApp("", "emulator-5554", config_path=path, assets=assets)
    app.image = img
    app.frame = frame
    app.points = calibrate.auto_points(Templates(assets).load(), frame)
    written = app.save()
    assert written == path
    loaded = load(path)
    assert loaded.serial == "emulator-5554"
    assert loaded.profile.up == app.points.up


def test_save_keeps_other_serials(scene, tmp_path):
    assets, img, frame = scene
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "serial": "other",
                "profiles": {
                    "other": {
                        "viewport": {"x": 0, "y": 0, "w": 1600, "h": 900},
                        "up": [1500, 800],
                        "exit_point": None,
                        "exit_anchor": [28, 28],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    app = calibrate.CalibrationApp("", "emulator-5554", config_path=path, assets=assets)
    app.image = img
    app.frame = frame
    app.points = calibrate.auto_points(Templates(assets).load(), frame)
    app.save()
    loaded = load(path)
    assert set(loaded.profiles) == {"other", "emulator-5554"}
    assert loaded.profile_for("other").up == (1500, 800)
