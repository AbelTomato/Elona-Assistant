"""配置读写测试：按 serial 分存、校验失败语义、坏文件不静默重置。"""

from __future__ import annotations

import json

import pytest

from elona.config import Config, ConfigError, DeviceProfile, load, save
from elona.geometry import Viewport


def profile(
    up: tuple[int, int] = (2100, 800),
    exit_point: tuple[int, int] | None = (1080, 830),
    view: Viewport | None = None,
) -> DeviceProfile:
    return DeviceProfile(viewport=view or Viewport(0, 0, 2559, 1035), up=up, exit_point=exit_point)


def test_load_missing_returns_default(tmp_path):
    config = load(tmp_path / "config.json")
    assert config.profiles == {}
    assert config.profile is None
    assert config.serial


def test_save_load_roundtrip_per_serial(tmp_path):
    path = tmp_path / "config.json"
    config = Config()
    config.put_profile("emulator-5554", profile())
    config.put_profile("127.0.0.1:16416", profile(up=(1500, 800)))
    config.options["difficulty"] = "nightmare"
    save(config, path)

    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1

    loaded = load(path)
    assert set(loaded.profiles) == {"emulator-5554", "127.0.0.1:16416"}
    assert loaded.profile_for("emulator-5554").up == (2100, 800)
    assert loaded.options["difficulty"] == "nightmare"
    # put_profile 会把 serial 切到最后校准的那台
    assert loaded.serial == "127.0.0.1:16416"


def test_validate_rejects_point_outside_canvas():
    # 2559×1035 → 画布宽 2225，x=2300 越界
    with pytest.raises(ConfigError, match="越出画布"):
        profile(up=(2300, 800)).validate()


def test_validate_rejects_narrow_viewport():
    with pytest.raises(ConfigError, match="视口"):
        profile(view=Viewport(0, 0, 1600, 1000)).validate()


def test_validate_rejects_negative_anchor():
    broken = profile()
    broken.exit_anchor = (-1, 28)
    with pytest.raises(ConfigError, match="不能为负"):
        broken.validate()


def test_save_rejects_broken_profile_and_writes_nothing(tmp_path):
    path = tmp_path / "config.json"
    config = Config()
    config.profiles["x"] = DeviceProfile(viewport=Viewport(0, 0, 1600, 900), up=(9999, 9999))
    with pytest.raises(ConfigError):
        save(config, path)
    assert not path.exists()


def test_load_bad_json_raises(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="不是合法 JSON"):
        load(path)


def test_load_legacy_single_profile(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"serial": "emulator-5554", "profile": profile().to_dict()}),
        encoding="utf-8",
    )
    loaded = load(path)
    assert loaded.profile is not None
    assert loaded.profile.up == (2100, 800)


def test_exit_point_optional(tmp_path):
    path = tmp_path / "config.json"
    config = Config()
    config.put_profile("emulator-5554", profile(exit_point=None))
    save(config, path)
    loaded = load(path)
    assert loaded.profile.exit_point is None
    assert not loaded.profile.ready  # 半成品：能存但不能直接开跑


def test_ready_requires_all_points():
    assert profile().ready
    assert not profile(exit_point=None).ready


def test_options_must_be_object(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"options": [1, 2]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="options"):
        load(path)
