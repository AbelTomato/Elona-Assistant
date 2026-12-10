"""ADB 通道测试：不连设备，只验证参数拼装与失败语义。"""

from __future__ import annotations

import itertools
import sys

import cv2
import numpy as np
import pytest

from elona.transport import Adb, AdbError, find_adb, frame_delta


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("ELONA_ADB", raising=False)
    monkeypatch.delenv("ANDROID_HOME", raising=False)
    monkeypatch.delenv("ANDROID_SDK_ROOT", raising=False)


def test_find_adb_explicit(tmp_path):
    fake = tmp_path / "adb.exe"
    fake.write_text("", encoding="utf-8")
    assert find_adb(fake) == fake


def test_find_adb_explicit_missing_raises(tmp_path):
    with pytest.raises(AdbError, match="不存在"):
        find_adb(tmp_path / "nope.exe")


def test_find_adb_env(monkeypatch, tmp_path):
    fake = tmp_path / "adb.exe"
    fake.write_text("", encoding="utf-8")
    monkeypatch.setenv("ELONA_ADB", str(fake))
    assert find_adb() == fake


def test_find_adb_prefers_path(monkeypatch, tmp_path):
    fake = tmp_path / "adb"
    fake.write_text("", encoding="utf-8")
    monkeypatch.setattr("elona.transport.shutil.which", lambda name: str(fake))
    assert find_adb() == fake


def test_find_adb_nothing_raises(monkeypatch):
    monkeypatch.setattr("elona.transport.shutil.which", lambda name: None)
    with pytest.raises(AdbError, match="找不到 adb"):
        find_adb()


def test_run_returns_stdout():
    adb = Adb(sys.executable)
    assert adb.run("-c", "print('ok')").strip() == "ok"


def test_run_raises_on_nonzero():
    adb = Adb(sys.executable)
    with pytest.raises(AdbError, match="失败"):
        adb.run("-c", "import sys; sys.exit(3)")


def test_run_raises_on_timeout():
    adb = Adb(sys.executable)
    with pytest.raises(AdbError, match="超时"):
        adb.run("-c", "import time; time.sleep(5)", timeout=0.3)


def test_screenshot_decodes_png(monkeypatch):
    img = np.full((90, 160, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    adb = Adb("adb", serial="emulator-5554")
    monkeypatch.setattr(adb, "_exec", lambda args, **kw: buf.tobytes())
    shot = adb.screenshot()
    assert shot.shape == (90, 160, 3)


def test_screenshot_rejects_garbage(monkeypatch):
    adb = Adb("adb")
    monkeypatch.setattr(adb, "_exec", lambda args, **kw: b"not a png")
    with pytest.raises(AdbError, match="解码失败"):
        adb.screenshot()


def test_tap_and_swipe_build_device_args(monkeypatch):
    adb = Adb("adb", serial="emulator-5554")
    calls: list[str] = []
    monkeypatch.setattr(adb, "_shell", lambda *a, **kw: calls.append(" ".join(a)) or "")
    adb.tap(100, 200)
    adb.swipe((10, 20), (30, 40), 500)
    assert calls == ["input tap 100 200", "input swipe 10 20 30 40 500"]


def test_verify_game_rejects_other_app(monkeypatch):
    adb = Adb("adb")
    monkeypatch.setattr(adb, "foreground", lambda: "com.tencent.mm")
    with pytest.raises(AdbError, match="不是游戏"):
        adb.verify_game()


def test_verify_game_accepts_game(monkeypatch):
    adb = Adb("adb")
    monkeypatch.setattr(adb, "foreground", lambda: "com.leiting.elona2.bilibili")
    adb.verify_game()


def test_verify_game_rejects_unknown_foreground(monkeypatch):
    adb = Adb("adb")
    monkeypatch.setattr(adb, "foreground", lambda: None)
    with pytest.raises(AdbError, match="读不到前台"):
        adb.verify_game()


def test_wait_stable_returns_when_unchanged(monkeypatch):
    adb = Adb("adb")
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    monkeypatch.setattr(adb, "screenshot", lambda: frame)
    out = adb.wait_stable(frame, timeout=1.0, interval=0.0)
    assert out is frame


def test_wait_stable_times_out(monkeypatch):
    adb = Adb("adb")
    tick = itertools.count()

    def changing() -> np.ndarray:
        return np.full((10, 10, 3), next(tick) % 200, dtype=np.uint8)

    monkeypatch.setattr(adb, "screenshot", changing)
    with pytest.raises(AdbError, match="未稳定"):
        adb.wait_stable(timeout=0.2, interval=0.0, threshold=0.1)


def test_frame_delta_shape_mismatch():
    a = np.zeros((10, 10, 3), dtype=np.uint8)
    b = np.zeros((10, 20, 3), dtype=np.uint8)
    assert frame_delta(a, b) == float("inf")
    assert frame_delta(a, a.copy()) == 0.0
