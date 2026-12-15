"""主循环测试：节流、闸门、留证、dry-run，以及三条"绝不猜"的硬规则。

全部用假 Adb 与假 Vision，不碰真机也不截图——跑一次测试几十秒内结束。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from elona.geometry import Frame, GeometryError, Viewport
from elona.models import Dungeon, Hit, Observation
from elona.policy import PhaseCtx
from elona.runner import STOP_ERROR, STOP_LIMIT, STOP_PAUSE, Limits, Runner, RunReport
from elona.transport import AdbError

VIEWPORT = Viewport(0, 0, 1600, 900)


class FakeClock:
    """可推进的假时钟：每调用一次推进 `step` 秒，让节流与超时都能算。"""

    def __init__(self, step: float = 0.1) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class FakeAdb:
    def __init__(self, image: np.ndarray | None = None) -> None:
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[tuple[int, int], tuple[int, int], int]] = []
        self.shots = 0
        self._image = image if image is not None else screen()

    def screenshot(self) -> np.ndarray:
        self.shots += 1
        return self._image.copy()

    def tap(self, x: int, y: int) -> None:
        self.taps.append((int(x), int(y)))

    def swipe(self, start, end, ms: int = 200) -> None:
        self.swipes.append((start, end, ms))


class FakeVision:
    """按顺序吐出预设的 Observation；用完后一直重复最后一个。"""

    def __init__(self, *observations: Observation) -> None:
        self._list = list(observations) or [Observation(phase="map", viewport=(0, 0, 1600, 900))]
        self.calls: list[str] = []
        self.kwargs: list[dict] = []

    def see(self, frame, *, phase_hint: str = "unknown", **kw) -> Observation:
        index = min(len(self.calls), len(self._list) - 1)
        self.calls.append(phase_hint)
        self.kwargs.append(kw)
        return self._list[index]


def screen(width: int = 1600, height: int = 900) -> np.ndarray:
    """带纹理的合成图：纯色会被 `detect_viewport` 当成加载中（std < 15）。"""
    rng = np.random.default_rng(7)
    return rng.integers(40, 210, (height, width, 3), dtype=np.uint8)


def obs(*names: str, phase: str = "map") -> Observation:
    return Observation(
        phase=phase,
        viewport=(0, 0, 1600, 900),
        hits={name: [Hit(name=name, score=0.95, box=(100, 100, 140, 140))] for name in names},
    )


def runner(adb, vision, clock=None, **kw) -> Runner:
    kw.setdefault("viewport", VIEWPORT)
    kw.setdefault("evidence_dir", None)
    kw.setdefault("sleep", lambda _s: None)
    return Runner(adb, vision, clock=clock or FakeClock(), **kw)


# ---------- 节流与闸门 ----------


def test_stops_at_max_steps_and_does_not_hit_extra():
    adb = FakeAdb()
    report = runner(adb, FakeVision(obs("hud")), limits=Limits(max_steps=3)).run()
    assert report.stopped == STOP_LIMIT
    assert report.ok
    assert len(report.turns) == 3
    assert adb.shots == 3  # 到闸门就不再截图


def test_stops_at_deadline():
    clock = FakeClock(step=1.0)
    report = runner(
        FakeAdb(), FakeVision(obs("hud")), clock=clock, limits=Limits(max_seconds=3)
    ).run()
    assert report.stopped == STOP_LIMIT and report.ok
    assert len(report.turns) <= 3


def test_interval_is_a_floor_not_extra_sleep():
    """间隔是下限：步内已经花了 0.4s，就只补 0.4s，不是再睡满 0.8s。"""
    slept: list[float] = []
    clock = FakeClock(step=0.2)
    runner(
        FakeAdb(),
        FakeVision(obs("hud")),
        clock=clock,
        sleep=slept.append,
        limits=Limits(max_steps=2, interval_ms=800),
    ).run()
    # 每步 clock 被调用两次（t0 与 throttle）= 0.4s，所以每步补 0.4s
    assert slept and all(abs(s - 0.4) < 1e-6 for s in slept), slept


def test_wait_action_uses_its_own_ms_when_longer():
    """wait 的 ms 盖过默认间隔：`_enter` 挂机时给 2000ms，就别只睡 800ms。"""
    slept: list[float] = []
    ctx = PhaseCtx(phase="enter", auto_started=True)
    runner(
        FakeAdb(),
        FakeVision(obs("auto_entry", phase="enter")),
        ctx=ctx,
        sleep=slept.append,
        limits=Limits(max_steps=1, interval_ms=800),
    ).run()
    # FakeClock 每读一次推进 0.1s，步内读了两次 → 已消耗 0.2s，补 1.8s
    assert slept and abs(slept[0] - 1.8) < 1e-6, slept


# ---------- 动作执行 ----------


def test_tap_converts_logical_to_device():
    adb = FakeAdb()
    rv = FakeVision(obs("enter_confirm_go", phase="enter"))
    runner(adb, rv, ctx=PhaseCtx(phase="enter"), limits=Limits(max_steps=1)).run()
    # 视口 1600×900、逻辑画布也是 1600×900 → 1:1，命中框中心 (120,120)
    assert adb.taps == [(120, 120)]


def test_dry_run_decides_but_never_taps():
    adb = FakeAdb()
    rv = FakeVision(obs("enter_confirm_go", phase="enter"))
    report = runner(
        adb, rv, ctx=PhaseCtx(phase="enter"), limits=Limits(max_steps=2), dry_run=True
    ).run()
    assert adb.taps == []
    assert [t.action.kind for t in report.turns] == ["tap", "tap"]


# ---------- 叫停与留证 ----------


def test_pause_stops_and_keeps_evidence(tmp_path: Path):
    rv = FakeVision(Observation(phase="map", viewport=(0, 0, 1600, 900), hits={}))
    ctx = PhaseCtx(phase="refresh")  # 没有刷新按钮/警告 → 只 wait，靠 stall 也拦不住
    # 用未知相触发 pause：最直接的"策略叫停"
    ctx = PhaseCtx(phase="nope")
    report = runner(FakeAdb(), rv, ctx=ctx, limits=Limits(max_steps=5), evidence_dir=tmp_path).run()
    assert report.stopped == STOP_PAUSE
    assert report.evidence is not None and report.evidence.is_dir()
    assert (report.evidence / "screen.png").is_file()
    payload = json.loads((report.evidence / "state.json").read_text(encoding="utf-8"))
    assert payload["reason"] == STOP_PAUSE and payload["action"]["kind"] == "pause"
    assert payload["phase"] == "nope"


def test_abort_stops_when_rounds_exhausted(tmp_path: Path):
    rv = FakeVision(obs("world_map"))
    report = runner(
        FakeAdb(),
        rv,
        ctx=PhaseCtx(phase="exit", rounds=3, max_rounds=3),
        limits=Limits(max_steps=5),
        evidence_dir=tmp_path,
    ).run()
    assert report.stopped == "abort"
    assert report.evidence is not None


def test_evidence_failure_does_not_mask_stop_reason(tmp_path: Path):
    """留证目录不可写时，报出来的还得是策略停因，不能变成 OSError。"""
    blocker = tmp_path / "occupied"
    blocker.write_text("not a dir", encoding="utf-8")
    rv = FakeVision(Observation(phase="map", viewport=(0, 0, 1600, 900), hits={}))
    report = runner(
        FakeAdb(),
        rv,
        ctx=PhaseCtx(phase="nope"),
        limits=Limits(max_steps=2),
        evidence_dir=blocker / "sub",
    ).run()
    assert report.stopped == STOP_PAUSE and "nope" in report.note


def test_refresh_chain_stops_at_the_warning_and_keeps_evidence(tmp_path: Path):
    """列表没活口 → 点刷新入口 → 确认框出现就停。链路终点是"框弹出来"，不是刷新完成。"""
    rows = (Dungeon(label="塔2399", level=2399, box=(1630, 200, 1810, 230), cleared=True),)
    button = Hit(name="refresh_button", score=0.95, box=(1450, 780, 1530, 862))
    ready = Observation(
        phase="map",
        viewport=(0, 0, 1600, 900),
        hits={
            "world_map": [Hit("world_map", 0.97, (344, 42, 501, 84))],
            "refresh_button": [button],
        },
        dungeons=rows,
    )
    warning = Observation(
        phase="refresh",
        viewport=(0, 0, 1600, 900),
        hits={
            "world_map": [Hit("world_map", 0.97, (344, 42, 501, 84))],
            "refresh_warning": [Hit("refresh_warning", 0.94, (520, 470, 1112, 501))],
        },
        dungeons=rows,
    )
    adb = FakeAdb()
    report = runner(
        adb,
        FakeVision(ready, warning),
        ctx=PhaseCtx(phase="map"),
        limits=Limits(max_steps=5),
        evidence_dir=tmp_path,
    ).run()

    assert report.stopped == STOP_PAUSE
    assert report.turns[0].action.kind == "tap" and "打开刷新确认框" in report.turns[0].action.note
    # 只点了刷新入口这一下，确认键没碰（`to_device` 会带半像素舍入，比较用近似）
    assert len(adb.taps) == 1
    assert abs(adb.taps[0][0] - button.center[0]) <= 1
    assert abs(adb.taps[0][1] - button.center[1]) <= 1
    assert report.evidence is not None
    payload = json.loads((report.evidence / "state.json").read_text(encoding="utf-8"))
    assert payload["action"]["kind"] == "pause"
    assert payload["refresh_taps"] == 1


def test_adb_error_becomes_error_stop(tmp_path: Path):
    class DeadAdb(FakeAdb):
        def screenshot(self):
            raise AdbError("设备断开")

    report = runner(
        DeadAdb(), FakeVision(obs("hud")), limits=Limits(max_steps=5), evidence_dir=tmp_path
    ).run()
    assert report.stopped == STOP_ERROR
    assert "设备断开" in report.note


# ---------- 视口 ----------


def test_viewport_detected_once_then_pinned():
    """视口只在首帧定一次：中途重检测会让坐标整帧漂。"""
    adb = FakeAdb(screen(2560, 1080))
    seen: list[tuple[int, int, int, int]] = []

    class SpyVision(FakeVision):
        def see(self, frame, **_kw):
            vp = frame.viewport
            seen.append((vp.x, vp.y, vp.w, vp.h))
            return super().see(frame)

    runner(adb, SpyVision(obs("hud")), viewport=None, limits=Limits(max_steps=3)).run()
    assert len(set(seen)) == 1, seen


# ---------- OCR 开关：只按需要用 ----------


def test_runner_reads_the_list_only_while_the_world_map_is_open():
    """列表只在世界地图开着时存在；一次 12–19s，不能每帧照跑。"""
    world_map = Observation(
        phase="map",
        viewport=(0, 0, 1600, 900),
        hits={
            "world_map": [Hit(name="world_map", score=0.95, box=(65, 28, 260, 107))],
            "refresh_button": [Hit(name="refresh_button", score=0.95, box=(1400, 700, 1500, 800))],
        },
        flags={"world_map_open": True},
        dungeons=(Dungeon(label="洞窟", level=2398, box=(800, 300, 1100, 340)),),
    )
    field = Observation(phase="map", viewport=(0, 0, 1600, 900), hits={"hud": []})
    vision = FakeVision(world_map, field, field)
    runner(FakeAdb(), vision, limits=Limits(max_steps=3)).run()
    # 首帧还没有上一帧证据：先不读列表（下一步会读到），也不白扫入口
    assert vision.kwargs[0]["read_list"] is False
    # 第二帧看到地图开着：读列表、不读入口
    assert vision.kwargs[1]["read_list"] is True
    assert vision.kwargs[1]["read_entrance"] is False
    # 第三帧地图已关、人在地里：反过来
    assert vision.kwargs[2]["read_list"] is False


def test_runner_stops_reading_the_list_once_the_confirm_dialog_is_up():
    """确认框一弹出来，列表就不参与决策了，那几帧别继续烧 12–19s。"""
    dialog = Observation(
        phase="map",
        viewport=(0, 0, 1600, 900),
        hits={
            "refresh_button": [Hit(name="refresh_button", score=0.95, box=(1400, 700, 1500, 800))],
            "worldmap_confirm": [
                Hit(name="worldmap_confirm", score=0.9, box=(1177, 608, 1311, 662))
            ],
        },
        dungeons=(Dungeon(label="洞窟", level=2398, box=(800, 300, 1100, 340)),),
    )
    vision = FakeVision(dialog, dialog)
    runner(
        FakeAdb(),
        vision,
        ctx=PhaseCtx(phase="map", dungeon_picked=True, picked_level=2398),
        limits=Limits(max_steps=2),
    ).run()
    assert vision.kwargs[0]["read_list"] is False


def test_runner_skips_entrance_ocr_while_entering():
    """「前往」按下去之后有几帧加载/黑屏，这时候读入口是白花 19s。"""
    field = Observation(phase="map", viewport=(0, 0, 1600, 900), hits={"hud": []})
    vision = FakeVision(field, field)
    runner(
        FakeAdb(),
        vision,
        ctx=PhaseCtx(phase="map", dungeon_picked=True, picked_level=2398, entering=2),
        limits=Limits(max_steps=2),
    ).run()
    assert vision.kwargs[0]["read_entrance"] is False


def test_observation_and_report_summary_readable():
    report = runner(FakeAdb(), FakeVision(obs("hud")), limits=Limits(max_steps=2)).run()
    assert isinstance(report, RunReport)
    text = report.summary()
    assert "2 步" in text and "停因 limit" in text


@pytest.mark.parametrize("bad", [(0, 0, 0, 900), (0, 0, 1600, 0)])
def test_viewport_rejects_zero_size(bad):
    vp = Viewport(*bad)
    with pytest.raises(GeometryError):
        Frame.capture(screen(), vp)


def test_summary_says_fake_when_dry_run():
    """没真点就别写"点击"：summary 要能一眼看出是 dry-run。"""
    report = runner(
        FakeAdb(),
        FakeVision(obs("enter_confirm_go", phase="enter")),
        ctx=PhaseCtx(phase="enter"),
        limits=Limits(max_steps=1),
        dry_run=True,
    ).run()
    assert "假想点击 1 次" in report.summary()
