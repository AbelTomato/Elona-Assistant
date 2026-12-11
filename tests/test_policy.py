"""策略测试：六相子状态机、相转移、计数器，以及"不许猜"的硬约束。

最后两条是护栏：策略引用的模板必须出现在对应相的采样集里（否则规则永不触发），
且必须是无掩膜的（掩膜模板分数在本机实测不可信）。
"""

from __future__ import annotations

import pytest

from elona.models import Hit, Observation
from elona.policy import (
    EVIDENCE,
    HANDLERS,
    PHASE_ORDER,
    TRANSITIONS,
    PhaseCtx,
    decide,
    next_phase,
    step,
)
from elona.vision import PHASES, Templates

ASSETS = "assets"
BOX = (100, 100, 140, 140)


def hit(name: str, box: tuple[int, int, int, int] = BOX, score: float = 0.9) -> Hit:
    return Hit(name=name, score=score, box=box)


def obs(*names: str, phase: str = "map") -> Observation:
    return Observation(
        phase=phase,
        viewport=(0, 0, 1600, 900),
        hits={name: [hit(name)] for name in names},
    )


def ctx(**kw) -> PhaseCtx:
    return PhaseCtx(**kw)


# ---------- 变身与兜底 ----------


def test_every_phase_has_a_handler():
    assert set(HANDLERS) == set(PHASE_ORDER)


def test_decide_is_pure():
    frame = obs("settlement")
    before = frame.to_dict()
    first = decide(frame, ctx(phase="map"))
    second = decide(frame, ctx(phase="map"))
    assert first == second
    assert frame.to_dict() == before


def test_unknown_phase_pauses():
    action = decide(obs(), ctx(phase="nowhere"))
    assert action.kind == "pause" and "未知阶段" in action.note


def test_stall_limit_pauses():
    action = decide(obs(), ctx(phase="map", stall=12, stall_limit=12))
    assert action.kind == "pause" and "没进展" in action.note


def test_abort_when_rounds_reach_max():
    action = decide(obs("portal"), ctx(phase="map", rounds=3, max_rounds=3))
    assert action.kind == "abort" and "3 轮" in action.note


def test_empty_obs_never_taps():
    """没有任何证据时，六个相都不许点——包括 exit（校准点为空的情形）。"""
    for phase in PHASE_ORDER:
        action = decide(obs(), ctx(phase=phase))
        assert action.kind in ("wait", "pause"), (phase, action)


# ---------- 六个相 ----------


def test_map_closes_settlement_popup():
    """默认落点取本机实测的「点击继续」（设备 1285,845 → 逻辑 1117,735）。"""
    action = decide(obs("settlement"), ctx(phase="map"))
    assert action.kind == "tap" and action.point == (1117, 735)


def test_map_taps_portal_and_expects_enter():
    result = step(obs("portal"), ctx(phase="map"))
    assert result.action.kind == "tap" and result.action.point == (120, 120)
    assert result.phase == "enter"


def test_map_note_points_at_missing_template():
    action = decide(obs(), ctx(phase="map"))
    assert action.kind == "wait" and "地宫列表" in action.note


def test_enter_walks_away_from_npc():
    action = decide(obs("npc_goodbye"), ctx(phase="enter"))
    assert action.kind == "tap" and action.point == (120, 120)


def test_enter_taps_confirm_go_before_dialog():
    """确认框是模态的：与 NPC 对话同时出现时，先点「前往」。"""
    action = decide(obs("enter_confirm_go", "npc_goodbye"), ctx(phase="enter"))
    assert action.kind == "tap" and action.point == (120, 120)
    assert "前往" in action.note


def test_enter_pauses_nothing_but_waits():
    action = decide(obs(), ctx(phase="enter"))
    assert action.kind == "wait" and "寻路" in action.note


def test_enter_taps_auto_entry_when_not_started():
    """进了本、没开自动：点左侧交叉剑入口把面板叫出来。"""
    action = decide(obs("auto_entry", "hud", "dpad_up_arrow"), ctx(phase="enter"))
    assert action.kind == "tap" and action.point == (120, 120)
    assert "自动战斗" in action.note


def test_enter_never_touches_entry_after_started():
    """挂机中再点那个图标是**停止挂机**，所以置位之后一律不许碰入口。"""
    action = decide(obs("auto_entry", "hud"), ctx(phase="enter", auto_started=True))
    assert action.kind == "wait"


def test_step_sets_auto_started_only_on_confirm_tap():
    """置位只认「确认按下去」：面板开着但点的是别的东西时不置位。"""
    started = step(obs("auto_title", "auto_confirm"), ctx(phase="enter"))
    assert started.action.kind == "tap" and started.auto_started

    only_panel = step(obs("auto_title"), ctx(phase="enter"))
    assert only_panel.action.kind == "wait" and not only_panel.auto_started


def test_step_entry_tap_does_not_set_flag():
    """点了入口不等于开好了：面板没弹出来还得再点，flag 不能提前置位。"""
    result = step(obs("auto_entry", "hud"), ctx(phase="enter"))
    assert result.action.kind == "tap" and not result.auto_started


def test_step_clears_flag_back_on_map():
    """回城算一轮结束，下一轮要重新开自动。"""
    result = step(obs("world_map"), ctx(phase="exit", auto_started=True))
    assert result.phase == "map" and not result.auto_started


def test_battle_waits_while_running():
    for name in ("battle_melee", "battle_ranged"):
        action = decide(obs(name), ctx(phase="battle"))
        assert action.kind == "wait" and "战斗进行中" in action.note


def test_auto_panel_taps_confirm_to_start_idling():
    """自动战斗窗口出现就点「确认」——这是进本后真正开始挂机的动作。"""
    action = decide(obs("auto_confirm"), ctx(phase="battle"))
    assert action.kind == "tap" and action.point == (120, 120)
    assert "挂机" in action.note


def test_settle_taps_panel_and_expects_exit():
    point = (790, 700)
    result = step(obs("settlement"), ctx(phase="settle", settle_point=point))
    assert result.action.kind == "tap" and result.action.point == point
    assert result.phase == "exit"


def test_settle_waits_on_animation():
    action = decide(obs("scene_completion_star"), ctx(phase="settle"))
    assert action.kind == "wait" and "动画" in action.note


def test_exit_prefers_hit_over_calibrated_point():
    box = (1250, 840, 1310, 900)
    action = decide(obs("exit_shortcut"), ctx(phase="exit"))
    assert action.point == (120, 120)
    action = decide(
        Observation(
            phase="exit",
            viewport=(0, 0, 1600, 900),
            hits={"exit_shortcut": [hit("exit_shortcut", box)]},
        ),
        ctx(phase="exit", exit_point=(999, 999)),
    )
    assert action.point == (1280, 870)


def test_exit_falls_back_to_calibrated_point():
    action = decide(obs(), ctx(phase="exit", exit_point=(1284, 872)))
    assert action.kind == "tap" and action.point == (1284, 872)


def test_exit_uses_partial_hit_anchor_when_shortcut_missing():
    anchored = Hit(name="exit_down_partial", score=0.9, box=(600, 700, 660, 760), anchor=(35, 52))
    frame = Observation(
        phase="exit", viewport=(0, 0, 1600, 900), hits={"exit_down_partial": [anchored]}
    )
    action = decide(frame, ctx(phase="exit", exit_point=(1, 1)))
    assert action.point == (635, 752)


def test_refresh_taps_button():
    action = decide(obs("refresh_button"), ctx(phase="refresh"))
    assert action.kind == "tap" and action.point == (120, 120)


def test_refresh_warning_pauses():
    action = decide(obs("refresh_warning"), ctx(phase="refresh"))
    assert action.kind == "pause" and "确认按钮" in action.note


# ---------- 相转移与计数 ----------


@pytest.mark.parametrize(
    ("source", "evidence", "target"),
    [
        ("map", "refresh_button", "refresh"),
        ("enter", "battle_setup", "battle"),
        ("battle", "settlement", "settle"),
        ("settle", "exit_shortcut", "exit"),
        ("exit", "world_map", "map"),
        ("refresh", "world_map", "map"),
        ("enter", "world_map", "map"),
        ("battle", "world_map", "map"),
    ],
)
def test_transition_fires_on_evidence(source, evidence, target):
    assert next_phase(obs(evidence, phase=source), ctx(phase=source)) == target


def test_transition_stays_without_evidence():
    assert next_phase(obs("hud", phase="map"), ctx(phase="map")) == "map"


def test_blocking_evidence_holds_the_phase():
    """结算面板还在时不许转 exit——先关面板，再走。"""
    frame = obs("settlement", "exit_shortcut", "world_map", phase="settle")
    assert next_phase(frame, ctx(phase="settle")) == "settle"


def test_step_counts_a_round_when_leaving_dungeon():
    result = step(obs("world_map"), ctx(phase="exit", rounds=2))
    assert result.phase == "map" and result.rounds == 3


def test_step_does_not_count_rounds_on_other_transitions():
    result = step(obs("world_map"), ctx(phase="battle", rounds=2))
    assert result.phase == "map" and result.rounds == 2


def test_step_stall_grows_on_repeated_wait():
    # 用非战斗帧：战斗图标亮着是合法等待，不计 stall（见 test_step_does_not_stall…）
    base = ctx(phase="battle", stall=3)
    result = step(obs("hud"), ctx(phase="battle", stall=3))
    assert result.action.kind == "wait" and result.stall == 4
    assert base.stall == 3  # 上下文没被改


def test_step_stall_resets_on_progress():
    result = step(obs("settlement"), ctx(phase="settle", stall=5))
    assert result.action.kind == "tap" and result.stall == 0


def test_step_pause_keeps_stall_and_phase():
    result = step(obs(), ctx(phase="battle", stall=12))
    assert result.action.kind == "pause"
    assert result.phase == "battle" and result.stall == 0


# ---------- 护栏：证据必须可见、必须无掩膜 ----------


def test_transitions_are_observable():
    """转移规则引用的模板必须在该相的采样集里，否则规则永远触发不了。"""
    for rule in TRANSITIONS:
        visible = set(PHASES[rule.source].templates)
        for name in (*rule.need, *rule.block):
            assert name in visible, f"{rule.source}→{rule.target} 引用了该相看不见的 {name}"


def test_evidence_is_unmasked_and_declared_once():
    templates = Templates(ASSETS).load()
    missing = [name for name in EVIDENCE if name not in templates.specs]
    assert not missing, f"策略引用了不存在的模板：{missing}"
    masked = [name for name in EVIDENCE if templates.specs[name].mask is not None]
    assert not masked, f"掩膜模板分数不可信，不能用于决策：{masked}"
    assert len(set(EVIDENCE)) == len(EVIDENCE)


def test_step_does_not_stall_while_battle_running():
    """挂机一挂几分钟，固定在 battle 相等战果不该被判卡死。"""
    result = step(obs("battle_melee"), ctx(phase="battle", stall=11))
    assert result.action.kind == "wait" and result.stall == 0


def test_step_still_stalls_when_nothing_happening():
    """唯一豁免是战斗图标；别的相空等照样累加，卡死还得报。"""
    result = step(obs("hud"), ctx(phase="battle", stall=11))
    assert result.stall == 12


def test_enter_goes_straight_to_settle_when_idling():
    """本机战斗图标还没校，挂机得能从 enter 相直接接上结算（点掉后进 exit）。"""
    result = step(obs("settlement", "auto_entry"), ctx(phase="enter", auto_started=True))
    assert result.action.kind == "tap" and result.phase == "exit"


def test_idling_does_not_stall_while_waiting_for_settle():
    """开好自动、人在地牢、等结算：几十分钟不动都是正常，不能报卡死。"""
    result = step(obs("auto_entry", "hud"), ctx(phase="enter", auto_started=True, stall=40))
    assert result.action.kind == "wait" and result.stall == 0


def test_not_idling_still_stalls_in_dungeon():
    """豁免只认「已开自动 + 入口还在屏上」；没这两条，地牢里干等一样要卡死。"""
    result = step(obs("hud"), ctx(phase="enter", stall=11))
    assert result.action.kind == "wait" and result.stall == 12
