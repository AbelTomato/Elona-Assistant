"""策略测试：六相子状态机、相转移、计数器，以及"不许猜"的硬约束。

最后两条是护栏：策略引用的模板必须出现在对应相的采样集里（否则规则永不触发），
且必须是无掩膜的（掩膜模板分数在本机实测不可信）。
"""

from __future__ import annotations

import pytest

from elona.models import Entrance, Hit, Observation, Word
from elona.policy import (
    BLIND_WALKS,
    CONFIRMS,
    DONE_DX,
    DONE_DY,
    ENTER_WAIT,
    EVIDENCE,
    FERRY_STALL_LIMIT,
    FERRY_TAP_LIMIT,
    FERRY_WAIT,
    HANDLERS,
    LOCATORS,
    MAP_WAIT,
    PHASE_ORDER,
    REFRESH_TAP_LIMIT,
    REFRESH_USE_LIMIT,
    REFRESH_WAIT,
    SCENE_STALL_LIMIT,
    SCENE_TAP_LIMIT,
    SCENE_WAIT,
    SETTLE_DX,
    SETTLE_DY,
    TRANSFER_DX,
    TRANSFER_DY,
    TRANSITIONS,
    WILD_WALK_LIMIT,
    WILD_WALK_POINT,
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
    """「点击继续」按标题锚点推：面板居中，存常量点只在 21:9 的画布上对得上。"""
    action = decide(obs("settlement"), ctx(phase="map"))
    assert action.kind == "tap"
    assert action.point == (120 + SETTLE_DX, 120 + SETTLE_DY)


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
    started = step(obs("auto_title", "auto_confirm", phase="enter"), ctx(phase="enter"))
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
    action = decide(obs("auto_confirm", phase="battle"), ctx(phase="battle"))
    assert action.kind == "tap" and action.point == (120, 120)
    assert "挂机" in action.note


def _with_words(frame: Observation, *texts: str) -> Observation:
    return Observation(
        phase=frame.phase,
        viewport=frame.viewport,
        hits=frame.hits,
        words=[Word(text=t, box=(0, 0, 10, 10), score=0.9) for t in texts],
    )


def test_enter_pauses_on_auto_stop_dialog_for_manual_kill():
    """大爹地出现、自动战斗结束：只能人工长按攻击击杀，留证暂停而不是自己猜出口。"""
    frame = _with_words(
        obs("auto_entry", "auto_confirm", phase="enter"), "当前地图出现大爹地", "自动战斗结束"
    )
    result = step(frame, ctx(phase="enter", auto_started=True))
    assert result.action.kind == "pause"
    assert "大爹地" in result.action.note
    assert result.phase == "enter"


def test_auto_stop_pause_also_fires_from_battle():
    frame = _with_words(obs("auto_confirm", phase="battle"), "当前地图出现大爹地")
    result = step(frame, ctx(phase="battle", auto_started=True))
    assert result.action.kind == "pause" and result.phase == "battle"


def test_auto_stop_pause_requires_auto_already_started():
    """开局那个「自动战斗」窗口正文也可能带弹窗样式，没开挂机前不当大爹地处理。"""
    frame = _with_words(obs("auto_confirm", phase="enter"), "当前地图出现大爹地")
    result = step(frame, ctx(phase="enter", auto_started=False))
    assert result.action.kind == "tap" and result.auto_started


def test_auto_unexpected_stop_dialog_taps_confirm_to_resume():
    """「自动战斗意外终止了，是否继续」：点确认接着挂机，不暂停、不离开。"""
    frame = _with_words(
        obs("auto_entry", "auto_confirm", phase="enter"), "自动战斗意外终止了", "是否继续"
    )
    result = step(frame, ctx(phase="enter", auto_started=True))
    assert result.action.kind == "tap" and result.action.point == (120, 120)
    assert result.phase == "enter" and result.auto_started
    assert "继续" in result.action.note


def test_map_switches_to_event_and_taps_avoid():
    """大世界随机遭遇框（开战/回避）压在入口标签上：转 event 相，只点「回避」。"""
    result = step(obs("event_avoid", "event_fight", phase="map"), ctx(phase="map"))
    assert result.phase == "event"
    assert result.action.kind == "tap" and result.action.point == (120, 120)
    assert "回避" in result.action.note


def test_event_returns_to_map_after_the_modal_closes():
    """回避成功后回到大世界：HUD 回来、两个按钮都不在了，转回 map 并重新开图。"""
    result = step(obs("hud", "dpad_up_arrow", phase="event"), ctx(phase="event"))
    assert result.phase == "map"
    assert result.action.kind == "tap" and "打开世界地图" in result.action.note


def test_robber_event_prefers_resist_then_grumble():
    """强盗打劫：「奋起反抗」→ 变出「可恶……」单按钮，再点它就被拉进野外战斗场景。"""
    resist = decide(obs("event_resist", "event_fight", phase="event"), ctx(phase="event"))
    assert resist.kind == "tap" and resist.point == (120, 120) and "奋起反抗" in resist.note

    grumble = decide(obs("event_grumble", phase="event"), ctx(phase="event"))
    assert grumble.kind == "tap" and grumble.point == (120, 120) and "可恶" in grumble.note


def test_event_switches_to_wild_when_wild_label_shows():
    """遭遇被拖进野外战斗场景：右上角出现「野外」标签，转 wild 相。"""
    result = step(obs("wild_label", "hud", phase="event"), ctx(phase="event"))
    assert result.phase == "wild"


def test_wild_walks_left_until_exit_ring_then_taps_it():
    """野外战斗场景：没看见出口圆环就点左侧往左走；圆环亮起来就点圆环。"""
    walk = step(obs("wild_label", "hud", phase="wild"), ctx(phase="wild"))
    assert walk.action.kind == "tap" and walk.action.point == WILD_WALK_POINT
    assert walk.phase == "wild" and walk.wild_taps == 1

    leave = step(obs("wild_label", "wild_exit", phase="wild"), ctx(phase="wild", wild_taps=3))
    assert leave.action.kind == "tap" and "出口圆环" in leave.action.note
    assert leave.phase == "wild"


def test_wild_pauses_after_walking_too_long():
    """走了上限还没看见出口圆环就停，别无限往左点。"""
    action = decide(obs("wild_label", phase="wild"), ctx(phase="wild", wild_taps=WILD_WALK_LIMIT))
    assert action.kind == "pause" and "出口圆环" in action.note


def test_wild_returns_to_map_when_scene_is_gone():
    """加载完回到大世界：HUD 在、「野外」标签没了，转回 map。"""
    result = step(obs("hud", phase="wild"), ctx(phase="wild"))
    assert result.phase == "map"


def test_enter_also_pauses_when_stop_text_is_unreadable():
    """挂机中又弹自动战斗框但正文读不清：同样停下，点掉确认后干等是死路。"""
    result = step(
        obs("auto_entry", "auto_confirm", phase="enter"), ctx(phase="enter", auto_started=True)
    )
    assert result.action.kind == "pause" and "读清" in result.action.note
    assert result.phase == "enter"

    plain = _with_words(obs("auto_entry", "auto_confirm", phase="enter"), "自动战斗设置")
    result = step(plain, ctx(phase="enter", auto_started=True))
    assert result.action.kind == "pause" and result.phase == "enter"


def test_settle_taps_panel_and_expects_exit():
    """结算面板「点击继续」跟着标题走：同一帧里标题在哪，点就在它下面 455 px。"""
    result = step(obs("settlement"), ctx(phase="settle"))
    assert result.action.kind == "tap"
    assert result.action.point == (120 + SETTLE_DX, 120 + SETTLE_DY)
    assert result.phase == "exit"


def test_settle_point_follows_the_panel_when_the_canvas_is_wider():
    """21:9 上面板整体右移 `extra_w/2`：点位必须跟着移，常量点会落到面板外。"""
    wide = Observation(
        phase="settle",
        viewport=(0, 0, 2133, 900),
        hits={"settlement": [hit("settlement", (1277, 100, 1317, 140))]},
    )
    action = decide(wide, ctx(phase="settle", extra_w=533))
    assert action.point == (1297 + SETTLE_DX, 120 + SETTLE_DY)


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


def test_exit_waits_instead_of_clicking_a_calibrated_guess():
    """传送动画里离开键会消失；按校准点会点到别处，宁可等。"""
    action = decide(obs(), ctx(phase="exit", exit_point=(1284, 872)))
    assert action.kind == "wait"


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
    """确认框一弹出来就停：刷新不可逆，确认键留给人。"""
    action = decide(obs("refresh_warning"), ctx(phase="refresh"))
    assert action.kind == "pause"
    assert "不点确认" in action.note and "留给人" in action.note


def test_refresh_phase_taps_use_inside_the_panel():
    """神像面板开着：点「使用」，下一步才是刷新确认框。"""
    use = hit("refresh_use", (1001, 542, 1152, 621))
    item = Observation(
        phase="refresh",
        viewport=(0, 0, 2133, 900),
        hits={"refresh_title_north": [hit("refresh_title_north")], "refresh_use": [use]},
    )
    action = decide(item, ctx(phase="refresh"))
    assert action.kind == "tap" and action.point == use.center
    assert "使用" in action.note and "不确认" in action.note


def test_refresh_phase_pauses_when_the_panel_has_no_use_template():
    """面板开着但「使用」没有可信模板：别瞎点，面板空白处可能是别的功能。"""
    action = decide(obs("refresh_title", "world_map"), ctx(phase="refresh"))
    assert action.kind == "pause" and "使用" in action.note


def test_refresh_use_is_tapped_at_most_once():
    """「使用」一局只许点一次：重进面板再点就是连烧两次神像次数。"""
    use = hit("refresh_use", (1001, 542, 1152, 621))
    item = Observation(
        phase="refresh",
        viewport=(0, 0, 2133, 900),
        hits={"refresh_title_north": [hit("refresh_title_north")], "refresh_use": [use]},
    )
    action = decide(item, ctx(phase="refresh", refresh_uses=REFRESH_USE_LIMIT))
    assert action.kind == "pause" and "第二次" in action.note


def test_refresh_done_is_acknowledged_after_the_confirm():
    """确认框过掉后弹「你感觉脚下的大地在微微震动」：这一步可以点，刷新已经发生了。

    按钮坐标按提示文字锚点推（`DONE_DX/DY`）：同一个绿「确认」在多个对话框里复用
    （`refresh_confirm` 放到自动战斗窗口上 0.888），认长相分不开。
    """
    done = hit("refresh_done", (851, 366, 1302, 398))
    item = Observation(
        phase="refresh",
        viewport=(0, 0, 2133, 900),
        hits={"refresh_done": [done], "world_map": [hit("world_map")]},
    )
    action = decide(item, ctx(phase="refresh"))
    assert action.kind == "tap"
    assert action.point == (done.center[0] + DONE_DX, done.center[1] + DONE_DY)
    assert "刷新" in action.note and "已经发生" in action.note


def test_map_never_taps_the_list_behind_the_refresh_done():
    """收尾提示是模态的：看不清它就会对着它后面的列表行连点，点到 stall 为止。"""
    item = obs_with_list(2399, 2398)
    item = Observation(
        phase="map",
        viewport=item.viewport,
        hits={**item.hits, "refresh_done": [hit("refresh_done", (851, 366, 1302, 398))]},
        flags=dict(item.flags),
        dungeons=item.dungeons,
    )
    action = decide(item, ctx(phase="map"))
    assert action.kind == "tap" and action.point[1] > 600  # 点在框里的按钮上，不是列表行
    assert "结果提示" in action.note


# ---------- 相转移与计数 ----------


@pytest.mark.parametrize(
    ("source", "evidence", "target"),
    [
        ("map", "refresh_title", "refresh"),
        ("map", "refresh_warning", "refresh"),
        ("map", "refresh_title_north", "refresh"),
        ("map", "refresh_done", "refresh"),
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


def test_step_drops_the_picked_dungeon_when_the_round_ends():
    """回城 = 一轮结束。不清「已选过」，下一轮 `_map` 会以为还在传送落地，永远不开图。"""
    result = step(
        obs("world_map", "hud_toggle"), ctx(phase="exit", dungeon_picked=True, picked_level=2399)
    )
    assert result.phase == "map"
    assert result.dungeon_picked is False and result.picked_level == 0
    # 回城后第一件事应该是开世界地图，而不是「等入口」
    after = decide(obs("hud", "hud_toggle"), ctx(phase="map", dungeon_picked=False))
    assert after.kind == "tap" and "小地图" in after.note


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


def test_confirms_are_visible_in_their_phase():
    """确认框是模态的：该相看不见它，后面的点击就全落在框外被吞掉。

    2026-12-13 真机：`map` 相没采 `enter_confirm_go`，入口框弹出来后同一个点位被点了 24 次。
    """
    for phase, entries in CONFIRMS.items():
        visible = set(PHASES[phase].templates)
        for name, _note in entries:
            assert name in visible, f"{phase} 相看不见确认框 {name}"


def test_locators_never_make_decisions():
    """定位器只给坐标。它一进 `EVIDENCE` / 相转移 / 确认框，掩膜模板的分就不能信了。"""
    templates = Templates(ASSETS).load()
    missing = [name for name in LOCATORS if name not in templates.specs]
    assert not missing, f"定位器引用了不存在的模板：{missing}"
    for name in LOCATORS:
        assert name not in EVIDENCE, f"{name} 是定位器，不能当证据"
        for rule in TRANSITIONS:
            assert name not in (*rule.need, *rule.block), f"{name} 不能参与相转移"
        for entries in CONFIRMS.values():
            assert name not in [n for n, _ in entries], f"{name} 不能当确认框"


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


def test_idling_holds_even_when_the_golden_auto_icon_misses():
    """挂机中交叉剑变金、掉到 0.795 打不中阈值：还有楼梯键这条证据，不许判卡死。"""
    result = step(obs("exit_shortcut", "hud"), ctx(phase="enter", auto_started=True, stall=11))
    assert result.action.kind == "wait" and result.stall == 0


def test_not_idling_still_stalls_in_dungeon():
    """豁免只认「已开自动 + 入口还在屏上」；没这两条，地牢里干等一样要卡死。"""
    result = step(obs("hud"), ctx(phase="enter", stall=11))
    assert result.action.kind == "wait" and result.stall == 12


# ---------- 选地宫：按难度最高 ----------


def obs_with_list(*levels: int, phase: str = "map", **flags: bool) -> Observation:
    """世界地图打开、读到若干行。行按顺序往下排，中心差 61。"""
    import elona.models as models

    rows = tuple(
        models.Dungeon(label=f"塔{lv}", level=lv, box=(1630, 200 + i * 61, 1810, 230 + i * 61))
        for i, lv in enumerate(levels)
    )
    item = Observation(
        phase=phase,
        viewport=(0, 0, 2133, 900),
        hits={"world_map": [hit("world_map")]},
        flags={"world_map_open": True, **flags},
        dungeons=rows,
    )
    return item


def test_map_taps_the_highest_level_row():
    item = obs_with_list(392, 846, 2398, 2396)
    action = decide(item, ctx(phase="map"))
    assert action.kind == "tap"
    # 点的是 2398 那一行（第三行），不是列表末尾、也不是难度最低的
    assert item.dungeons[2].level == 2398
    assert action.point == item.dungeons[2].center


def test_map_breaks_level_ties_by_taking_the_upper_row():
    item = obs_with_list(2398, 2398)
    action = decide(item, ctx(phase="map"))
    assert action.point == item.dungeons[0].center


def test_map_skips_the_rows_with_a_star():
    """行首带星 = 已通关，门已经消失；列表照样挂着它，但不能再点。"""
    from dataclasses import replace

    base = obs_with_list(2398, 2395, 2398)
    item = replace(
        base, dungeons=tuple(replace(row, cleared=row.level == 2398) for row in base.dungeons)
    )
    action = decide(item, ctx(phase="map"))

    assert action.kind == "tap"
    assert action.point == item.dungeons[1].center  # 2395，唯一还活着的那行
    assert "跳过 2 座已通关" in action.note


def test_map_pauses_when_every_row_is_cleared_and_no_refresh_entry():
    """全都带星、又看不见刷新入口：不猜坐标，留给人。"""
    from dataclasses import replace

    base = obs_with_list(2399, 2398)
    item = replace(base, dungeons=tuple(replace(row, cleared=True) for row in base.dungeons))
    action = decide(item, ctx(phase="map"))

    assert action.kind == "pause"
    assert "刷新" in action.note


def test_map_opens_the_refresh_dialog_when_every_row_is_cleared():
    """全带星但刷新区就在屏上：点它，只把确认框叫出来（确认留给人）。"""
    from dataclasses import replace

    base = obs_with_list(2399, 2398)
    button = hit("refresh_button", (1450, 790, 1530, 872))
    item = replace(
        base,
        dungeons=tuple(replace(row, cleared=True) for row in base.dungeons),
        hits={**base.hits, "refresh_button": [button]},
    )
    action = decide(item, ctx(phase="map"))

    assert action.kind == "tap" and action.point == button.center
    assert "打开刷新确认框" in action.note
    assert "不确认" in action.note


def test_refresh_taps_are_counted_and_then_stop():
    """刷新入口点不中就别空转：到上限停下来留证。"""
    from dataclasses import replace

    base = obs_with_list(2399)
    button = hit("refresh_button", (1450, 790, 1530, 872))
    item = replace(
        base,
        dungeons=tuple(replace(row, cleared=True) for row in base.dungeons),
        hits={**base.hits, "refresh_button": [button]},
    )

    first = step(item, ctx(phase="map"))
    assert first.action.kind == "tap" and first.refresh_taps == 1
    assert first.refresh_wait == REFRESH_WAIT

    # 冷却里不再点：面板有开启动画，连点第二下可能点在「取消」上
    cooling = step(item, ctx(phase="map", refresh_taps=1, refresh_wait=REFRESH_WAIT))
    assert cooling.action.kind == "wait"
    assert cooling.refresh_taps == 1

    stuck = step(item, ctx(phase="map", refresh_taps=REFRESH_TAP_LIMIT))
    assert stuck.action.kind == "pause" and "都没弹出确认框" in stuck.action.note


def test_refresh_counter_clears_once_a_live_row_is_back():
    """列表里又有了能进的地宫：这轮不用刷新了，计数归零。"""
    item = obs_with_list(2399)
    result = step(item, ctx(phase="map", refresh_taps=2, refresh_wait=1))
    assert result.refresh_taps == 0 and result.refresh_wait == 0


def test_refresh_panel_blocks_the_list():
    """神像面板是模态的、压在列表上：看得见列表行也不许点（点了被面板吞掉）。

    2026-12-13 真机：面板标题是 `refresh_title_north`，`map` 相采样集里少了它，
    就会对着面板后面的列表行连点——和当初 `enter_confirm_go` 被点 24 次同一类坑。
    """
    use = hit("refresh_use", (1001, 542, 1152, 621))
    base = obs_with_list(2399, 2398)
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={
            **base.hits,
            "refresh_title_north": [hit("refresh_title_north")],
            "refresh_use": [use],
        },
        flags=dict(base.flags),
        dungeons=base.dungeons,
    )
    action = decide(item, ctx(phase="map"))
    assert action.kind == "tap" and action.point == use.center
    assert "使用" in action.note


def test_map_never_taps_through_the_refresh_warning():
    """确认框是模态的：它开着的时候连刷新入口都不许再点（点第二下就点到确认上了）。"""
    button = hit("refresh_button", (1450, 790, 1530, 872))
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"refresh_button": [button], "refresh_warning": [hit("refresh_warning")]},
    )
    action = decide(item, ctx(phase="map"))
    assert action.kind == "pause"


def test_map_ignores_the_list_when_it_is_empty():
    item = Observation(phase="map", viewport=(0, 0, 2133, 900), hits={"hud": [hit("hud")]})
    action = decide(item, ctx(phase="map"))
    assert action.kind == "tap"
    assert action.note.startswith("打开世界地图")


def test_map_opens_the_minimap_at_the_top_right_corner():
    """小地图缩略图钉在右上角，按画布余量平移；不要跟 `minimap_button` 的命中点。

    那张模板命中的是绿色地球（网络图标），实测点 25 次一次都没开图。
    """
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")], "minimap_button": [hit("minimap_button")]},
    )
    action = decide(item, ctx(phase="map", extra_w=533))
    assert action.point == (2064, 136)

    # 16:9 时就是资产空间里的原位
    narrow = decide(item, ctx(phase="map"))
    assert narrow.point == (1531, 136)


def test_map_stops_tapping_the_minimap_when_it_never_opens():
    """连点几次都没开图就别再点了：空转会把一整轮全耗在同一个点上。"""
    item = Observation(phase="map", viewport=(0, 0, 2133, 900), hits={"hud": [hit("hud")]})
    action = decide(item, ctx(phase="map", map_taps=3))
    assert action.kind == "pause" and "小地图" in action.note


def test_map_waits_for_the_hud_before_tapping_the_corner():
    """右上角是常量点位，所以必须看见 HUD 才点——大世界以外它指向别的东西。"""
    action = decide(obs(), ctx(phase="map"))
    assert action.kind == "wait"


def test_map_stops_reopening_once_a_dungeon_is_picked():
    """传送完人站在入口旁，地图已关；再点小地图就会原地循环开图。"""
    item = Observation(
        phase="map", viewport=(0, 0, 2133, 900), hits={"hud_toggle": [hit("hud_toggle")]}
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True))
    assert action.kind == "wait"


def test_map_does_not_reopen_the_map_while_it_is_open():
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"world_map": [hit("world_map")], "hud_toggle": [hit("hud_toggle")]},
        flags={"world_map_open": True},
    )
    action = decide(item, ctx(phase="map"))
    assert action.kind == "wait"


def test_map_confirms_the_random_dungeon_dialog_before_anything_else():
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"worldmap_confirm": [hit("worldmap_confirm")]},
        dungeons=obs_with_list(2398).dungeons,
    )
    action = decide(item, ctx(phase="map"))
    assert action.kind == "tap" and "确认前往" in action.note


def test_step_marks_dungeon_picked_only_when_the_row_is_tapped():
    item = obs_with_list(2398, 3400)
    result = step(item, ctx(phase="map"))
    assert result.dungeon_picked is True

    # 已选过但列表还在（确认框还没弹出来）：继续点行是幂等的，卡死才是问题
    other = decide(item, ctx(phase="map", dungeon_picked=True))
    assert other.kind == "tap" and other.note.startswith("选难度最高")


def test_dungeon_picked_clears_when_entering_the_dungeon():
    item = Observation(
        phase="map", viewport=(0, 0, 2133, 900), hits={"world_portal": [hit("world_portal")]}
    )
    result = step(item, ctx(phase="map", dungeon_picked=True))
    assert result.phase == "enter"
    assert result.dungeon_picked is False


def test_refresh_entry_on_the_world_map_does_not_hijack_the_map_phase():
    """刷新入口在世界地图上一直可见；拿它当转移证据会白烧一次刷新机会。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"refresh_button": [hit("refresh_button")]},
    )
    assert next_phase(item, ctx(phase="map")) == "map"


def test_refresh_warning_holds_the_refresh_phase_against_the_map_behind_it():
    """确认框后面就是世界地图（`world_map` 照样命中）：不许因此判成"回到 map 相"。"""
    item = Observation(
        phase="refresh",
        viewport=(0, 0, 2133, 900),
        hits={"world_map": [hit("world_map")], "refresh_warning": [hit("refresh_warning")]},
    )
    assert next_phase(item, ctx(phase="refresh")) == "refresh"


# ---------- 传送落地：走向入口 ----------


def entrance(point=(932, 490), level=2398, source="template:entrance_castle") -> Entrance:
    """一个「已经吸附到入口精灵」的候选——真机上点位就是这么来的（标签只给难度）。"""
    return Entrance(point=point, level=level, box=(947, 552, 1071, 585), source=source)


def test_map_taps_the_entrance_after_teleporting():
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance(),),
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True))
    assert action.kind == "tap"
    assert action.point == (932, 490)
    assert "2398" in action.note


def test_map_picks_the_entrance_that_matches_the_rounds_level():
    """一屏可以有好几座地宫（实测 2398 与 231 同屏）；点邻居就白跑一层。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1500, 620), 231), entrance((700, 300), 2398)),
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True, picked_level=2398))
    assert action.point == (700, 300)


def test_map_falls_back_to_the_hardest_label_when_the_level_is_unknown():
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1500, 620), 231), entrance((700, 300), 2398)),
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True))
    assert action.point == (700, 300)


def test_map_probes_the_upper_half_when_the_centre_is_blocked():
    """角色站在入口上时中心点正好点在角色身上，改点建筑上半截。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1500, 700), 2398),),
    )
    action = decide(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=1,
            last_entrance=(1500, 700),
        ),
    )
    assert action.kind == "tap"
    assert action.point == (1500, 700 - 45)
    assert "上半截" in action.note


def test_map_counts_the_walk_step_and_cycles_back_to_the_centre():
    """走位那一下也要数：不然 `taps % 3` 卡在"走位"，会一直点同一块地面。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1717, 578), 2398),),
    )
    walked = step(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=2,
            last_entrance=(1717, 578),
            extra_w=533,
        ),
    )
    assert walked.action.note.startswith("点地面走向") and walked.entrance_taps == 3
    # 下一帧重新从"点中心"开始，而不是继续点地面
    again = step(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=3,
            last_entrance=(1717, 578),
            extra_w=533,
        ),
    )
    assert again.action.note.startswith("点地宫入口")


def test_entrance_jitter_does_not_restart_the_probe():
    """标签框心逐帧抖几十像素是常态，不能当成"走过去了一步"。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1717, 578), 2398),),
    )
    result = step(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=1,
            last_entrance=(1690, 570),
            extra_w=533,
        ),
    )
    assert result.entrance_taps == 2
    assert result.action.note.startswith("点地宫入口上半截")


def test_map_walks_on_the_ground_when_two_taps_did_nothing():
    """中心、上半截都点不中：点地面走开一步，镜头挪了入口才露出来。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1500, 700), 2398),),
    )
    action = decide(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=2,
            last_entrance=(1500, 700),
        ),
    )
    assert action.kind == "tap"
    assert action.note.startswith("点地面走向")
    # 从入口朝屏幕中心退一步，所以落在入口的左上方
    assert action.point[0] < 1500 and action.point[1] < 700


def test_map_walk_point_stays_left_of_the_right_hud():
    """入口贴着右边 HUD 时，朝中心退一步会落进装备/道具那一列——那里一点就开面板。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1717, 578), 2398),),
    )
    action = decide(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=2,
            last_entrance=(1717, 578),
            extra_w=533,
        ),
    )
    assert action.kind == "tap" and action.note.startswith("点地面走向")
    assert action.point[0] == 860 + 533


def test_map_walks_towards_an_entrance_that_is_off_screen():
    """入口本体在画面外、只露出半行标签：先把镜头挪过去，不点那个被夹到边上的点。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((492, -60), 2399),),
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True, picked_level=2399))
    assert action.kind == "tap"
    assert action.note.startswith("点地面靠近")
    assert action.point[1] >= 110


def test_walk_point_steps_a_full_stride_away_from_the_entrance():
    """步长固定：角色正站在入口上时（入口≈屏幕中心），按比例退只有几十像素，走不开。"""
    point = (1066, 450)  # 21:9 画布中心
    action = decide(
        Observation(
            phase="map",
            viewport=(0, 0, 2133, 900),
            hits={"hud": [hit("hud")]},
            entrances=(entrance(point, 2398),),
        ),
        ctx(phase="map", dungeon_picked=True, entrance_taps=2, last_entrance=point, extra_w=533),
    )
    assert action.kind == "tap" and action.note.startswith("点地面")
    walked = ((action.point[0] - point[0]) ** 2 + (action.point[1] - point[1]) ** 2) ** 0.5
    assert walked == pytest.approx(180, abs=2)


def test_map_gives_up_the_dungeon_when_the_entrance_never_takes():
    """入口点不动就别死磕：重开世界地图换下一座，这一座记进 `dead`。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance(),),
    )
    result = step(item, ctx(phase="map", dungeon_picked=True, picked_level=2398, entrance_taps=9))
    # 这一步点的是小地图（重开图），并且本轮作废、难度记进 dead
    assert result.action.kind == "tap" and "放弃" in result.action.note
    assert result.dungeon_picked is False
    assert 2398 in result.dead


def test_entrance_taps_keep_counting_when_the_label_jumps():
    """OCR 逐帧在同一座入口的两个位置间跳（1008/827 交替），不能当成走动清零。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((300, 400), 2398),),
    )
    result = step(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=0,
            last_entrance=(932, 490),
        ),
    )
    assert result.action.point == (300, 400)
    assert result.entrance_taps == 1
    assert result.last_entrance == (300, 400)


def test_map_waits_when_the_entrance_was_not_read():
    """读不到「难度」也不猜：模板定位器没命中就等，传送落点每次都不同。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True))
    assert action.kind == "wait"


def test_map_accepts_the_entrance_template_as_a_locator():
    """文字读不到（被 HUD 压住/字太小）才用定位器；它只给点位，不参与判定。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={
            "hud": [hit("hud")],
            "entrance_castle": [hit("entrance_castle", (800, 300, 880, 400))],
        },
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True))
    assert action.kind == "tap" and action.point == (840, 350)
    assert "template" in action.note or "难度" in action.note


def test_map_ignores_the_entrance_before_a_dungeon_is_picked():
    """还没选地宫时读到「难度」不该乱点，先按流程开图。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance(),),
    )
    action = decide(item, ctx(phase="map"))
    assert action.kind == "tap"
    assert action.note.startswith("打开世界地图")


def test_step_waits_out_the_loading_screen_after_going_in():
    """按下「前往」之后有黑屏加载，这几帧里入口标签还在屏幕上，不许再点它。"""
    go = Hit(name="entrance_go", score=0.95, box=(1198, 602, 1369, 685))
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")], "entrance_go": [go]},
        entrances=(entrance(),),
    )
    pressed = step(item, ctx(phase="map", dungeon_picked=True))
    assert pressed.action.kind == "tap" and pressed.action.point == go.center
    assert pressed.entering == 3

    # 下一帧开始只等：确认框没了、入口标签还在，照样不点
    quiet = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance(),),
    )
    waited = step(quiet, ctx(phase="map", dungeon_picked=True, entering=3))
    assert waited.action.kind == "wait" and "加载" in waited.action.note


def test_entering_the_dungeon_clears_the_loading_latch():
    item = Observation(
        phase="map", viewport=(0, 0, 2133, 900), hits={"auto_entry": [hit("auto_entry")]}
    )
    result = step(item, ctx(phase="map", entering=2))
    assert result.phase == "enter" and result.entering == 0


def test_map_waits_for_the_opening_animation_before_tapping_the_minimap_again():
    """缩略图是开关：开图动画约 1.5s，这期间再点一下就把刚打开的地图关回去。"""
    item = Observation(phase="map", viewport=(0, 0, 2133, 900), hits={"hud": [hit("hud")]})
    first = step(item, ctx(phase="map"))
    assert first.action.note.startswith("打开世界地图")
    assert first.map_wait == MAP_WAIT

    second = step(item, ctx(phase="map", map_wait=MAP_WAIT))
    assert second.action.kind == "wait"
    assert second.action.note.startswith("等世界地图打开")
    assert second.map_wait == MAP_WAIT - 1


def test_map_wait_clears_as_soon_as_the_map_is_open():
    opened = step(obs_with_list(2398), ctx(phase="map", map_wait=1))
    assert opened.map_wait == 0


def test_entrance_target_never_substitutes_a_different_door():
    """屏上读到的入口都对不上本轮选中的难度：不拿别的门顶替。

    顶替的代价是真机踩过的：选 2394 去点屏上的 2399 门 → 弹「这个地宫的门已经
    消失了」→ 把 2394 记进 dead → 三连撞门消失后 pause。
    """
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(
            Entrance(point=(815, -52), level=2399, source="template:entrance_castle"),
            Entrance(point=(1988, 580), level=2395, source="template:entrance_castle"),
        ),
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True, picked_level=2394, extra_w=533))

    assert action.kind == "wait"


def test_entrance_target_accepts_a_label_truncated_by_the_character():
    """「难度 943」被角色/血条挡掉一位读成「难度 94」：数字前缀还是同一座。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1988, 580), 94, source="label"),),
    )
    action = decide(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=943,
            extra_w=533,
            entrance_taps=BLIND_WALKS,
        ),
    )

    assert action.kind == "tap"
    assert action.point == (1988, 580)
    assert "点地宫入口" in action.note


def test_map_skips_the_dungeons_whose_door_is_gone():
    """打穿过的地宫还挂在列表里，但传送过去只剩「门已经消失了」。记住这些难度。"""
    item = obs_with_list(2398, 2396)
    action = decide(item, ctx(phase="map", dead=(2398,)))
    assert action.point == item.dungeons[1].center


def test_map_opens_the_refresh_dialog_when_every_door_is_gone():
    """全死了：撞过的难度作废了，刷新是唯一出路——但只打开确认框。"""
    button = hit("refresh_button", (1450, 790, 1530, 872))
    base = obs_with_list(2398, 2396)
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={**base.hits, "refresh_button": [button]},
        flags=dict(base.flags),
        dungeons=base.dungeons,
    )
    action = decide(item, ctx(phase="map", dead=(2398, 2396)))
    assert action.kind == "tap" and action.point == button.center
    assert "打开刷新确认框" in action.note


def test_dead_door_dialog_drops_the_round_and_remembers_the_level():
    """「这个地宫的门已经消失了」和「确定要前往」共用同一个绿按钮，只能靠标题认。"""
    gone = Hit(name="worldmap_confirm", score=0.9, box=(1166, 605, 1320, 677))
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")], "worldmap_confirm": [gone]},
        words=[Word(text="这个地宫的门已经消失了", box=(881, 361, 1263, 397), score=0.77)],
    )
    result = step(item, ctx(phase="map", dungeon_picked=True, picked_level=2398))
    assert result.action.kind == "tap" and result.action.point == gone.center
    assert "门已经消失" in result.action.note
    assert result.dungeon_picked is False
    assert result.dead == (2398,)
    assert result.dead_tries == 1


def test_go_confirm_keeps_the_round_and_locks_the_teleport():
    """「确定要前往该随机地宫吗？」按下后只等传送。

    这里一旦把选择作废，传送落地时 `_map` 会以为"本轮没选过"，重开地图再选下一座，
    变成连传三座地宫的环（2026-12-13 真机实测）。
    """
    go = Hit(name="worldmap_confirm", score=0.9, box=(1166, 605, 1320, 677))
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")], "worldmap_confirm": [go]},
        words=[Word(text="确定要前往该随机地宫吗？", box=(865, 364, 1267, 396), score=0.89)],
    )
    result = step(item, ctx(phase="map", dungeon_picked=True, picked_level=2399))

    assert result.action.point == go.center
    assert "确认前往" in result.action.note
    assert result.dungeon_picked is True
    assert result.picked_level == 2399
    assert result.dead == () and result.dead_tries == 0
    # 传送那 1–2s 里小地图还在，必须先锁一下，别又去开图
    assert result.entering == ENTER_WAIT


def test_unreadable_confirm_title_counts_as_go():
    """标题读不出来时按「前往」处理：误判成「门已消失」会白开一次图。"""
    go = Hit(name="worldmap_confirm", score=0.9, box=(1166, 605, 1320, 677))
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")], "worldmap_confirm": [go]},
    )
    result = step(item, ctx(phase="map", dungeon_picked=True, picked_level=2399))

    assert "确认前往" in result.action.note
    assert result.dungeon_picked is True and result.dead == ()


def test_map_stops_after_repeated_dead_doors():
    action = decide(obs("hud"), ctx(phase="map", dead_tries=3))
    assert action.kind == "pause" and "刷新" in action.note


def test_entering_the_dungeon_switches_the_phase_by_the_auto_icon():
    """进本后左边出现交叉剑：这是「已经在地牢里」的证据，map 相据此让位。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"auto_entry": [hit("auto_entry")], "hud": [hit("hud")]},
    )
    assert next_phase(item, ctx(phase="map")) == "enter"


def test_map_walks_before_tapping_a_point_it_only_guessed():
    """点位还只是「标签推算值」（没吸到入口精灵）：先走位把精灵挪出来，别盲点。

    盲点的风险是真机上踩过的：推算点落进右侧快捷图标列，一点就开「选择使用道具」面板，
    面板盖住列表、后面所有点击被它吃掉，整轮卡死。
    """
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1717, 578), 2398, source="label"),),
    )
    action = decide(item, ctx(phase="map", dungeon_picked=True, picked_level=2398, extra_w=533))

    assert action.kind == "tap"
    assert action.note.startswith("点地面挪开镜头")


def test_map_falls_back_to_the_guessed_point_after_a_few_walks():
    """走了 `BLIND_WALKS` 步还是没看见精灵（新画法的建筑没采过）：退回盲点，别空走到底。"""
    item = Observation(
        phase="map",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")]},
        entrances=(entrance((1717, 578), 2398, source="label"),),
    )
    action = decide(
        item,
        ctx(
            phase="map",
            dungeon_picked=True,
            picked_level=2398,
            entrance_taps=BLIND_WALKS,
            last_entrance=(1717, 578),
            extra_w=533,
        ),
    )

    assert action.kind == "tap"
    assert action.note.startswith("点地宫入口")


# ---------- 刷新之后：设施传送书进小地图场景再出来 ----------


def test_refresh_done_hands_over_to_ferry():
    """刷新收尾提示点掉之后转去设施传送链路：刷新完还得进一次小地图场景才生效。"""
    result = step(obs("refresh_done", "world_map", phase="refresh"), ctx(phase="refresh"))
    assert result.action.kind == "tap"
    assert result.phase == "ferry"


def test_ferry_clears_the_old_list_state():
    """刷新后旧列表已作废：进传送链路时清掉 dead / 本轮选择，出来按新列表重选。"""
    result = step(
        obs("refresh_done", "world_map", phase="refresh"),
        ctx(
            phase="refresh", dead=(2394, 2399), dead_tries=2, dungeon_picked=True, picked_level=2394
        ),
    )
    assert result.phase == "ferry"
    assert result.dead == () and result.dead_tries == 0
    assert result.dungeon_picked is False and result.picked_level == 0


def test_ferry_closes_the_world_map_before_opening_the_bag():
    close = hit("worldmap_close", (1800, 10, 1850, 60))
    item = Observation(
        phase="ferry",
        viewport=(0, 0, 2133, 900),
        hits={"world_map": [hit("world_map")], "worldmap_close": [close]},
    )
    action = decide(item, ctx(phase="ferry"))
    assert action.kind == "tap" and action.point == close.center
    assert "关闭世界地图" in action.note


def test_ferry_opens_the_bag_from_the_big_world_hud():
    bag = hit("bag_button", (1320, 770, 1410, 860))
    item = Observation(
        phase="ferry",
        viewport=(0, 0, 2133, 900),
        hits={"hud": [hit("hud")], "bag_button": [bag]},
    )
    action = decide(item, ctx(phase="ferry"))
    assert action.kind == "tap" and action.point == bag.center
    assert "打开背包" in action.note


def test_ferry_walks_the_facility_book_chain():
    """背包 → 设施传送书 → 阅读 → 家园 → 确定传送：每一步都点当前界面那个模板。"""
    cases = (
        (("inventory_close", "facility_book"), "设施传送书"),
        (("inventory_close", "facility_read"), "阅读"),
        (("facility_home", "facility_title"), "家园"),
    )
    for names, expected in cases:
        item = obs(*names, phase="ferry")
        action = decide(item, ctx(phase="ferry"))
        assert action.kind == "tap", names
        assert action.point == (120, 120), names
        assert expected in action.note, (names, action.note)

    # 「确定传送吗？」的模板是标题文字，点在锚点偏移后的绿按钮上，不是文字中心
    confirm = hit("facility_transfer_confirm", (967, 364, 1171, 400))
    item = Observation(
        phase="ferry", viewport=(0, 0, 2133, 900), hits={"facility_transfer_confirm": [confirm]}
    )
    action = decide(item, ctx(phase="ferry"))
    assert action.kind == "tap"
    assert action.point == (confirm.center[0] + TRANSFER_DX, confirm.center[1] + TRANSFER_DY)
    assert "确认" in action.note


def test_ferry_waits_when_the_bag_has_no_book_slot_yet():
    action = decide(obs("inventory_close", phase="ferry"), ctx(phase="ferry"))
    assert action.kind == "wait" and "背包已打开" in action.note


def test_ferry_cools_down_after_each_tap_and_counts_it():
    item = obs("inventory_close", "facility_book", phase="ferry")
    first = step(item, ctx(phase="ferry"))
    assert first.action.kind == "tap"
    assert first.ferry_taps == 1 and first.ferry_wait == FERRY_WAIT

    cooling = step(item, ctx(phase="ferry", ferry_taps=1, ferry_wait=1))
    assert cooling.action.kind == "wait"
    assert cooling.ferry_taps == 1 and cooling.ferry_wait == 0


def test_ferry_stops_after_the_tap_limit():
    item = obs("hud", "bag_button", phase="ferry")
    action = decide(item, ctx(phase="ferry", ferry_taps=FERRY_TAP_LIMIT))
    assert action.kind == "pause" and "设施传送" in action.note


def test_ferry_hands_over_to_scene_when_the_counter_shows():
    item = obs("scene_counter", "hud", phase="ferry")
    result = step(item, ctx(phase="ferry"))
    assert result.phase == "scene"
    # 落地第一帧就点小地图开本地地图（开关，失败会按 SCENE_WAIT 冷却重试）
    assert result.action.kind == "tap" and "小地图" in result.action.note


def test_scene_opens_the_local_map_with_a_cooldown_then_pauses():
    item = obs("scene_counter", "hud", phase="scene")
    first = step(item, ctx(phase="scene"))
    assert first.action.kind == "tap" and "小地图" in first.action.note
    assert first.scene_taps == 1 and first.scene_wait == SCENE_WAIT

    cooling = step(item, ctx(phase="scene", scene_taps=1, scene_wait=SCENE_WAIT))
    assert cooling.action.kind == "wait" and cooling.scene_wait == SCENE_WAIT - 1

    # 冷却已过（scene_wait=0）才到上限判定
    stuck = step(item, ctx(phase="scene", scene_taps=SCENE_TAP_LIMIT, scene_wait=0))
    assert stuck.action.kind == "pause" and "本地地图" in stuck.action.note


def test_scene_taps_the_exit_then_waits_for_the_world():
    exit_hit = hit("home_local_exit", (860, 670, 910, 720))
    item = Observation(
        phase="scene",
        viewport=(0, 0, 2133, 900),
        hits={"home_local_exit": [exit_hit], "scene_counter": [hit("scene_counter")]},
    )
    result = step(item, ctx(phase="scene"))
    assert result.action.kind == "tap" and result.action.point == exit_hit.center
    assert "出口" in result.action.note
    assert result.phase == "scene" and result.scene_leaving is True

    walking = decide(
        obs("scene_counter", "hud", phase="scene"), ctx(phase="scene", scene_leaving=True)
    )
    assert walking.kind == "wait" and "等角色走到门口" in walking.note


def test_scene_returns_to_map_when_the_bag_icon_is_back():
    assert next_phase(obs("bag_button", "hud", phase="scene"), ctx(phase="scene")) == "map"
    # 场景计数还在（还在家园里）就不许转走，哪怕背包图标类模板偶然命中
    blocked = obs("bag_button", "scene_counter", phase="scene")
    assert next_phase(blocked, ctx(phase="scene")) == "scene"


def test_refresh_uses_survive_the_ferry_round_trip():
    """「使用」次数跨相保留：进程内已经烧过一次，传送书来回之后不能忘掉。"""
    item = obs("hud", "bag_button", phase="ferry")
    result = step(item, ctx(phase="ferry", refresh_uses=REFRESH_USE_LIMIT))
    assert result.refresh_uses == REFRESH_USE_LIMIT


def test_ferry_and_scene_tolerate_long_loading_waits_but_still_pause():
    """传送加载/走出口有十几帧没有模板证据：放宽 stall 预算，但到顶照样 pause。"""
    for phase, limit in (("ferry", FERRY_STALL_LIMIT), ("scene", SCENE_STALL_LIMIT)):
        waiting = decide(obs(phase=phase), ctx(phase=phase, stall=limit - 1))
        assert waiting.kind == "wait", phase
        stuck = decide(obs(phase=phase), ctx(phase=phase, stall=limit))
        assert stuck.kind == "pause" and "没进展" in stuck.note, phase
