"""策略：吃 `Observation` 出 `Action`，纯函数，不碰 ADB、不读写文件、不持跨帧状态。

分层契约（`docs/design/architecture.md`「策略形态」）：

- 每个相一个子状态机，分支上限 3；分支一多就拆，或改查表。
- `decide(obs, ctx) -> Action` 是子状态机本体；`next_phase` 只做相转移；
  `step(obs, ctx) -> Step` 把两者拼成执行循环要的一步。
- 时序逻辑不在本模块：等待、超时、暂停留证都是执行循环的事。这里只有"看到什么就做什么"。

**只用无掩膜模板**（`EVIDENCE`）：本机实测 34 条掩膜模板在同一张城市帧上有 23 条过了
阈值，而它们与模板的形状相关只有 0.13–0.63——分数不可信。掩膜口径已改成去均值，
但这 34 条的阈值仍是旧口径调的，重校前一律不拿来做决策。

**没有证据就不点**：`MISSING` 列的几处缺口，能等的（怪没到、动画没播完）就 `wait`，
猜坐标才有损失的（刷新弹窗、地牢内寻路）一律 `pause`——猜错一次可能就是不可逆的进度损失。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .models import Action, Observation

PHASE_ORDER = ("map", "enter", "battle", "settle", "exit", "refresh")

# 开环前必须补的几处，只能暂停，不许猜坐标。
MISSING: dict[str, str] = {
    "map": "世界地图的地宫列表（要 OCR 读行，光模板不够）",
    "enter": "地牢里找入口/寻路（`entrance_*` 是掩膜模板，重校阈值前不可信）",
    "battle": "战斗开始的信号（怪还没到，只能靠 battle_setup/melee/ranged 三张无掩膜模板）",
    "settle": "结算动画播完（`settlement` 命中之前只能等，别抢点）",
    "refresh": "刷新警告弹窗的确认按钮",
}

# 策略读到的每一个模板名。全部必须是无掩膜的，且必须出现在对应相的采样集里。
EVIDENCE: tuple[str, ...] = (
    "settlement",
    "portal",
    "world_portal",
    "npc_goodbye",
    "npc_walkaway",
    "battle_setup",
    "battle_melee",
    "battle_ranged",
    "scene_completion_star",
    "exit_shortcut",
    "exit_down_partial",
    "refresh_button",
    "refresh_title",
    "refresh_warning",
    "enter_confirm_go",
    "auto_confirm",
    "auto_entry",
    "world_map",
)

# 传送门：世界地图上点了就进地宫/换图。两张都是无掩膜的，但本机还没有真实命中样本
PORTALS = ("portal", "world_portal")
DIALOGS = ("npc_goodbye", "npc_walkaway")
# 确认类按钮：命中就点，note 跟着具体是哪个框，避免日志里分不清点的是什么
CONFIRMS: tuple[tuple[str, str], ...] = (
    ("enter_confirm_go", "进本确认框：点「前往」"),
    ("auto_confirm", "自动战斗窗口：点「确认」开始挂机"),
)
BATTLE_RUNNING = ("battle_melee", "battle_ranged")


@dataclass(frozen=True, slots=True)
class PhaseCtx:
    """一次决策的只读上下文。字段全部由执行循环维护，策略只读不写。"""

    phase: str = "map"
    stall: int = 0
    stall_limit: int = 12
    rounds: int = 0
    max_rounds: int = 0
    # 校准值兜底：模板没命中时点它，比"沿用上一帧坐标"可靠
    exit_point: tuple[int, int] | None = None
    # 结算面板的「点击继续」；本机实测设备 (1285,845) → 逻辑 (1117,735)
    settle_point: tuple[int, int] = (1117, 735)
    # 本轮自动战斗是否已开。真机上挂机中再点那个交叉剑图标就是**停止挂机**，
    # 所以入口只能点一次——置位时机是「确认」按下去的瞬间，不是点入口的瞬间：
    # 点了入口但面板没弹出来时还要能重试。
    auto_started: bool = False


@dataclass(frozen=True, slots=True)
class Step:
    """执行循环要的一步：做什么、下一步用哪个相、计数器怎么走。"""

    action: Action
    phase: str
    stall: int = 0
    rounds: int = 0
    auto_started: bool = False


@dataclass(frozen=True, slots=True)
class Transition:
    """相转移规则：`need` 里任一命中即转，`block` 里任一命中就不转。"""

    source: str
    target: str
    need: tuple[str, ...]
    block: tuple[str, ...] = field(default_factory=tuple)


# 只写"看到什么就退回/前进到哪相"。顺序有意义：同源多条规则取第一条命中的。
TRANSITIONS: tuple[Transition, ...] = (
    Transition("map", "refresh", ("refresh_button", "refresh_title")),
    Transition("enter", "battle", ("battle_setup", "battle_melee", "battle_ranged")),
    # 挂机时不一定会经过 battle 相（本机战斗图标还没校），结算得能从 enter 直接接上
    Transition("enter", "settle", ("settlement",)),
    Transition("battle", "settle", ("settlement",)),
    Transition("settle", "exit", ("exit_shortcut",), ("settlement", "world_map")),
    Transition("settle", "map", ("world_map",), ("settlement",)),
    Transition("enter", "map", ("world_map",)),
    Transition("battle", "map", ("world_map",)),
    Transition("exit", "map", ("world_map",)),
    Transition("refresh", "map", ("world_map",), ("refresh_button", "refresh_title")),
)


def _first(obs: Observation, names: tuple[str, ...]):
    """按优先级取第一个命中的模板，返回 Hit；一个都没有返回 None。"""
    for name in names:
        hit = obs.find(name)
        if hit is not None:
            return hit
    return None


def _wait(ms: int, note: str) -> Action:
    return Action(kind="wait", ms=ms, note=note)


def _tap(point: tuple[int, int], note: str) -> Action:
    return Action(kind="tap", point=point, note=note)


# ---------- 六个子状态机：每个最多三条分支，返回 (动作, 期望的下一相) ----------


def _map(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """世界地图/城市：结算弹窗先关掉；看见传送门就点；其余等。"""
    if obs.find("settlement"):
        return _tap(ctx.settle_point, "地图上出现结算弹窗：先关掉"), None
    portal = _first(obs, PORTALS)
    if portal is not None:
        return _tap(portal.center, f"点传送门：{portal.name}"), "enter"
    return _wait(600, f"等入口：{MISSING['map']}"), None


def _confirmed(obs: Observation) -> tuple[object, str] | None:
    """按顺序找确认类按钮，返回 (命中, 说明)；都没命中返回 None。"""
    for name, note in CONFIRMS:
        hit = obs.find(name)
        if hit is not None:
            return hit, note
    return None


def _enter(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """进本路程：确认框先点掉（进本「前往」/ 自动战斗「确认」）；NPC 挡路就走开。

    确认框都关掉后，还在城里没进本、或进了本还没开自动，就看左侧入口按一次。
    `ctx.auto_started` 一旦置位就不再碰入口——挂机中那一下是停止，不是重启。
    """
    confirmed = _confirmed(obs)
    if confirmed is not None:
        hit, note = confirmed
        return _tap(hit.center, note), None
    dialog = _first(obs, DIALOGS)
    if dialog is not None:
        return _tap(dialog.center, "NPC 对话：先走开"), None
    if not ctx.auto_started:
        entry = obs.find("auto_entry")
        if entry is not None:
            return _tap(entry.center, "开自动战斗：点左侧交叉剑入口"), None
        return _wait(500, f"等进入地宫：{MISSING['enter']}"), None
    # 已经开好自动：剩下的就是等怪打完出结算，这个阶段别催、别乱点
    return _wait(2000, "挂机中：等结算面板"), None


def _battle(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """自动战斗窗口开着就点「确认」；已经在打就等；其余等战斗开始。"""
    confirmed = _confirmed(obs)
    if confirmed is not None:
        hit, note = confirmed
        return _tap(hit.center, note), None
    if _first(obs, BATTLE_RUNNING) is not None:
        return _wait(800, "战斗进行中"), None
    return _wait(500, f"等战斗开始：{MISSING['battle']}"), None


def _settle(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    if obs.find("settlement"):
        return _tap(ctx.settle_point, "关闭本轮结算"), "exit"
    if obs.find("scene_completion_star"):
        return _wait(600, "结算动画播放中"), None
    return _wait(500, "等结算面板"), None


def _exit(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    shortcut = obs.find("exit_shortcut")
    if shortcut is not None:
        return _tap(shortcut.center, "按离开键"), None
    partial = obs.find("exit_down_partial")
    if partial is not None:
        return _tap(partial.center, "离开键只露下半：按锚点"), None
    if ctx.exit_point is not None:
        return _tap(ctx.exit_point, "离开键模板未命中：用校准点"), None
    return _wait(600, "等离开键出现"), None


def _refresh(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    if obs.find("refresh_warning"):
        return Action(kind="pause", note=f"刷新警告：{MISSING['refresh']}"), None
    button = obs.find("refresh_button")
    if button is not None:
        return _tap(button.center, "使用地宫刷新"), None
    return _wait(600, "等刷新面板"), None


HANDLERS = {
    "map": _map,
    "enter": _enter,
    "battle": _battle,
    "settle": _settle,
    "exit": _exit,
    "refresh": _refresh,
}


def next_phase(obs: Observation, ctx: PhaseCtx) -> str:
    """只看证据决定要不要换相；证据不足就留在原地。"""
    for rule in TRANSITIONS:
        if rule.source != ctx.phase:
            continue
        if any(name in obs.hits for name in rule.block):
            continue
        if any(name in obs.hits for name in rule.need):
            return rule.target
    return ctx.phase


def _idling(obs: Observation, ctx: PhaseCtx) -> bool:
    """挂机中：自动已经开好，人还在地牢里（左侧交叉剑入口还在屏上）。

    这个状态下长时间画面不变是正常的，撑不住的是重开一局/换图那种卡死。
    """
    return ctx.auto_started and obs.find("auto_entry") is not None


def _guard(ctx: PhaseCtx, *, idling: bool = False) -> Action | None:
    """相内兜底：未知相、轮数到顶、卡住太久，都不许继续点。"""
    if ctx.phase not in HANDLERS:
        return Action(kind="pause", note=f"未知阶段：{ctx.phase}")
    if ctx.max_rounds and ctx.rounds >= ctx.max_rounds:
        return Action(kind="abort", note=f"已完成 {ctx.rounds} 轮")
    if not idling and ctx.stall >= ctx.stall_limit:
        return Action(kind="pause", note=f"{ctx.phase} 相连续 {ctx.stall} 帧没进展")
    return None


def decide(obs: Observation, ctx: PhaseCtx) -> Action:
    """子状态机本体：当前相 + 当前帧 → 一个动作。不推进相、不改计数。"""
    blocked = _guard(ctx, idling=_idling(obs, ctx))
    if blocked is not None:
        return blocked
    return HANDLERS[ctx.phase](obs, ctx)[0]


def step(obs: Observation, ctx: PhaseCtx) -> Step:
    """执行循环的入口：先按证据换相，再决策，最后把计数器算好交给下一帧。"""
    phase = next_phase(obs, ctx)
    rounds = ctx.rounds + (1 if ctx.phase == "exit" and phase == "map" else 0)
    base = replace(ctx, phase=phase, rounds=rounds, stall=0 if phase != ctx.phase else ctx.stall)

    blocked = _guard(base, idling=_idling(obs, base))
    if blocked is not None:
        action, ahead = blocked, None
    else:
        action, ahead = HANDLERS[base.phase](obs, base)

    target = ahead or base.phase
    # 只在"留在原相且只是等"的时候累加，点过、换过相都算有进展。
    # 两种合法等待不计 stall：战斗图标亮着、以及挂机等人自己打完出结算。
    running = _first(obs, BATTLE_RUNNING) is not None
    stalled = action.kind == "wait" and target == ctx.phase and not running
    stalled = stalled and not _idling(obs, base)
    return Step(
        action=action,
        phase=target,
        stall=ctx.stall + 1 if stalled else 0,
        rounds=rounds,
        auto_started=_auto_flag(obs, ctx, action, target),
    )


def _auto_flag(obs: Observation, ctx: PhaseCtx, action: Action, target: str) -> bool:
    """维护「本轮自动战斗已开」。

    置位只认「确认按下去」这一个证据：绿色确认按钮命中、并且这一帧点的就是它。
    点入口不算——面板没弹出来时还得再点一次。回城（`map`）就清掉，下一轮重开。
    """
    if target == "map":
        return False
    confirm = obs.find("auto_confirm")
    if action.kind == "tap" and confirm is not None and action.point == confirm.center:
        return True
    return ctx.auto_started
