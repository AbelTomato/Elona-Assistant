"""策略：吃 `Observation` 出 `Action`，纯函数，不碰 ADB、不读写文件、不持跨帧状态。

分层契约（`docs/design/architecture.md`「策略形态」）：

- 每个相一个子状态机，分支上限 3；分支一多就拆，或改查表。
- `decide(obs, ctx) -> Action` 是子状态机本体；`next_phase` 只做相转移；
  `step(obs, ctx) -> Step` 把两者拼成执行循环要的一步。
- 时序逻辑不在本模块：等待、超时、暂停留证都是执行循环的事。这里只有"看到什么就做什么"。

**判定只用无掩膜模板**（`EVIDENCE`）：本机实测 34 条掩膜模板在同一张城市帧上有 23 条过了
阈值，而它们与模板的形状相关只有 0.13–0.63——分数不可信。掩膜口径已改成去均值，
但这 34 条的阈值仍是旧口径调的，重校前一律不拿来做判定。

**定位器（`LOCATORS`）是另一回事**：它只回答"点哪儿"，不回答"现在是什么相"。掩膜模板
读错一次就是多点一下、下帧重来；判定读错会把整轮判到别的相去，代价不对等。所以
`LOCATORS` 允许收掩膜模板，但**不许**出现在 `TRANSITIONS` / `CONFIRMS` / `EVIDENCE` 里，
`tests/test_policy.py` 有测试钉住这条。

**没有证据就不点**：`MISSING` 列的几处缺口，能等的（怪没到、动画没播完）就 `wait`，
猜坐标才有损失的（刷新弹窗、地牢内寻路）一律 `pause`——猜错一次可能就是不可逆的进度损失。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from .models import LOGICAL_H, LOGICAL_W, Action, Dungeon, Entrance, Hit, Observation

PHASE_ORDER = (
    "map",
    "enter",
    "battle",
    "settle",
    "exit",
    "refresh",
    "ferry",
    "scene",
    "event",
    "wild",
)

# 开环前必须补的几处，只能暂停，不许猜坐标。
MISSING: dict[str, str] = {
    "map": "地宫列表没读清，或大世界里找不到可点的入口",
    "enter": "地牢里找入口/寻路（`entrance_*` 是掩膜模板，重校阈值前不可信）",
    "battle": "战斗开始的信号（怪还没到，只能靠 battle_setup/melee/ranged 三张无掩膜模板）",
    "settle": "结算动画播完（`settlement` 命中之前只能等，别抢点）",
    "refresh": "刷新警告框里的「确认」（按下就不可逆，**故意不进自动**，留给人）",
    "ferry": "设施传送链路断了（背包/设施传送书/阅读/家园/确认某一步没认出来，或没进到小地图场景）",
    "scene": "小地图场景里开不了本地地图，或点了出口后没回到大世界",
    "wild": "野外战斗场景找不到出口圆环（`wild_exit` 是定位模板，可能被遮或没走到边界）",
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
    "refresh_title_north",
    "refresh_warning",
    "refresh_use",
    "refresh_done",
    # 刷新后要进一次小地图场景再出来：设施传送书链路（背包→书→阅读→家园→确认传送）
    "bag_button",
    "inventory_close",
    "facility_book",
    "facility_read",
    "facility_home",
    "facility_transfer_confirm",
    "scene_counter",
    "home_local_exit",
    "enter_confirm_go",
    "auto_confirm",
    "auto_entry",
    "world_map",
    "worldmap_confirm",
    # 大世界随机遭遇模态框（「开战 / 回避」「奋起反抗 / 我投降」「可恶……」）
    "event_avoid",
    "event_fight",
    "event_resist",
    "event_grumble",
    # 野外战斗场景右上角的「野外」标签（进场景后往左/右走找出口圆环离开）
    "wild_label",
)

# 传送门：世界地图上点了就进地宫/换图。两张都是无掩膜的，但本机还没有真实命中样本
PORTALS = ("portal", "world_portal")
DIALOGS = ("npc_goodbye", "npc_walkaway")

# 入口定位器：只给"点哪儿"，不参与相转移/确认框判定。掩膜模板允许收在这里——它读错
# 一次就是多点一下，下帧重来；判定读错代价完全不同。本机实测这几条在真入口上
# 0.33–0.58（入口不在视野时 0.26–0.59），阈值 0.78 基本不会误命中，所以只当兜底：
# 主线靠「难度 xxxx」那行文字（`Observation.entrances`），文字读不到才用它。
LOCATORS: tuple[str, ...] = (
    "entrance_castle",
    "entrance_castle_dpad",
    "entrance_tower",
    "entrance_tower_top",
    "entrance_cave",
    "entrance_forest",
    "entrance_forest_crown",
    # 野外战斗场景的出口圆环（走到地图边缘才亮起来，点了加载回大世界）
    "wild_exit",
    # 世界地图右上角的红 X（带掩膜）：只用来给"关闭世界地图"一个点位，不参与判定
    "worldmap_close",
)

# 右上角小地图缩略图（资产空间，右贴边）：点它才打开世界地图。
# 别用 `minimap_button`：那张模板命中的是右上角绿色地球+显示器图标（实测 0.998），
# 它是网络/服务器入口，点 25 次一次都没开图（2026-12-13 真机）。缩略图本身钉在画面
# 右上角、随画面宽度平移，所以按 `extra_w` 右移即可，不需要模板。
MINIMAP_POINT = (1531, 136)
# 连续点几次小地图还没开图就停下来：这个循环一旦空转，就是无限点同一个点。
MAP_TAP_LIMIT = 3
# 点完小地图后先等几帧再考虑下一次点击：缩略图是**开关**，开图动画约 1.5s，
# 动画期间 `_map_open` 还是 False，连点就会把刚打开的地图又关回去（实测白烧 3 次）。
MAP_WAIT = 2
# 刷新链路：地宫列表没有活口时，点右下角的刷新入口（绿箭头）把确认框叫出来。
# 这条链路的终点是**确认框弹出来**，不是刷新完成——刷新次数是不可逆资源（本机 28/28），
# 扣一次就没了，所以 `_refresh` 见到确认框就 `pause` 留证，确认键留给人。
REFRESH_TAP_LIMIT = 2
# 点完刷新入口等面板/确认框出来：面板有开启动画，这几帧别连点（连点在模态面板上
# 第二下常常落在空白处，某些界面里那就是「取消」）。
REFRESH_WAIT = 2
# 设施传送链路（刷新后进小地图场景再出来）：点一步停一帧，避免连点把开关/弹窗点回去；
# 整条链路最多点这么多次，到顶还进不了场景就 pause 留证（不空转）。
FERRY_WAIT = 2
FERRY_TAP_LIMIT = 16
# 传送加载约 10–15s（真机实测 8 帧左右没有任何可识别模板），出口走回大世界约 11 帧；
# 这两段是合法等待，给更宽的 stall 预算，但仍然有限——真卡死照样 pause 留证。
FERRY_STALL_LIMIT = 40
SCENE_STALL_LIMIT = 30
# 「确定传送吗？」的确认按钮偏移（逻辑像素，相对标题文字框心）。`facility_transfer_confirm`
# 那张模板只是 36×204 的标题文字「确定传送吗？」，不是按钮——直接点它中心只会点在面板空白处
# （2026-12-15 真机：连点 8 次确认框不消失）。按钮是复用的绿确认，按文字锚点推：标题框心
# 逻辑 (1069,382)，真帧绿按钮框 (1161,599)-(1326,683)、中心 (1244,641)，偏移 (175,259)。
TRANSFER_DX = 175
TRANSFER_DY = 259
# 小地图场景：点小地图开本地地图也是开关，同样要冷却；连点几次没开出来就停。
SCENE_WAIT = 2
SCENE_TAP_LIMIT = 3
# 神像面板里的「使用」一局只许点一次。它下一步要么弹刷新确认框、要么直接刷新
# （扣掉一次神像次数，本机「剩余 4/5」），两种都不该再点第二次——重进面板再点一次
# 就是连着烧两次不可逆资源。
REFRESH_USE_LIMIT = 1
# 刷新收尾提示「你感觉脚下的大地在微微震动」里那颗绿「确认」，相对提示文字的偏移
# （逻辑像素）。用锚点偏移而不是再存一张绿按钮模板：绿按钮在多个对话框里复用，
# `refresh_confirm` 放到自动战斗窗口上都有 0.888，像素根本分不开；提示框是居中固定
# 弹窗，位置稳定，按文字锚点推比认按钮长相可靠。
DONE_DX = 167
DONE_DY = 258
# 结算面板里的「点击继续」：同样按标题文字锚点推，而不是存一个常量点。面板是居中
# 定尺寸弹窗，标题模板的框心在 (1111,258)、「点击继续」在 (1066,711)（21:9 实测），
# 两者相对位置与画布宽度无关。存常量点只在 21:9 上对得上：16:9 时整块面板左移
# `extra_w/2`，常量点会偏到面板右边缘外。
SETTLE_DX = -45
SETTLE_DY = 453
# 走位步长（逻辑像素）：入口旁边那块空地离入口多远。固定值，理由见 `_walk_point`
WALK_STEP = 180
# 右侧 HUD 图标带（装备/道具/坐骑）的左边界（资产空间；右贴边，加 `extra_w`）。
# 走位点落进去就不是"点地面"，而是点了一个按钮：实测 (1540,543) 打开「选择使用道具」
# 面板，面板盖住列表、后面所有点击被吞，整轮卡死。走位点一律压在它左边。
HUD_LEFT = 860
# 入口精灵没被认出来（压在右侧图标列底下、或本体在画面外）时，先走几步把它挪进画面，
# 走这么多步还看不见才退化成盲点「标签推算点」。盲点有风险：推算点是按固定偏移算的，
# 落在快捷图标上就会点开面板、把后面所有点击吃掉（实测「选择使用道具」）。所以盲点
# 只在走位无效之后才用，且仍受 `ENTRANCE_TAP_LIMIT` 兜底。
BLIND_WALKS = 3
# 入口上半截：角色站在入口上时中心被挡住，往上抬这么多点建筑本体
ENTRANCE_LIFT = 45
# 点位收敛边界：贴边会点到顶部状态条或 HUD
MARGIN = 40
MARGIN_TOP = 110
# 认「这一下点的是入口」的半径：中心/上半截/走位点都落在这个圈里
PROBE_RADIUS = 260
# 连着几次撞上「这个地宫的门已经消失了」就停：再撞下去只能靠刷新，而刷新次数不可逆
DEAD_TRIES_LIMIT = 3
# 点了几次入口都没弹「前往」就停（每次都是先点入口、没动静再点地面走过去）。
# 3 下一个循环（中心 → 上半截 → 走位），9 下 = 三个循环 ≈ 540 逻辑像素的走位，
# 足够绕开"入口被角色挡住"；还不够就是够不着，放掉这一座换下一座。
ENTRANCE_TAP_LIMIT = 9
# 按下「前往」之后要黑屏加载几秒。这几帧里地图已经关了、入口标签还挂在屏幕上，
# 不停手就会对着加载画面再点两下（实测第二轮多点了 1 下）。
ENTER_WAIT = 3
# 野外战斗场景：点这个点位等于"往左走"（初始在屏幕左缘的箭头标记处，之后角色一路向左）。
WILD_WALK_POINT = (110, 490)
# 往左走最多几下：实测 6~9 下走到左边界，出口圆环亮起来就改点圆环。
WILD_WALK_LIMIT = 14
# 确认类按钮：命中就点，note 跟着具体是哪个框，避免日志里分不清点的是什么
# 确认类按钮按相位分派：同一个绿色「确认」在不同相里语义不同，跨相复用会把
# 「自动战斗」窗口误读成「世界地图：确认前往」（实测 0.936）。
CONFIRMS: dict[str, tuple[tuple[str, str], ...]] = {
    "map": (
        ("worldmap_confirm", "世界地图：确认前往该随机地宫"),
        ("entrance_go", "地宫入口确认框：点「前往」"),
        ("enter_confirm_go", "进本确认框：点「前往」"),
    ),
    "enter": (
        ("enter_confirm_go", "进本确认框：点「前往」"),
        ("auto_confirm", "自动战斗窗口：点「确认」开始挂机"),
    ),
    "battle": (("auto_confirm", "自动战斗窗口：点「确认」开始挂机"),),
    # 点完「大爹地」提示后相已被 ahead 推到 exit，若那一帧点空/框还在，这里把同一颗
    # 绿确认再点掉，别让 `_exit` 对着模态框干等（auto_started 还挂着，stall 也不计数）。
    "exit": (("worldmap_confirm", "离开地牢：确认传送回城"),),
}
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
    # 本轮是否已经选过地宫。选过就不再点小地图，否则传送完一落地又会把地图打开，
    # 变成"开图→选→前往→再开图"的死循环。
    dungeon_picked: bool = False
    # 本轮选中的难度。传送落地后一屏可能有好几座地宫，按它认出该点哪个入口。
    picked_level: int = 0
    # 当前画布比资产空间多出来的宽度。右贴边点位（小地图）要按它平移，
    # 策略拿不到 Frame，只能由执行循环每帧填进来。
    extra_w: int = 0
    # 小地图连点了几次还没开图。到 `MAP_TAP_LIMIT` 就停，别空转。
    map_taps: int = 0
    # 刚点过小地图、还在等开图动画。大于 0 的这几帧不点，否则会把地图又关掉。
    map_wait: int = 0
    # 入口点了几次、上一次点的是哪个点位。点完入口它没在屏幕上挪动、也没弹「前往」，
    # 说明那一下没点到东西（被 HUD 压住、或者入口在画面外），下一步改点地面走过去。
    entrance_taps: int = 0
    last_entrance: tuple[int, int] | None = None
    # 「前往」已经按下、进本还在加载。大于 0 的这几帧只等不点。
    entering: int = 0
    # 已经确认「门消失了」的难度。列表里的地宫会被打穿，但列表本身还挂着，不记住这些
    # 难度就会一遍遍选中同一座死地宫（实测 2026-12-13：连点 26 帧才发现是这个框在挡）。
    dead: tuple[int, ...] = ()
    # 本轮「门消失」撞了几次。连着撞说明列表里没活的了，停下来等人。
    dead_tries: int = 0
    # 刷新入口点了几次、是不是刚点完在等面板。刷新链路只走到"确认框弹出来"为止，
    # 这两个计数器就是防它空转：点不中就停，不要在同一个绿箭头上无限点。
    refresh_taps: int = 0
    refresh_wait: int = 0
    # 神像面板里的「使用」点了几次。上限 1：下一步要么弹确认框、要么真的刷新，
    # 两种都不该点第二次（面板每次都重新可点，会连着烧两次神像次数）。
    refresh_uses: int = 0
    # 野外战斗场景里已经往左走了几步。到 `WILD_WALK_LIMIT` 还没看见出口圆环就停。
    wild_taps: int = 0
    # 设施传送链路：点了几次、是不是刚点完在等界面切换。
    ferry_taps: int = 0
    ferry_wait: int = 0
    # 小地图场景：点了几次小地图、是不是刚点完等本地地图、出口是否已经点过（在走）。
    scene_taps: int = 0
    scene_wait: int = 0
    scene_leaving: bool = False


@dataclass(frozen=True, slots=True)
class Step:
    """执行循环要的一步：做什么、下一步用哪个相、计数器怎么走。"""

    action: Action
    phase: str
    stall: int = 0
    rounds: int = 0
    auto_started: bool = False
    dungeon_picked: bool = False
    picked_level: int = 0
    map_taps: int = 0
    map_wait: int = 0
    entrance_taps: int = 0
    last_entrance: tuple[int, int] | None = None
    entering: int = 0
    dead: tuple[int, ...] = ()
    dead_tries: int = 0
    refresh_taps: int = 0
    refresh_wait: int = 0
    refresh_uses: int = 0
    wild_taps: int = 0
    ferry_taps: int = 0
    ferry_wait: int = 0
    scene_taps: int = 0
    scene_wait: int = 0
    scene_leaving: bool = False


@dataclass(frozen=True, slots=True)
class Transition:
    """相转移规则：`need` 里任一命中即转，`block` 里任一命中就不转。"""

    source: str
    target: str
    need: tuple[str, ...]
    block: tuple[str, ...] = field(default_factory=tuple)


# 只写"看到什么就退回/前进到哪相"。顺序有意义：同源多条规则取第一条命中的。
TRANSITIONS: tuple[Transition, ...] = (
    # 只认刷新面板的标题：刷新入口按钮（右下角）在世界地图上一直可见，拿它当证据
    # 会让"打开地图选地宫"立刻被 refresh 相劫持，然后自动点掉一次刷新机会。
    # 面板标题（南北两座神像）与确认框都算：它们都是模态的，交给 `_refresh` 处理。
    Transition(
        "map",
        "refresh",
        ("refresh_title", "refresh_title_north", "refresh_warning", "refresh_done"),
    ),
    # 大世界随机遭遇模态框：后方的入口标签还看得见，不先转走就会对着一块"玻璃"空点
    Transition("map", "event", ("event_avoid", "event_resist", "event_grumble")),
    # 野外战斗场景：右上角「野外」标签一出现就转走（回避失败/强盗反击都会被拖进来）
    Transition("map", "wild", ("wild_label",)),
    Transition("event", "wild", ("wild_label",)),
    Transition(
        "event",
        "map",
        ("hud",),
        ("event_avoid", "event_fight", "event_resist", "event_grumble", "wild_label"),
    ),
    Transition("wild", "map", ("hud",), ("wild_label",)),
    # 进本后左边出现交叉剑：这是「已经进到地牢里」的证据，不用再找入口
    Transition("map", "enter", ("auto_entry",)),
    # 自动战斗窗口也命中 battle_setup（0.998，匹配的是「自动战斗」标题），
    # 不排除掉就会在窗口还开着的时候跳进 battle 相，然后永远只 wait、点不到确认。
    Transition(
        "enter",
        "battle",
        ("battle_setup", "battle_melee", "battle_ranged"),
        ("auto_confirm",),
    ),
    # 挂机时不一定会经过 battle 相（本机战斗图标还没校），结算得能从 enter 直接接上
    Transition("enter", "settle", ("settlement",)),
    Transition("battle", "settle", ("settlement",)),
    Transition("settle", "exit", ("exit_shortcut",), ("settlement", "world_map")),
    Transition("settle", "map", ("world_map",), ("settlement",)),
    Transition("enter", "map", ("world_map",)),
    Transition("battle", "map", ("world_map",)),
    # 回城后大世界没有「世界地图」标题，只有右上角小地图；地牢里正好反过来
    Transition("exit", "map", ("hud_toggle",), ("exit_shortcut",)),
    Transition("exit", "map", ("world_map",)),
    # 确认框开着时地图还在后面（`world_map` 照样命中），它必须挡住回 map：不然
    # 弹窗一出来就被判成"地图回来了"，转头又去点刷新入口。
    Transition(
        "refresh",
        "map",
        ("world_map",),
        (
            "refresh_button",
            "refresh_title",
            "refresh_title_north",
            "refresh_warning",
            "refresh_done",
        ),
    ),
    # 刷新确认之后要进一次小地图场景再出来，新地宫才会生成（2026-12-15 用户告知 + 真机验证）。
    # 进场景靠设施传送书，`ferry` 相最后一步按下「确定传送吗」，落地就是带「道具：xxx/200」
    # 计数的小地图场景（`scene_counter`，大世界/本地地图上都没有或读不到）。
    Transition("ferry", "scene", ("scene_counter",)),
    # 小地图场景里点完出口会走回大世界：大世界 HUD 上底部背包图标（`bag_button`）重新出现，
    # 场景计数消失。本地地图开着时两者都不满足（计数被盖住、背包图标也认不出），不会误跳。
    Transition("scene", "map", ("bag_button",), ("scene_counter", "wild_label")),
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
    """大世界/世界地图：先关弹窗，再选地宫，最后走进入口。

    顺序不能换：确认框压在列表上，不点掉就点不到行；点行后地图会自己关掉并传送，
    这时候再点小地图又会在新位置打开地图，所以 `dungeon_picked` 一旦置位就不再开图。
    """
    # 随机遭遇框压在一切上面：点地图上什么都进不去，先按事件选选项（见 `_event`）。
    if _event_button(obs) is not None:
        return _event(obs, ctx)
    # 刷新确认框是模态的，而且下一步就是「扣掉一次刷新」：只打开、不确认。这一条必须
    # 排在最前面——框开着的时候点地图上任何东西都被吞掉，点两下还可能点到「确认」上。
    if obs.find("refresh_warning") is not None:
        return _refresh_warning(obs), None
    # 刷新收尾提示也压在列表上。它下一步没有不可逆动作（刷新已经发生过了），所以能点，
    # 但必须认得出来：认不出就会对着提示框后面的列表行连点，一直点到 `pause`。
    if obs.find("refresh_done") is not None:
        return _ack_refresh_done(obs), "ferry"
    # 神像面板同样压在列表上（居中模态面板）：`step` 会先靠 `refresh_title_north` 转相，
    # 但 `decide` 单独调用时也得挡住，否则会对着面板后面的列表行瞎点。
    if _refresh_panel(obs):
        return _use_refresh_panel(obs, ctx), None
    # 「门已经消失了」和「确定要前往」共用同一个绿色「确认」，按钮像素一模一样，
    # 只能靠标题区分——所以这一步必须排在 `_clear_popup` 前面，否则会把「门已消失」
    # 当成「前往」按下去，选择也不作废，下一帧继续点那座死地宫（2026-12-13 实测连撞 3 次）。
    if _door_gone(obs):
        gone = obs.find("worldmap_confirm")
        return _tap(gone.center, "这个地宫的门已经消失了：点掉提示，本轮作废"), None
    popup = _clear_popup(obs, ctx)
    if popup is not None:
        return popup, None
    if ctx.entering:
        # 「前往」按下去之后有 5s 左右的加载黑屏；这几帧只等，别对着加载画面点
        return _wait(700, "「前往」已按下：等进本加载"), None
    if _nothing_left(obs, ctx):
        return _refresh_entry(obs, ctx), None
    if obs.dungeons:
        best = _best_row(obs, ctx)
        skipped = sum(1 for row in obs.dungeons if row.cleared)
        extra = f"（跳过 {skipped} 座已通关）" if skipped else ""
        return (
            _tap(best.center, f"选难度最高的地宫：{best.kind or '?'} {best.level}{extra}"),
            None,
        )
    # 传送落地后地图已关，入口就在附近：先认难度、再靠定位器，两条都读不到就等
    if ctx.dungeon_picked and not _map_open(obs):
        target = _entrance_target(obs, ctx)
        if target is not None:
            return _approach(target, ctx), None
    portal = _first(obs, PORTALS)
    if portal is not None:
        return _tap(portal.center, f"点传送门：{portal.name}"), "enter"
    if not ctx.dungeon_picked and not _map_open(obs):
        # 小地图点位是常量（缩略图钉在右上角），但它只在大世界 HUD 在的时候才是缩略图：
        # 没看见 HUD 就不点，宁可等——这是"没有证据就不点"的唯一例外口径。
        if obs.find("hud") is None:
            return _wait(600, f"没看见大世界 HUD，不开图：{MISSING['map']}"), None
        if ctx.map_wait:
            return _wait(600, "等世界地图打开：缩略图是开关，连点会把它关回去"), None
        if ctx.map_taps >= MAP_TAP_LIMIT:
            # 点了几次都没开图，多半是点位落到别的图标上了：停下来给人看，别再空转
            return Action(
                kind="pause",
                note=f"小地图连点 {ctx.map_taps} 次没打开世界地图：{MISSING['map']}",
            ), None
        return _tap(_minimap(ctx), "打开世界地图：点右上角小地图"), None
    return _wait(600, f"等入口：{MISSING['map']}"), None


def _nothing_left(obs: Observation, ctx: PhaseCtx) -> bool:
    """列表里已经没有能进的地宫了：全带星、或全都撞过「门已消失」、或撞到次数上限。"""
    if ctx.dead_tries >= DEAD_TRIES_LIMIT:
        return True
    return bool(obs.dungeons) and _best_row(obs, ctx) is None


def _refresh_entry(obs: Observation, ctx: PhaseCtx) -> Action:
    """列表没有活口：点刷新入口把确认框叫出来，**只叫出来**。

    刷新次数是不可逆资源（本机 28/28 是实打实的机会），所以这条链路到「确认框弹出来」
    就结束，`_refresh` 在那里 `pause` 留证。这里只做两件事：看见绿箭头就点，看不见就停。

    三条护栏，都是"点不动就别硬点"：
    - 看不见入口（`refresh_button` 没命中）→ `pause`，不猜坐标；
    - 刚点完还在等面板动画（`refresh_wait`）→ `wait`，连点会把面板点掉；
    - 点了 `REFRESH_TAP_LIMIT` 次确认框还不出来 → `pause`，同一个点空转没有意义。
    """
    total = len(obs.dungeons)
    cleared = sum(1 for row in obs.dungeons if row.cleared)
    dead = f"，{len(ctx.dead)} 座撞过「门已消失」" if ctx.dead else ""
    head = f"列表里 {total} 座地宫都没有活口了（{cleared} 座带星{dead}）"
    if ctx.refresh_taps >= REFRESH_TAP_LIMIT:
        return Action(
            kind="pause",
            note=f"{head}：刷新入口点了 {ctx.refresh_taps} 次都没弹出确认框，留给人",
        )
    if ctx.refresh_wait:
        return _wait(700, f"{head}：等刷新面板弹出来")
    button = obs.find("refresh_button")
    if button is None:
        return Action(
            kind="pause",
            note=f"{head}：刷新入口（右下角绿箭头）不在屏幕上，刷新次数不可逆，留给人决定",
        )
    return _tap(button.center, f"{head}：打开刷新确认框（只打开，不确认）")


def _refresh_warning(obs: Observation) -> Action:
    """刷新确认框已经弹出来了：停手。

    走到这一步之后是不可逆的（扣一次刷新），脚本既没有确认按钮的模板，也没有资格替人
    决定刷不刷。`pause` 会连截图一起落盘，`tools.refresh` 从那张截图裁确认按钮、给下一版
    做模板草稿——所以这一步本身就是"采集点"，不是失败。
    """
    return Action(
        kind="pause",
        note="刷新确认框已弹出：不点确认（刷新不可逆），已截图留证，确认键留给人",
    )


def _ack_refresh_done(obs: Observation) -> Action:
    """刷新收尾提示「你感觉脚下的大地在微微震动」：点「确认」关掉。

    这一步**可以**点：刷新在上一帧就已经发生了（次数已经扣掉），这颗「确认」只是关通知，
    没有任何不可逆效果。位置按提示文字锚点推（`DONE_DX/DY`）而不是认绿按钮——同一个绿
    按钮在多个对话框里复用，像素分不开。
    """
    hit = obs.find("refresh_done")
    if hit is None:
        return _wait(600, f"等刷新结果提示：{MISSING['refresh']}")
    return _tap(
        (hit.center[0] + DONE_DX, hit.center[1] + DONE_DY),
        "刷新结果提示：点「确认」关掉（刷新已经发生，这一步不可逆的事已经过去了）",
    )


# 神像面板的两种标题：天之荷鲁斯雕像 / 地之欧巴德斯神像。它们是**居中**面板，
# 压在列表上——看不见它，后面的点击会全落在面板外被吞掉（和 `enter_confirm_go` 同一种坑）。
PANEL_TITLES = ("refresh_title_north", "refresh_title")


def _refresh_panel(obs: Observation) -> bool:
    """神像面板（刷新入口的第二段）是否开着。"""
    return _first(obs, PANEL_TITLES) is not None


def _use_refresh_panel(obs: Observation, ctx: PhaseCtx) -> Action:
    """面板开着：点「使用」，下一步就是刷新确认框。

    这是链路里唯一一处"已知会走向不可逆"的点击，所以只有一道门：**一局只许点一次**。
    `使用` 按下去之后有两种结局——弹确认框（我们停在那儿）或直接刷新（扣一次神像次数，
    本机「剩余 4/5」），两种都不该再点第二次：面板每次都会重新可点，重进面板再点一次
    就是连着烧两次。
    """
    if ctx.refresh_uses >= REFRESH_USE_LIMIT:
        return Action(
            kind="pause",
            note=f"神像面板的「使用」已经点过 {ctx.refresh_uses} 次：不再点第二次，"
            "刷新是否真的发生留给人确认",
        )
    hit = obs.find("refresh_use")
    if hit is None:
        return Action(
            kind="pause",
            note=f"神像面板已打开，但面板里那个「使用」按钮没有可信模板：{MISSING['refresh']}",
        )
    return _tap(hit.center, "神像面板：点「使用」（下一步是刷新确认框，仍然不确认）")


def _best_row(obs: Observation, ctx: PhaseCtx) -> Dungeon | None:
    """列表里还活着的最难那一行；同难度取最靠上的。没有活着的返回 None。

    排除两类：
    - **带星**（`cleared`）：行首那颗金色五角星是「已通关」，这一座的门已经消失，
      传送过去只会弹「这个地宫的门已经消失了」。列表会把打过的继续挂着，所以这一条
      是主判据——不排掉它，每一轮都会去撞那几座死地宫。
    - `ctx.dead`：本轮已经撞过「门已消失」的难度。星标漏识时兜底，别在原地转圈。
    """
    alive = [row for row in obs.dungeons if not row.cleared and row.level not in ctx.dead]
    if not alive:
        return None
    return max(alive, key=lambda row: (row.level, -row.y))


def _minimap(ctx: PhaseCtx) -> tuple[int, int]:
    """小地图缩略图点位：右贴边，按画布余量平移（16:9 时就是 `MINIMAP_POINT`）。"""
    return (MINIMAP_POINT[0] + ctx.extra_w, MINIMAP_POINT[1])


def _entrance_target(obs: Observation, ctx: PhaseCtx) -> Entrance | None:
    """本轮该点哪个入口：先按难度认，认不出再退回定位器。

    一屏同时有好几座地宫（实测 2398 与 231 同屏），点错就白跑一层，所以优先用
    「难度 xxxx」那行文字——它带难度，能对上本轮选中的那座。**只在屏上的候选里挑**：
    标签露在屏幕边缘、入口本体在画面外的那种，点位算出来是负数或压进 HUD，
    先点它只会白点（实测反复点同一点 (627,110) 六次）。

    屏上读到的标签都对不上本轮选中的难度时**不拿别的门顶替**：点别的门会弹
    「这个地宫的门已经消失了」，还把这轮选中的难度记进 `dead`（2026-12-15 真机：
    选 2394 → 点 2399 的门 → 三连撞门消失后 pause）。这时退回模板定位器：它只给
    坐标，不带难度。
    """
    if obs.entrances:
        on_screen = tuple(e for e in obs.entrances if not _off_screen(e.point, ctx))
        found = _match_level(on_screen or obs.entrances, ctx.picked_level)
        if found is not None:
            return found
    hit = _first(obs, LOCATORS)
    if hit is not None:
        return Entrance(point=hit.center, box=hit.box, source=f"template:{hit.name}")
    return None


def _match_level(candidates: tuple[Entrance, ...], wanted: int) -> Entrance | None:
    """挑本轮选中的那座入口；认不出返回 None。

    先精确匹配。屏幕上的难度标签常被角色/血条压掉一位，OCR 读出「难度 94」而列表里
    是 943——数字截断按**前缀**认（94 是 943 的前缀）。没选过（`wanted=0`）取最高。
    """
    if wanted <= 0:
        return max(candidates, key=lambda e: e.level)
    exact = [e for e in candidates if e.level == wanted]
    if exact:
        return exact[0]
    text = str(wanted)
    cut = [e for e in candidates if len(str(e.level)) >= 2 and text.startswith(str(e.level))]
    if cut:
        return max(cut, key=lambda e: e.level)
    return None


def _approach(target: Entrance, ctx: PhaseCtx) -> Action:
    """走向入口：三段试探，一次一帧。

    第 1 下点入口中心——真机上点远处入口也会直接弹「前往」，不用走到旁边。
    点不中通常只有两个原因，对应第 2、3 下：

    1. **角色正站在入口上**（传送落地十有八九就在门上），精灵下半截被角色挡住。
       改点入口**上半截**（`ENTRANCE_LIFT`），那里一定还是建筑本体。
    2. **入口压在 HUD 底下或贴着屏幕边**。点地面走开一大步（`WALK_STEP`），镜头跟着
       挪，入口就从边角进到画面里。

    三段循环，`ENTRANCE_TAP_LIMIT` 次还进不去就 `pause` 留证：点位可能是别的建筑
    （实测把「监狱大门」当成了入口），继续点只会越走越远。
    """
    point = target.point
    if ctx.entrance_taps >= ENTRANCE_TAP_LIMIT:
        # 点了这么多次都没弹出「前往」，多半是入口精灵被右侧 HUD/屏幕边缘挡住，
        # 再点只是空转。这一座先放弃：重开世界地图换下一座（`_pick_state` 会把它
        # 记进 `dead`）。比起 `pause` 等人，这样整轮还能自己往下走。
        return _tap(
            _minimap(ctx),
            f"点了 {ctx.entrance_taps} 次都没进本（难度 {target.level}）："
            "这一座先放弃，重开地图选下一座",
        )
    level = f"难度 {target.level}" if target.level else target.source
    if _off_screen(point, ctx):
        # 点位落在可点区域外（露出半个标签、入口本体在画面外）：先把镜头挪过去
        return _tap(_walk_point(point, ctx), f"点地面靠近屏幕外的地宫入口（{level}）")
    if not _snapped(target) and ctx.entrance_taps < BLIND_WALKS:
        # 点位还只是「标签推算值」：入口精灵没被认出来，多半压在右侧图标列底下、或者
        # 本体在画面外。这时候点下去是赌——推算点可能正好落在快捷图标上，一点就开
        # 面板、把后面所有点击吃掉（实测）。先走几步，让镜头把精灵挪进画面，下一帧
        # 吸附到精灵上再点。
        return _tap(_walk_point(point, ctx), f"点地面挪开镜头，把地宫入口（{level}）挪出来")
    attempt = ctx.entrance_taps % 3
    if attempt == 1:
        return _tap(_lift(point, ctx), f"点地宫入口上半截（{level}）：下半截被角色挡住了")
    if attempt == 2:
        return _tap(_walk_point(point, ctx), f"点地面走向地宫入口（{level}）")
    return _tap(point, f"点地宫入口（{level}）")


def _snapped(target: Entrance) -> bool:
    """这个点位是不是「入口精灵本体」，还是按标签偏移推算出来的猜值。"""
    return target.source.startswith("template:")


def _off_screen(point: tuple[int, int], ctx: PhaseCtx) -> bool:
    """点位是否落在可点区域外（顶部状态条、左右边缘之外）。"""
    width = LOGICAL_W + max(0, ctx.extra_w)
    return not (
        MARGIN <= point[0] <= width - MARGIN and MARGIN_TOP <= point[1] <= LOGICAL_H - MARGIN
    )


def _lift(point: tuple[int, int], ctx: PhaseCtx) -> tuple[int, int]:
    """入口上半截：角色站在入口上时，中心点正好点在角色身上。"""
    return _on_screen((point[0], point[1] - ENTRANCE_LIFT), ctx)


def _walk_point(point: tuple[int, int], ctx: PhaseCtx) -> tuple[int, int]:
    """入口旁边那块空地：从入口朝屏幕中心退一个固定步长 `WALK_STEP`。

    步长必须是固定距离、不能按比例：传送落地常常**正站在入口上**，这时入口就在屏幕
    中心附近，按比例退只有几十像素，走不开——而角色压在入口上恰恰是点不中的原因
    （精灵被角色挡住）。走开一步，入口才露出来、才点得到。

    落点还要压回右侧 HUD 左边：入口贴右边时按"朝屏幕中心退 180"算出来的点会落进
    装备/道具那一列，一点就开面板（`HUD_LEFT`）。
    """
    cx = (LOGICAL_W + max(0, ctx.extra_w)) // 2
    cy = LOGICAL_H // 2
    dx, dy = cx - point[0], cy - point[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1:
        walk = (point[0], point[1] + WALK_STEP)
    else:
        walk = (
            round(point[0] + dx / length * WALK_STEP),
            round(point[1] + dy / length * WALK_STEP),
        )
    return _on_screen((min(walk[0], HUD_LEFT + max(0, ctx.extra_w)), walk[1]), ctx)


def _on_screen(point: tuple[int, int], ctx: PhaseCtx) -> tuple[int, int]:
    """把点位收敛进可点区域：贴边会点到顶部状态条或 HUD。"""
    width = LOGICAL_W + max(0, ctx.extra_w)
    return (
        max(MARGIN, min(point[0], width - MARGIN)),
        max(MARGIN_TOP, min(point[1], LOGICAL_H - MARGIN)),
    )


def _distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _map_open(obs: Observation) -> bool:
    """世界地图是否已经打开。

    用右下角刷新入口而不是「世界地图」标题：标题在确认框弹出时会被压到 0.879（阈值
    0.91），刷新入口同一帧还有 0.925，而且大世界帧只有 0.31，隔着 0.6 的分差。
    """
    return obs.find("refresh_button") is not None or obs.flags.get("world_map_open", False)


def _clear_popup(obs: Observation, ctx: PhaseCtx) -> Action | None:
    """结算弹窗与确认框：命中就点掉，一个都没有返回 None。"""
    if obs.find("settlement") is not None:
        return _tap(_settle_point(obs, ctx), "地图上出现结算弹窗：先关掉")
    confirmed = _confirmed(obs)
    if confirmed is not None:
        hit, note = confirmed
        return _tap(hit.center, note)
    return None


def _settle_point(obs: Observation, ctx: PhaseCtx) -> tuple[int, int]:
    """结算面板「点击继续」的点位：标题锚点 + 固定偏移；标题没命中才退回校准点。"""
    hit = obs.find("settlement")
    if hit is None:
        return ctx.settle_point
    return (hit.center[0] + SETTLE_DX, hit.center[1] + SETTLE_DY)


def _confirmed(obs: Observation) -> tuple[object, str] | None:
    """按当前相位找确认类按钮，返回 (命中, 说明)；都没命中返回 None。"""
    for name, note in CONFIRMS.get(obs.phase, ()):
        hit = obs.find(name)
        if hit is not None:
            return hit, note
    return None


# 两种弹窗共用一个绿色「确认」按钮，只能靠标题认：一个是「…前往…」，一个是「…消失」。
GONE_MARK = "消失"
# 挂机途中弹的「自动战斗」提示正文两种：
#   「当前地图出现大爹地，自动战斗结束」——挂机被强制终止，重开还弹，只能人工长按攻击击杀；
#   「自动战斗意外终止了，是否继续」——点「确认」接着挂机即可（点取消会真的停掉）。
STOP_MARK = "大爹地"
RESUME_MARK = "意外终止"


def _dialog_text(obs: Observation) -> str:
    """确认框标题/正文的纯文本。`Vision` 只在框出现时才读这一行（见 `vision.CONFIRM_BOX`）。"""
    return re.sub(r"\s+", "", "".join(word.text for word in obs.words))


def _auto_stopped_action(confirmed: bool) -> Action:
    """挂机中又弹出自动战斗框：正常挂机不会出现，只能人工确认/击杀后继续。

    正文读到「大爹地」是最常见的原因（游戏强制终止挂机，重开还会弹同一框）。
    读不清也要停：点掉确认就再也分不清"还在挂机"和"挂机已经停了"，干等是死路。
    """
    if confirmed:
        return Action(
            kind="pause",
            note=(
                "大爹地出现、自动战斗结束：需人工长按攻击击杀大爹地，"
                "打完用 --phase enter --started 续跑（挂机中断处）"
            ),
        )
    return Action(
        kind="pause",
        note=(
            "挂机中又弹出自动战斗框（正文没读清，疑似大爹地）："
            "人工确认后以 --phase enter --started 续跑（挂机中断处）"
        ),
    )


def _auto_dialog(obs: Observation, hit: Hit) -> Action:
    """挂机中弹出的 `auto_confirm` 框：按正文决定继续挂机还是停下来交给人。

    - 「意外终止了，是否继续」→ 点确认继续挂机（游戏偶尔自己中断，点取消才真停）；
    - 「大爹地出现，自动战斗结束」→ 人工长按攻击击杀（选项里关掉「地图出现大爹地时终止」
      可避免，2026-12-15 用户已关，这里只作兜底）；
    - 读不清 → 停：点掉确认后"还在挂机"和"挂机已停"在画面上分不出来，干等是死路。
    """
    text = _dialog_text(obs)
    if RESUME_MARK in text:
        return _tap(hit.center, "自动战斗意外终止：点「确认」继续挂机")
    return _auto_stopped_action(STOP_MARK in text)


def _auto_stopped(obs: Observation) -> bool:
    """`auto_confirm` 弹窗正文是不是「当前地图出现大爹地，自动战斗结束」。"""
    return STOP_MARK in _dialog_text(obs)


def _door_gone(obs: Observation) -> bool:
    """这个绿确认框是「这个地宫的门已经消失了」吗？

    只有标题里出现「消失」才算。读不到标题时一律当「前往」处理：把「前往」误判成
    「门已消失」会作废本轮选择、白开一次图；反过来只是多点一次入口，代价小得多。
    """
    return obs.find("worldmap_confirm") is not None and GONE_MARK in _dialog_text(obs)


def _enter(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """进本路程：确认框先点掉（进本「前往」/ 自动战斗「确认」）；NPC 挡路就走开。

    确认框都关掉后，还在城里没进本、或进了本还没开自动，就看左侧入口按一次。
    `ctx.auto_started` 一旦置位就不再碰入口——挂机中那一下是停止，不是重启。
    """
    # 结算面板先让位：同一帧交叉剑仍在（0.93），抢在它前面点会重新开自动战斗，
    # 把结算盖掉。相转移会由 `enter → settle` 接手。
    if obs.find("settlement") is not None:
        return _wait(600, "结算面板已出：让 settle 相接手"), None
    confirmed = _confirmed(obs)
    if confirmed is not None:
        hit, note = confirmed
        if hit.name == "auto_confirm" and ctx.auto_started:
            return _auto_dialog(obs, hit), None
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
        if hit.name == "auto_confirm" and ctx.auto_started:
            return _auto_dialog(obs, hit), None
        return _tap(hit.center, note), None
    if _first(obs, BATTLE_RUNNING) is not None:
        return _wait(800, "战斗进行中"), None
    return _wait(500, f"等战斗开始：{MISSING['battle']}"), None


def _settle(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    if obs.find("settlement") is not None:
        return _tap(_settle_point(obs, ctx), "关闭本轮结算"), "exit"
    if obs.find("scene_completion_star"):
        return _wait(600, "结算动画播放中"), None
    return _wait(500, "等结算面板"), None


def _exit(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    # 「离开塔后，塔将关闭再也无法进入」这个确认框先点掉，否则离开键按了也白按
    confirmed = _confirmed(obs)
    if confirmed is not None:
        hit, note = confirmed
        return _tap(hit.center, note), None
    shortcut = obs.find("exit_shortcut")
    if shortcut is not None:
        return _tap(shortcut.center, "按离开键"), None
    partial = obs.find("exit_down_partial")
    if partial is not None:
        return _tap(partial.center, "离开键只露下半：按锚点"), None
    # 传送动画里离开键会消失；这时候按校准点会点到别的地方，宁可等它回来
    return _wait(600, "等离开键出现（或在传送动画中）"), None


def _refresh(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """刷新相：把确认框叫出来，**不确认**；确认框过掉之后收尾。

    1. 确认框已弹出 → `pause`（链路终点，留证 + 采集）；
    2. 刷新收尾提示（「你感觉脚下的大地在微微震动」）→ 点「确认」关掉，地图重生成；
    3. 刷新面板/雕像界面开着（`refresh_title`）→ 点面板里的「使用」；
    4. 都没有 → 点刷新入口。
    """
    if obs.find("refresh_warning") is not None:
        return _refresh_warning(obs), None
    # 收尾提示：不可逆的那一步已经过去了（次数已经扣掉），这颗「确认」只是关通知。
    # 关掉之后刷新还没真正生效——要进一次小地图场景再出来，交给 `ferry` 相。
    if obs.find("refresh_done") is not None:
        return _ack_refresh_done(obs), "ferry"
    if ctx.refresh_wait:
        return _wait(700, "等刷新确认框弹出来"), None
    if _refresh_panel(obs):
        return _use_refresh_panel(obs, ctx), None
    button = obs.find("refresh_button")
    if button is not None and ctx.refresh_taps < REFRESH_TAP_LIMIT:
        return _tap(button.center, "使用地宫刷新：打开确认框（只打开，不确认）"), None
    return _wait(600, f"等刷新面板：{MISSING['refresh']}"), None


def _event_button(obs: Observation):
    """随机遭遇框上的可点按钮：(命中, 说明)；从上到下按处理优先级。"""
    for name, note in (
        ("event_avoid", "大世界随机遭遇（魔物）：点「回避」"),
        ("event_resist", "大世界随机遭遇（强盗）：点「奋起反抗」"),
        ("event_grumble", "强盗事件：点「可恶……」，被拉进野外战斗场景"),
    ):
        hit = obs.find(name)
        if hit is not None:
            return hit, note
    return None


def _event(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """大世界随机遭遇模态框：魔物选「回避」、强盗选「奋起反抗」→「可恶……」；未知就等。"""
    found = _event_button(obs)
    if found is None:
        return _wait(600, "等遭遇框退场"), None
    hit, note = found
    return _tap(hit.center, note), None


def _wild(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """野外战斗场景：往左走，走到边界出口圆环亮起来就点它回大世界。

    没有「野外」标签（空帧 / 切场景黑屏 / 已经退回大世界）就只等：没有场景证据不点。
    """
    if obs.find("wild_label") is None:
        return _wait(500, "等野外战斗场景就绪或退场"), None
    exit_hit = obs.find("wild_exit")
    if exit_hit is not None:
        return _tap(exit_hit.center, "野外战斗场景：点出口圆环离开"), None
    if ctx.wild_taps >= WILD_WALK_LIMIT:
        return Action(
            kind="pause",
            note=f"野外战斗场景往左走了 {ctx.wild_taps} 步还没看见出口圆环：{MISSING['wild']}",
        ), None
    return _tap(WILD_WALK_POINT, "野外战斗场景：往左走找出口"), None


def _ferry(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """设施传送链路：关图 → 背包 → 设施传送书 → 阅读 → 家园 → 确认传送。

    刷新确认之后必须进一次小地图场景再出来，新地宫才会生成（刷新完直接重开世界地图
    列表仍是旧图，2026-12-15 真机验证）。这条链路就是"进场景"的那一段：从大世界/
    世界地图出发，用设施传送书传到家园（小地图场景），下一相 `scene` 再点出口出来。

    顺序从模态到外层：确认框 → 设施列表（家园）→ 详情（阅读）→ 背包格子 → 背包已开
    （等格子）→ 世界地图（先关掉）→ 大世界 HUD（点底部背包图标）。每点一下由
    `ferry_wait` 冷却一帧，避免连点把背包/地图开关又点回去。
    """
    # 续跑兜底：重启脚本时可能还停在刷新警告框或「震动」提示上
    if obs.find("refresh_warning") is not None:
        return _refresh_warning(obs), None
    if obs.find("refresh_done") is not None:
        return _ack_refresh_done(obs), None
    if ctx.ferry_taps >= FERRY_TAP_LIMIT:
        return Action(
            kind="pause",
            note=f"设施传送链路点了 {ctx.ferry_taps} 次还没进小地图场景：{MISSING['ferry']}",
        ), None
    if ctx.ferry_wait:
        return _wait(600, "设施传送：等界面切换"), None
    # 「确定传送吗？」：模板是标题文字，按钮按锚点偏移推（见 TRANSFER_DX/DY）
    transfer = obs.find("facility_transfer_confirm")
    if transfer is not None:
        point = (transfer.center[0] + TRANSFER_DX, transfer.center[1] + TRANSFER_DY)
        return _tap(point, "确定传送吗：点「确认」传给家园"), None
    home = obs.find("facility_home")
    if home is not None:
        return _tap(home.center, "选择返回的设施：点「家园」"), None
    read = obs.find("facility_read")
    if read is not None:
        return _tap(read.center, "设施传送书详情：点「阅读」"), None
    book = obs.find("facility_book")
    if book is not None:
        return _tap(book.center, "背包：点「设施传送书」"), None
    if obs.find("inventory_close") is not None:
        return _wait(500, "背包已打开：等「设施传送书」格子出现"), None
    if _map_open(obs) or obs.find("world_map") is not None:
        close = obs.find("worldmap_close")
        if close is None:
            return _wait(500, f"世界地图开着但找不到关闭按钮：{MISSING['ferry']}"), None
        return _tap(close.center, "关闭世界地图：准备开背包用设施传送书"), None
    bag = obs.find("bag_button")
    if bag is not None:
        return _tap(bag.center, "打开背包：点底部背包图标"), None
    return _wait(500, f"等设施传送链路：{MISSING['ferry']}"), None


def _scene(obs: Observation, ctx: PhaseCtx) -> tuple[Action, str | None]:
    """小地图场景（家园）：打开本地地图，点出口回大世界。

    家园场景的 HUD/小地图和大世界几乎一样，只有顶部「道具：xxx/200」计数
    （`scene_counter`）分得开；本地地图一开就盖住计数，但出口标记 `home_local_exit`
    就在地图上。三件按顺序做：已点过出口就等角色走回大世界；本地地图开着就点出口；
    否则点右上角小地图把本地地图打开（开关，带 `SCENE_WAIT` 冷却）。
    """
    if ctx.scene_leaving:
        return _wait(700, "已点本地地图出口：等角色走到门口回大世界"), None
    exit_hit = obs.find("home_local_exit")
    if exit_hit is not None:
        return _tap(exit_hit.center, "本地地图：点出口传送阵回大世界"), None
    if obs.find("scene_counter") is None:
        return _wait(500, "等小地图场景就绪或退场"), None
    if ctx.scene_wait:
        return _wait(600, "等本地地图打开：小地图是开关，连点会把它关回去"), None
    if ctx.scene_taps >= SCENE_TAP_LIMIT:
        return Action(
            kind="pause",
            note=f"小地图场景点了 {ctx.scene_taps} 次小地图都没打开本地地图：{MISSING['scene']}",
        ), None
    return _tap(_minimap(ctx), "小地图场景：点右上角小地图打开本地地图"), None


HANDLERS = {
    "map": _map,
    "enter": _enter,
    "battle": _battle,
    "settle": _settle,
    "exit": _exit,
    "refresh": _refresh,
    "ferry": _ferry,
    "scene": _scene,
    "event": _event,
    "wild": _wild,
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
    """挂机中：自动已经开好，人还在地牢里。

    这个状态下长时间画面不变是正常的（一场架 1~2 分钟），撑不住的是重开一局/换图那种卡死。

    「还在地牢里」有两条证据，取或：左侧交叉剑入口（`auto_entry`）与楼梯/离开键
    （`exit_shortcut`）。**必须两条**：交叉剑在「已开自动」时会变金色，分数从 0.945
    掉到 0.795（阈值 0.9），单靠它会在挂机中漏帧——2026-12-14 真机第二轮就因此
    被判「12 帧没进展」而 `pause`。楼梯键只在本来里出现，且稳定 0.937。
    """
    if not ctx.auto_started:
        return False
    return obs.find("auto_entry") is not None or obs.find("exit_shortcut") is not None


def _guard(ctx: PhaseCtx, *, idling: bool = False) -> Action | None:
    """相内兜底：未知相、轮数到顶、卡住太久，都不许继续点。"""
    if ctx.phase not in HANDLERS:
        return Action(kind="pause", note=f"未知阶段：{ctx.phase}")
    if ctx.max_rounds and ctx.rounds >= ctx.max_rounds:
        return Action(kind="abort", note=f"已完成 {ctx.rounds} 轮")
    limit = ctx.stall_limit
    if ctx.phase == "ferry":
        limit = max(limit, FERRY_STALL_LIMIT)
    elif ctx.phase == "scene":
        limit = max(limit, SCENE_STALL_LIMIT)
    if not idling and ctx.stall >= limit:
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
    picked, level, dead, dead_tries = _pick_state(obs, ctx, action, target)
    taps, last = _entrance_state(obs, ctx, action, target)
    refresh_taps, refresh_wait, refresh_uses = _refresh_state(obs, ctx, action, target)
    ferry_taps, ferry_wait = _ferry_state(ctx, action, target)
    scene_taps, scene_wait, scene_leaving = _scene_state(obs, ctx, action, target)
    return Step(
        action=action,
        phase=target,
        stall=ctx.stall + 1 if stalled else 0,
        rounds=rounds,
        auto_started=_auto_flag(obs, ctx, action, target),
        dungeon_picked=picked,
        picked_level=level,
        map_taps=_map_tap_state(obs, ctx, action, target),
        map_wait=_opening_state(obs, ctx, action, target),
        entrance_taps=taps,
        last_entrance=last,
        entering=_entering_state(obs, ctx, action, target),
        dead=dead,
        dead_tries=dead_tries,
        refresh_taps=refresh_taps,
        refresh_wait=refresh_wait,
        refresh_uses=refresh_uses,
        wild_taps=_wild_state(obs, ctx, action, target),
        ferry_taps=ferry_taps,
        ferry_wait=ferry_wait,
        scene_taps=scene_taps,
        scene_wait=scene_wait,
        scene_leaving=scene_leaving,
    )


def _entering_state(obs: Observation, ctx: PhaseCtx, action: Action, target: str) -> int:
    """维护「前往已按、正在进本」。

    置位只认「按下的就是前往键」：`entrance_go` / `enter_confirm_go` 命中、或者世界地图
    上那个「确定要前往该随机地宫吗？」的确认（同一个模板但**不是**「门已消失」那个框），
    并且这一帧点的正是它。之后每帧递减，进到 `enter` 相自然归零。

    世界地图那一下也要算：按下之后地图立刻关掉、传送动画约 1s，这几帧里小地图还在
    （相还是 map），不停手就会又去开一次图。
    """
    if target != "map" or ctx.phase != "map":
        return 0
    if action.kind == "tap":
        for name in ("entrance_go", "enter_confirm_go"):
            hit = obs.find(name)
            if hit is not None and action.point == hit.center:
                return ENTER_WAIT
        confirm = obs.find("worldmap_confirm")
        if confirm is not None and action.point == confirm.center and not _door_gone(obs):
            return ENTER_WAIT
    return max(0, ctx.entering - 1)


def _pick_state(
    obs: Observation, ctx: PhaseCtx, action: Action, target: str
) -> tuple[bool, int, tuple[int, ...], int]:
    """维护「本轮已选地宫」「它的难度」「哪些难度的门已经消失」。

    置位只认「点中了列表里那一行」：这一帧真有列表、并且点的就是最高难度行的中心。
    进本（`enter`）清掉——这一轮的任务已经交出去了，下一轮重新选。
    回城（`exit → map`）也清：不清的话人已经站在大世界里，`_map` 仍以为"刚选完还在
    传送落地"，于是一直等入口、永远不开下一次世界地图（2026-12-14 真机：离开森林
    回城后卡在「等入口」）。
    点掉的是**「门已消失」那个框**才作废并记进 `dead`；点的是「确定要前往」时选择必须
    留着，否则传送落地后 `_map` 会以"本轮没选过"重开地图，变成连传三座地宫。
    """
    if target == "enter":
        return False, 0, ctx.dead, 0
    if ctx.phase == "exit" and target == "map":
        return False, 0, ctx.dead, 0
    # 刷新后传送书进出小地图场景：旧列表已作废，`dead` / 本轮选择全部清零，
    # 出来后按新列表重新选。
    if target in ("ferry", "scene") or ctx.phase in ("ferry", "scene"):
        return False, 0, (), 0
    # 入口点了 `ENTRANCE_TAP_LIMIT` 次还没进去：这一座就当它够不着（入口被 HUD 压住、
    # 或贴到屏幕边缘），记进 `dead` 并放掉本轮，下一步 `_map` 会重开地图选下一座。
    if ctx.dungeon_picked and ctx.entrance_taps >= ENTRANCE_TAP_LIMIT:
        dead = ctx.dead if ctx.picked_level in ctx.dead else (*ctx.dead, ctx.picked_level)
        return False, 0, dead, ctx.dead_tries
    if action.kind == "tap" and _door_gone(obs):
        gone = obs.find("worldmap_confirm")
        if ctx.dungeon_picked and action.point == gone.center:
            dead = ctx.dead if ctx.picked_level in ctx.dead else (*ctx.dead, ctx.picked_level)
            return False, 0, dead, ctx.dead_tries + 1
    if action.kind == "tap" and obs.dungeons:
        best = _best_row(obs, ctx)
        if best is not None and action.point == best.center:
            return True, best.level, ctx.dead, ctx.dead_tries
    return ctx.dungeon_picked, ctx.picked_level, ctx.dead, ctx.dead_tries


def _map_tap_state(obs: Observation, ctx: PhaseCtx, action: Action, target: str) -> int:
    """维护「小地图连点了几次」。开图成功、选完地宫、换相都清零。"""
    if _map_open(obs) or ctx.dungeon_picked or target != "map":
        return 0
    if action.kind == "tap" and action.point == _minimap(ctx):
        return ctx.map_taps + 1
    return ctx.map_taps


def _opening_state(obs: Observation, ctx: PhaseCtx, action: Action, target: str) -> int:
    """维护「刚点过小地图、正在等它打开」。

    开图有约 1.5s 动画，这期间 `_map_open` 仍然是 False；不设冷却就会连点，
    而缩略图是开关——第二下正好把刚打开的地图关掉（实测连点 3 次、白烧 10s）。
    """
    if _map_open(obs) or target != "map":
        return 0
    if action.kind == "tap" and action.point == _minimap(ctx):
        return MAP_WAIT
    return max(0, ctx.map_wait - 1)


def _entrance_state(
    obs: Observation, ctx: PhaseCtx, action: Action, target: str
) -> tuple[int, tuple[int, int] | None]:
    """维护「入口试了几次、入口上一帧在屏幕哪个位置」。

    点入口、点上半截、点地面走过去都算一次尝试——只数其中一种，"一直点地面"会无限
    循环；而"点在入口上"这一类又数不到走位那一步，计数会卡住。弹出「前往」、放掉本轮、
    离开 map 相都清零。

    **不按"入口挪动了"清零**：OCR 逐帧会在同一座入口的两个位置之间跳（实测 1008 与 827
    交替），那不是走动，照它清零就永远停在第 1、2 下。镜头真挪了也没关系——`_approach`
    每三下本来就回到"点中心"，用的还是这一帧新读到的点位。
    """
    if target != "map" or ctx.phase != "map":
        return 0, None
    if not ctx.dungeon_picked:
        return 0, None
    if obs.find("enter_confirm_go") is not None or obs.find("entrance_go") is not None:
        return 0, None
    found = _entrance_target(obs, ctx)
    if found is None:
        return ctx.entrance_taps, ctx.last_entrance

    if action.kind != "tap" or action.point is None:
        return ctx.entrance_taps, found.point
    # 走位点也算一次：只数"点在入口上"的话，走到第 3 步就再也数不动，`taps % 3` 永远
    # 停在"走位"，会一直点同一块地面（实测 2026-12-14：同一点地面连点 4 次没进本）。
    walking = action.point == _walk_point(found.point, ctx)
    if not walking and _distance(action.point, found.point) > PROBE_RADIUS:
        return ctx.entrance_taps, found.point
    return ctx.entrance_taps + 1, found.point


def _refresh_state(
    obs: Observation, ctx: PhaseCtx, action: Action, target: str
) -> tuple[int, int, int]:
    """维护「刷新入口点了几次、是不是刚点完在等面板、面板里的『使用』点了几次」。

    只认点中 `refresh_button` / `refresh_use` 的那一下。四个清零条件：确认框或收尾提示
    出现（这一轮到位了）、确认框过掉之后、列表里又有了能进的地宫、离开 map/refresh 两相。
    `refresh_uses` 不清零也没关系：它被 `REFRESH_USE_LIMIT` 挡着，重进面板也不会再点。
    """
    uses = ctx.refresh_uses
    if target not in ("map", "refresh"):
        # 「使用」次数跨相保留：传送书往返之后仍记着本进程已经烧过一次，
        # 刷新次数是不可逆资源，不能因为换了相就忘掉。
        return 0, 0, uses
    used = obs.find("refresh_use")
    if action.kind == "tap" and used is not None and action.point == used.center:
        uses += 1
    # 确认框（终点）和收尾提示（已经刷新完）都算「入口这一轮用完了」：
    # 不清零的话，刷新出的新列表要是又没活口，`REFRESH_TAP_LIMIT` 会立刻把入口锁死。
    if obs.find("refresh_warning") is not None or obs.find("refresh_done") is not None:
        return 0, 0, uses
    if _best_row(obs, ctx) is not None:
        return 0, 0, uses
    button = obs.find("refresh_button")
    if action.kind == "tap" and button is not None and action.point == button.center:
        return ctx.refresh_taps + 1, REFRESH_WAIT, uses
    return ctx.refresh_taps, max(0, ctx.refresh_wait - 1), uses


def _wild_state(obs: Observation, ctx: PhaseCtx, action: Action, target: str) -> int:
    """野外战斗场景里"往左走"点了几次：只在 wild 相、点的是 `WILD_WALK_POINT` 时累加。"""
    if target != "wild":
        return 0
    if action.kind == "tap" and action.point == WILD_WALK_POINT:
        return ctx.wild_taps + 1
    return ctx.wild_taps


def _ferry_state(ctx: PhaseCtx, action: Action, target: str) -> tuple[int, int]:
    """维护设施传送链路的点按计数与冷却：点一下记一次并冷却 `FERRY_WAIT` 帧。"""
    if target != "ferry":
        return 0, 0
    if action.kind == "tap":
        return ctx.ferry_taps + 1, FERRY_WAIT
    return ctx.ferry_taps, max(0, ctx.ferry_wait - 1)


def _scene_state(
    obs: Observation, ctx: PhaseCtx, action: Action, target: str
) -> tuple[int, int, bool]:
    """维护小地图场景的开关冷却与「出口已点」锁。

    点小地图 → 冷却 `SCENE_WAIT` 帧（开关，连点会关回去）；本地地图开着 → 计数清零；
    点中出口 `home_local_exit` → 置 `scene_leaving`，之后只等到大世界的转移信号。
    """
    if target != "scene":
        return 0, 0, False
    local = obs.find("home_local_exit")
    leaving = ctx.scene_leaving
    if action.kind == "tap" and local is not None and action.point == local.center:
        return 0, 0, True
    if local is not None:
        return 0, 0, leaving
    if action.kind == "tap" and action.point == _minimap(ctx):
        return ctx.scene_taps + 1, SCENE_WAIT, leaving
    return ctx.scene_taps, max(0, ctx.scene_wait - 1), leaving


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
