# 状态机设计

本文只讲 `elona/policy.py` 的状态机：有哪些相、怎么转移、每相看什么做什么、计数器怎么维护、失败怎么停。分层约束、坐标契约、感知与模板细节见 `docs/design/architecture.md`。

## 设计原则

- **纯函数**：`decide(obs, ctx) -> Action` 不碰 ADB、不读写文件、不持有跨帧可变状态；所有跨帧状态都在 `PhaseCtx` 里，由执行循环回填。
- **证据先于动作**：每个点击分支都对应一个当帧命中的模板或读到的文字。看不到证据就 `wait`；猜坐标有损失的（刷新确认、入口够不着、场景卡住）一律 `pause` 留证。
- **模板分权**：无掩膜模板负责"现在是什么相/该点哪个确认"，掩膜模板只允许当定位器给坐标；判定污染和坐标误差的代价不对等。
- **小分支**：每相处理器最多三条主分支，复杂流程拆成独立相（`ferry` / `scene` 就是这么拆出来的）。
- **不可逆动作不自动**：刷新确认框只弹出、不确认（`REFRESH_USE_LIMIT=1` 管住「使用」只点一次），确认键留给人。

## 接口与一步的构成

对外三个纯函数（`elona/policy.py`）：

| 函数 | 输入 | 输出 | 职责 |
|---|---|---|---|
| `next_phase(obs, ctx)` | 当前帧 `Observation` + `PhaseCtx` | 相名 | 按 `TRANSITIONS` 顺序取第一条 `source == ctx.phase` 且 `need` 命中、`block` 未命中的规则；都不中留在原相 |
| `decide(obs, ctx)` | 同上 | `Action` | 先过 `_guard`（未知相 / 轮数到顶 / stall 到顶），再调 `HANDLERS[ctx.phase]` 的动作部分；不换相、不动计数 |
| `step(obs, ctx)` | 同上 | `Step` | 先 `next_phase`，再算 `rounds` / `_guard`，调处理器拿 `(action, ahead)`，`target = ahead or phase`，最后算所有计数器 |

`step` 的细节：

1. `phase = next_phase(obs, ctx)`。
2. `rounds += 1` 仅在 `ctx.phase == "exit" and phase == "map"`（完成一轮：离开地牢并回到大世界）。
3. `base = replace(ctx, phase=phase, rounds=rounds, stall=0 if phase != ctx.phase else ctx.stall)`。
4. `_guard(base)` 拦停 → `action = pause/abort`；否则 `action, ahead = HANDLERS[base.phase](obs, base)`。
5. `target = ahead or base.phase`，`ahead` 是处理器直接指定的下一相（不进 `TRANSITIONS` 表）：
   - `_settle` 点结算后 `ahead="exit"`；
   - `_map` 点传送门后 `ahead="enter"`；
   - `_map` / `_refresh` 在 `refresh_done` 上点掉收尾提示后 `ahead="ferry"`。
6. `stall`：仅当 `action.kind == "wait"`、`target == ctx.phase` 且不是合法等待时 `+1`，否则清零。两种合法等待豁免：
   - 战斗图标亮着（`battle_melee` / `battle_ranged`）；
   - `_idling(obs, base)`：本轮已开挂机（`auto_started`）且还在本里（`auto_entry` **或** `exit_shortcut` 任一命中）。
7. 调各计数器维护函数（见「计数器维护」），组成 `Step` 返回。

`Runner.run`（`elona/runner.py`）每步：截图 → `Frame.capture(固定视口)` → `Vision.see(phase_hint=ctx.phase, ...)` → `policy.step` → 执行 `Action` → 回填 `Step` 的计数器。三种 `Action`：

- `tap`：逻辑坐标经 `Frame.to_device` 换成设备像素后 `adb.tap`；`dry_run` 时不发。
- `wait`：睡到 `max(interval_ms, ms)`（扣掉本步耗时）；`pause` / `abort` 立即退出循环。
- `pause` 留证：`runs/evidence/<时间戳>-<停因>/screen.png` + `state.json`（含全部计数器、flags、hits、words、dungeons、entrances、action）。`done` / `limit` 正常结束不留证。

## 数据契约

`PhaseCtx` 与 `Step` 的字段相同（`Step` 是下一帧的 `PhaseCtx` 来源），按用途分组：

| 组 | 字段 | 含义 |
|---|---|---|
| 运行 | `phase`, `stall`, `stall_limit`, `rounds`, `max_rounds` | 当前相、连续无进展帧数（默认上限 12）、已完成轮数 |
| 几何/校准 | `extra_w`, `exit_point`, `settle_point` | 画布比 1600 宽出的部分（右贴边点位平移用）；校准兜底点 |
| 本轮选择 | `auto_started`, `dungeon_picked`, `picked_level`, `entering`, `dead`, `dead_tries` | 挂机已开、已选地宫及其难度、进本加载锁、撞过「门已消失」的难度、撞门次数 |
| 世界地图/入口 | `map_taps`, `map_wait`, `entrance_taps`, `last_entrance` | 小地图点击次数与冷却、入口尝试次数与上次点位 |
| 刷新链 | `refresh_taps`, `refresh_wait`, `refresh_uses` | 刷新入口点击次数与冷却、神像「使用」次数（跨相保留） |
| 传送/场景 | `ferry_taps`, `ferry_wait`, `scene_taps`, `scene_wait`, `scene_leaving` | 传送书链路点击与冷却、小地图场景开关点击与冷却、出口已点锁 |
| 野外 | `wild_taps` | 野外战斗场景往左走的次数 |

计数器**全部由 `step` 里的 `_xxx_state` 纯函数根据「这一帧看到了什么 + 做了什么」算出来**，处理器只读不写。

## 模板分权

| 集合 | 内容 | 用途 | 约束 |
|---|---|---|---|
| `EVIDENCE` | 策略读到的全部模板名（无掩膜） | 判定 / 确认 / 定位 | 不许有掩膜；每个名字必须出现在某相的 `PHASES` 采样集中 |
| `LOCATORS` | `entrance_*`、`wild_exit`、`worldmap_close` | 只给"点哪儿" | 允许掩膜；不许出现在 `TRANSITIONS` / `CONFIRMS` / `EVIDENCE` |
| `CONFIRMS` | 按相分派的确认框模板（`map` / `enter` / `battle` / `exit`） | 命中就点 | 必须在该相采样集里；`ferry` 的「确定传送吗」在 `_ferry` 里按锚点单独处理 |
| `TRANSITIONS` | 相转移规则表 | 换相 | `need` / `block` 必须在该相采样集里 |
| `MISSING` | 各相不可自动化的缺口说明 | `wait` / `pause` 的 note | — |
| `PHASES` | 各相采样模板子集（140 条模板全部分配） | `Vision.see` 按相裁剪 | `tests/test_vision.py` 断言不漏不误 |

由 `tests/test_policy.py` 钉住的护栏：`test_transitions_are_observable`、`test_evidence_is_unmasked_and_declared_once`、`test_confirms_are_visible_in_their_phase`、`test_locators_never_make_decisions`。

`Runner` 的 OCR 开关（控制单步耗时）：`read_list` 仅当上一帧 `world_map_open` 或 `refresh_button` 在屏且没有 `worldmap_confirm` 弹框；`read_entrance` 仅当 `dungeon_picked`、`entering == 0` 且不在世界地图上；`also=LOCATORS` 仅当 `dungeon_picked`。`vision` 侧还会在 `map` 相 `worldmap_confirm` 命中时读 `CONFIRM_BOX` 标题（区分「前往」与「门已消失」），在 `enter` / `battle` 相 `auto_confirm` 命中时读 `AUTO_STOP_BOX` 正文（区分「大爹地」与「意外终止」）。

## 相总览

```text
                   ┌──────────────────────────────┐
                   │             map              │◄──────────────┐
                   │ 选地宫 → 找入口 → 进本      │               │
                   └──┬────┬────┬────┬────────────┘               │
        refresh_title │    │    │    │ auto_entry                 │
        warning/done  │    │    │    └──────────► enter           │
                      ▼    │    │                 │  │             │
                  refresh  │    │      settlement │  │ settlement  │
             (确认框暂停)  │    │                 ▼  ▼             │
                      │    │    │               settle ──► exit ───┘ (hud_toggle / world_map)
          refresh_done│    │    │                 ▲           ▲
              (ahead) │    │    │ settlement      │           │ exit_shortcut
                      ▼    │    │                 │           │
                    ferry  │    │              battle ────────┘ (settlement)
               (关图→背包 │    │                 ▲
                →传送书→  │    │ battle_setup    │
                家园→确认)│    │                 │
                      │    │    └────────────────┘（enter→battle）
                scene_counter
                      ▼
                    scene  ──► map（bag_button 回来且 scene_counter 消失）
               (小地图→本地
                地图→出口)

  旁路（任意相附近可能出现，由当前相表决定是否可见）：
    map ⇄ event     随机遭遇框：回避 / 奋起反抗 / 可恶……
    map →  wild     野外战斗场景（event → wild 也可）：往左走 → 出口圆环 → 回 map
```

## 相转移表（`TRANSITIONS`，顺序敏感）

同源多条规则取第一条命中的；`block` 任一命中即否决该条。

| # | from → to | need | block | 说明 |
|---|---|---|---|---|
| 1 | `map → refresh` | `refresh_title`, `refresh_title_north`, `refresh_warning`, `refresh_done` | — | 只认面板/确认框/收尾提示；刷新入口按钮在世界地图上常驻，不能当证据 |
| 2 | `map → event` | `event_avoid`, `event_resist`, `event_grumble` | — | 随机遭遇模态框 |
| 3 | `map → wild` | `wild_label` | — | 脚本中途启动或回避失败已在野外场景 |
| 4 | `event → wild` | `wild_label` | — | 被拖进野外战斗 |
| 5 | `event → map` | `hud` | `event_avoid`, `event_fight`, `event_resist`, `event_grumble`, `wild_label` | 回避/事件结束，模态框退场 |
| 6 | `wild → map` | `hud` | `wild_label` | 点出口后回到大世界 |
| 7 | `map → enter` | `auto_entry` | — | 进本后左侧交叉剑出现 |
| 8 | `enter → battle` | `battle_setup`, `battle_melee`, `battle_ranged` | `auto_confirm` | 自动战斗窗口也命中 `battle_setup`，必须挡住 |
| 9 | `enter → settle` | `settlement` | — | 挂机可能不经过 `battle`，直接出结算 |
| 10 | `battle → settle` | `settlement` | — | — |
| 11 | `settle → exit` | `exit_shortcut` | `settlement`, `world_map` | 结算面板还在就先关结算 |
| 12 | `settle → map` | `world_map` | `settlement` | — |
| 13 | `enter → map` | `world_map` | — | 结算后没进 exit 直接被拉回图 |
| 14 | `battle → map` | `world_map` | — | 同上 |
| 15 | `exit → map` | `hud_toggle` | `exit_shortcut` | 回城后大世界没有世界地图标题，但有 `hud_toggle` |
| 16 | `exit → map` | `world_map` | — | 兜底 |
| 17 | `refresh → map` | `world_map` | `refresh_button`, `refresh_title`, `refresh_title_north`, `refresh_warning`, `refresh_done` | 面板/确认框压在世界上，`world_map` 仍会命中，必须挡住；若已点掉收尾提示，第 3、6 步的 `ahead="ferry"` 会先接管 |
| 18 | `ferry → scene` | `scene_counter` | — | 落地后顶部出现「道具：xxx/200」 |
| 19 | `scene → map` | `bag_button` | `scene_counter`, `wild_label` | 回到大世界：底部背包图标回来、场景计数消失 |

## 各相处理器

### `map` — 大世界 / 世界地图

决策顺序（`_map`，从上到下第一条命中即返回）：

1. 随机遭遇框在（`_event_button` 有命中）→ 交给 `_event`。
2. `refresh_warning` → `_refresh_warning`（`pause`，留给人确认）。
3. `refresh_done` → `_ack_refresh_done` 点确认，`ahead="ferry"`。
4. 神像面板开着（`refresh_title` / `refresh_title_north`）→ `_use_refresh_panel`（点一次「使用」，`REFRESH_USE_LIMIT=1`；没有 `refresh_use` 命中则 `pause`）。
5. 绿确认框标题含「消失」（`_door_gone`）→ 点掉提示，本轮作废。
6. `_clear_popup`：结算面板 → 点标题下方 `SETTLE_DX/DY`；否则按 `CONFIRMS["map"]` 依次认 `worldmap_confirm` / `entrance_go` / `enter_confirm_go` 并点击。
7. `entering > 0` → `wait`（按了「前往」后的加载锁）。
8. `_nothing_left`（`dead_tries >= 3` 或列表非空但无活口）→ `_refresh_entry`（只点刷新入口，把面板/确认框叫出来，不确认）。
9. `obs.dungeons` 非空 → 点 `_best_row`：跳过带星（`cleared`）和 `dead` 中的难度，取难度最高的行。
10. `dungeon_picked` 且地图没开 → `_entrance_target` → `_approach`（见下）。
11. `PORTALS`（`portal` / `world_portal`）命中 → 点击，`ahead="enter"`。
12. 未选地宫、地图没开：没看见 `hud` → `wait`；`map_wait > 0` → `wait`；`map_taps >= MAP_TAP_LIMIT(3)` → `pause`；否则点 `_minimap(ctx)`（`MINIMAP_POINT=(1531,136)` + `extra_w`）。
13. 其余 → `wait`。

入口分支 `_approach(target, ctx)`（选中后找入口）：

- `entrance_taps >= ENTRANCE_TAP_LIMIT(9)` → 放弃这一座：点小地图重开图选下一座（`_pick_state` 把它记进 `dead`）。
- 点位落在可点区外（`_off_screen`）→ 点地面走位 `_walk_point`（朝屏幕中心退 `WALK_STEP=180`，x 压到 `HUD_LEFT=860` 左侧）。
- 点位还不是精灵吸附值（`source` 不是 `template:`）且 `entrance_taps < BLIND_WALKS(3)` → 先走位把精灵挪进画面，不盲点。
- 三段循环 `attempt = entrance_taps % 3`：`0` 点中心；`1` 点上半截（`ENTRANCE_LIFT=45`）；`2` 点地面走向入口。

入口候选来源 `_entrance_target`：先用 `dungeon.read_entrances` 读到的「难度 xxxx」候选按 `picked_level` 匹配（精确 → 数字截断前缀 → `None`），**对不上不拿别的门顶替**；读不到或无匹配才退回 `LOCATORS` 精灵定位器；都没有返回 `None` 等下一帧。

### `enter` — 进本 / 开挂机

1. `settlement` 命中 → `wait`（让 `settle` 相接）。
2. `_confirmed` 命中：若 `auto_confirm` 且 `auto_started` → `_auto_dialog`；否则点确认。
3. NPC 对话（`npc_goodbye` / `npc_walkaway`）→ 点「走开/再见」。
4. 未开挂机：`auto_entry` 命中 → 点左侧交叉剑；否则 `wait`。
5. 已开挂机 → `wait(2000)` 等结算。

`_auto_dialog`：正文含「意外终止」→ 点确认继续挂机；否则 `pause`（`大爹地` 或读不清都停，提示人工长按攻击或用 `--phase enter --started` 续跑）。

### `battle` — 自动战斗

1. `_confirmed` 同上（`auto_confirm` 且已开 → `_auto_dialog`；否则点确认）。
2. `BATTLE_RUNNING`（`battle_melee` / `battle_ranged`）命中 → `wait(800)`。
3. 其余 → `wait` 等战斗开始。

### `settle` — 结算

1. `settlement` 命中 → 点 `_settle_point`（标题框心 + `SETTLE_DX/DY = (-45,453)`；标题没命中退回 `ctx.settle_point`），`ahead="exit"`。
2. `scene_completion_star` 命中 → `wait`（动画播放中）。
3. 其余 → `wait` 等结算面板。

### `exit` — 离开地牢

1. `CONFIRMS["exit"]`：`worldmap_confirm` 命中 → 点「离开地牢：确认传送回城」。
2. `exit_shortcut` 命中 → 点离开键。
3. `exit_down_partial` 命中 → 点露出的下半截。
4. 其余 → `wait`（传送动画中离开键会消失）。

### `refresh` — 刷新链路（终点是确认框弹出）

1. `refresh_warning` → `pause`（不可逆动作，留证 + 采集）。
2. `refresh_done` → `_ack_refresh_done`（点提示文字偏移 `DONE_DX/DY=(167,258)` 的确认），`ahead="ferry"`。
3. `refresh_wait > 0` → `wait`。
4. 神像面板开着 → `_use_refresh_panel`（只许一次「使用」）。
5. `refresh_button` 且 `refresh_taps < REFRESH_TAP_LIMIT(2)` → 点刷新入口。
6. 其余 → `wait`。

### `ferry` — 设施传送链路（刷新后进小地图场景）

从里到外认界面，每步点一下冷却 `FERRY_WAIT=2` 帧：

1. `refresh_warning` → `pause`（续跑兜底）。
2. `refresh_done` → 点掉确认（续跑兜底）。
3. `ferry_taps >= FERRY_TAP_LIMIT(16)` → `pause`。
4. `ferry_wait > 0` → `wait`。
5. `facility_transfer_confirm` 命中 → 点标题框心偏 `(TRANSFER_DX, TRANSFER_DY)=(175,259)` 的绿「确认」。
6. `facility_home` → 点「家园」。
7. `facility_read` → 点「阅读」。
8. `facility_book` → 点背包里的设施传送书。
9. `inventory_close` → `wait`（背包已开，等书格出现）。
10. 世界地图开着（`_map_open` 或 `world_map`）→ 点 `worldmap_close`；没有关闭模板则 `wait`。
11. `bag_button` → 点底部背包图标。
12. 其余 → `wait`。

### `scene` — 小地图场景（家园）

1. `scene_leaving` 已置位 → `wait`（已点出口，等角色走回大世界）。
2. `home_local_exit` 命中 → 点出口传送阵（`_scene_state` 同时置 `scene_leaving`）。
3. `scene_counter` 没命中 → `wait`。
4. `scene_wait > 0` → `wait`（小地图是开关，冷却 `SCENE_WAIT=2`）。
5. `scene_taps >= SCENE_TAP_LIMIT(3)` → `pause`。
6. 点 `_minimap(ctx)` 打开本地地图。

回到大世界的判定由 `TRANSITIONS` 的 `scene → map` 做：`bag_button` 命中且 `scene_counter`、`wild_label` 都没有。

### `event` — 大世界随机遭遇

`_event_button` 按优先级返回第一个命中：

- `event_avoid` →「回避」（魔物）
- `event_resist` →「奋起反抗」（强盗）
- `event_grumble` →「可恶……」（强盗后续，被拉进野外）

都没有 → `wait` 等框退场。

### `wild` — 野外战斗场景

1. 没有 `wild_label` → `wait`。
2. `wild_exit` 命中 → 点出口圆环。
3. `wild_taps >= WILD_WALK_LIMIT(14)` → `pause`。
4. 否则点 `WILD_WALK_POINT=(110,490)` 往左走。

## 计数器维护

全部在 `step` 里计算；重置规则是状态机的核心语义，改动前先看这张表。

| 维护函数 | 置位/累加 | 清零/重置 |
|---|---|---|
| `_auto_flag` | 点的正是 `auto_confirm` 中心 → `True`（只在 `auto_confirm` 按下那一帧置位，点入口不算） | `target == "map"` → `False` |
| `_pick_state` | 点的正是 `_best_row` 中心 → `dungeon_picked=True`, `picked_level=行难度`；撞「门已消失」→ 记入 `dead` 且 `dead_tries+1`；入口 `entrance_taps >= 9` → 记入 `dead` | `target == "enter"`；`exit → map`；进入或在 `ferry` / `scene` 中 → `dead=()`, `dead_tries=0`, 选择清空 |
| `_map_tap_state` | 点在 `_minimap` → `map_taps+1` | 地图已开、已选地宫、或 `target != "map"` → 0 |
| `_opening_state` | 点在 `_minimap` → `MAP_WAIT=2` | 地图已开或 `target != "map"` → 0；否则逐帧递减 |
| `_entrance_state` | 点在入口/上半截/走位点（`_walk_point` 或 `PROBE_RADIUS=260` 内）→ `entrance_taps+1`，记录 `last_entrance` | 离开 `map`、未选地宫、看到 `enter_confirm_go` / `entrance_go` → 0 / None |
| `_refresh_state` | 点 `refresh_use` → `refresh_uses+1`；点 `refresh_button` → `refresh_taps+1`, `refresh_wait=REFRESH_WAIT(2)` | `refresh_taps` / `refresh_wait`：见到 `refresh_warning` / `refresh_done`、列表里又出现活口、或离开 `map`/`refresh` 相 → 0；**`refresh_uses` 跨相保留**（`target not in ("map","refresh")` 时仍带出） |
| `_wild_state` | 点在 `WILD_WALK_POINT` → `wild_taps+1` | `target != "wild"` → 0 |
| `_ferry_state` | 任意 tap → `ferry_taps+1`, `ferry_wait=FERRY_WAIT(2)` | `target != "ferry"` → 0/0；wait 时递减 `ferry_wait` |
| `_scene_state` | 点小地图 → `scene_taps+1`, `scene_wait=SCENE_WAIT(2)`；点出口（`home_local_exit` 中心）→ `scene_leaving=True` | `target != "scene"` → 0/0/False；本地地图开着（出口命中）→ `scene_taps=0, scene_wait=0`，保留 `scene_leaving` |

`entering` 单独由 `_entering_state` 维护：只在 `map` 相、点的是 `entrance_go`、`enter_confirm_go` 或非「门已消失」的 `worldmap_confirm` 时置 `ENTER_WAIT=3`，之后逐帧递减，`target != "map"` 或 `ctx.phase != "map"` 归零。

## 护栏、等待与降级

- **相内防卡**：`_guard` 在 `decide` / `step` 都会跑：未知相 → `pause`；`max_rounds` 到顶 → `abort`；`stall >= stall_limit` → `pause`。默认 `stall_limit=12`，`ferry` 放宽到 `FERRY_STALL_LIMIT=40`，`scene` 放宽到 `SCENE_STALL_LIMIT=30`（传送加载约 10–15s、走回大世界约 11 帧都属于合法等待，仍有限）。
- **合法等待豁免**：`_idling`（`auto_started` 且 `auto_entry` 或 `exit_shortcut` 任一在屏）不累加 `stall`；`BATTLE_RUNNING` 命中也不累加。
- **开关冷却**：都是"点一下后若干帧只等待"，防止把开关点回去或重复触发：小地图 `MAP_WAIT=2`、刷新入口 `REFRESH_WAIT=2`、传送书链路 `FERRY_WAIT=2`、场景小地图 `SCENE_WAIT=2`；场景出口用 `scene_leaving` 锁。
- **硬上限**：`MAP_TAP_LIMIT=3`、`REFRESH_TAP_LIMIT=2`、`REFRESH_USE_LIMIT=1`、`ENTRANCE_TAP_LIMIT=9`、`DEAD_TRIES_LIMIT=3`、`WILD_WALK_LIMIT=14`、`FERRY_TAP_LIMIT=16`、`SCENE_TAP_LIMIT=3`。到顶不是继续点，而是升级成 `pause` 或放弃本轮换下一座。
- **加载黑屏**：`Runner` 里 `Frame.capture` 抛 `GeometryError` 视为加载中，连续最多 `BLANK_LIMIT=20` 帧；超过才当异常停。
- **留证**：`pause` / `abort` / 异常退出时写 `runs/evidence/<时间戳>-<停因>/`（`screen.png` + `state.json`）；`done` / `limit` 不留。
- **没有证据就不点**：唯一常量点位是小地图缩略图 `MINIMAP_POINT`，但门口有"看见 `hud` 才点"和"连点 3 次停"两道闸；其余全要点位来自当帧命中模板或文字。

## 常量速查

| 常量 | 值 | 用途 |
|---|---|---|
| `MINIMAP_POINT` | `(1531, 136)` | 右上角小地图缩略图（逻辑坐标 + `extra_w`） |
| `MAP_TAP_LIMIT` / `MAP_WAIT` | 3 / 2 | 开世界地图的点击上限/开关冷却 |
| `REFRESH_TAP_LIMIT` / `REFRESH_WAIT` | 2 / 2 | 刷新入口点击上限/冷却 |
| `REFRESH_USE_LIMIT` | 1 | 神像面板「使用」一局只许点一次 |
| `DONE_DX` / `DONE_DY` | 167 / 258 | 刷新收尾提示文字锚点 → 绿「确认」 |
| `SETTLE_DX` / `SETTLE_DY` | -45 / 453 | 结算标题锚点 → 「点击继续」 |
| `TRANSFER_DX` / `TRANSFER_DY` | 175 / 259 | 「确定传送吗？」标题锚点 → 绿「确认」 |
| `FERRY_WAIT` / `FERRY_TAP_LIMIT` / `FERRY_STALL_LIMIT` | 2 / 16 / 40 | 设施传送链路的冷却、点击上限、stall 预算 |
| `SCENE_WAIT` / `SCENE_TAP_LIMIT` / `SCENE_STALL_LIMIT` | 2 / 3 / 30 | 小地图场景的开关冷却、点击上限、stall 预算 |
| `WALK_STEP` / `HUD_LEFT` | 180 / 860 | 入口走位步长 / 走位点右侧边界 |
| `BLIND_WALKS` / `ENTRANCE_LIFT` | 3 / 45 | 未吸附精灵前的最多走位次数 / 点入口上半截的抬升 |
| `MARGIN` / `MARGIN_TOP` / `PROBE_RADIUS` | 40 / 110 / 260 | 可点区域边界 / 入口探测半径 |
| `ENTRANCE_TAP_LIMIT` / `DEAD_TRIES_LIMIT` | 9 / 3 | 入口尝试上限 / 连续撞门上限 |
| `ENTER_WAIT` | 3 | 按下「前往」后的加载锁帧数 |
| `WILD_WALK_POINT` / `WILD_WALK_LIMIT` | `(110, 490)` / 14 | 野外往左走点位 / 步数上限 |

## 续跑

`python -m tools.run` 支持从链路中段续跑：

- `--phase <相>`：指定起始相（默认 `map`）。
- `--picked <难度>`：断在找入口时用，跳过选图直接找入口。
- `--started`：断在挂机中时用，`PhaseCtx.auto_started=True`，不再点交叉剑。
- `--dry-run`：只决策不点击。

典型续跑：刷新确认框 `pause` 后人工点确认 → `--phase refresh --steps ...`（或 `--phase ferry` 直接从震动提示/关图续）；大爹地 `pause` 后人工打完 → `--phase enter --started`；刷新链路中段 → `--phase ferry` / `--phase scene`。

## 已知缺口与待办

1. **刷新确认仍是人工**：`MISSING["refresh"]` 明确不自动点确认；`refresh_confirm` 按钮模板与 `auto_confirm` 复用、区分度不足，未进资产。
2. **`refresh_uses` 不跨进程**：只存在进程内的 `PhaseCtx`。若停在刷新确认框 `pause` 后重启脚本且面板仍可点，可能再次点「使用」烧第二次神像次数；重启时需人工确认或用 `--phase ferry` 跳过刷新链路。
3. **OCR 异常未降级**：`rapidocr_onnxruntime` 的 `ONNXRuntimeError`（OOM）目前未在 `ocr.py` 捕获，低内存时进程直接崩；应捕获后记 `unreadable` 走纯模板兜底。
4. **`wild` 相未真机自然触发**：仅用回放帧验证，实际强盗遭遇/回避失败进野外场景的完整链路尚未跑通。
5. **34 条掩膜模板未重校**：按新口径（去均值）重校前只允许当 `LOCATORS`，不能进判定。
6. **入口难度 OCR 无跨帧校验**：「难度 xxxx」掉位靠数字前缀兜底，掉中间位或读成别的门时认不出就等；`dead` 按难度记，同难度两座会一起跳过。
7. **列表完整性无行槽判据**：OCR 漏整行不会进 `unreadable`，目前只保证读到的行可信。
8. **文档滞后**：`docs/execution-plans/2026-12-10-elona-mvp.md` 仍停在 12-11 的进度描述；`docs/design/architecture.md` 入口段落提到的 `HUD_COL_*` 禁点带已在代码里改为只夹 `HUD_LEFT`，已同步修正该段。
