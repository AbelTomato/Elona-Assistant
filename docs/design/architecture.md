# 架构与代码约定

本文档定义分层职责与不可协商的契约。改代码前先读这一份；背景见 `README.md`，命令见 `docs/development.md`。

## 分层

```text
        ┌───────────────────────────────┐
        │ tools/   校准 · 自检 · 录制回放 │  ← 人工介入面
        └───────────────┬───────────────┘
                        │
  screenshot ─→ geometry.Frame ─→ vision.Vision / ocr ─→ Observation
                                                             │
                                                       policy.decide
                                                             │
                                                          Action
                                                             │
                                   transport.Adb.tap/swipe ←─┘
```

| 层 | 模块 | 只许做什么 | 禁止做什么 |
|---|---|---|---|
| 通道 | `transport.py` | 查找 adb、连接、截图、点击、前台校验、等画面稳定 | 做识别、做决策、处理重试策略 |
| 几何 | `geometry.py` | 定位视口、逻辑 ↔ 像素映射、按逻辑矩形裁剪 | 出现任何模板名或业务语义 |
| 感知 | `vision.py`、`ocr.py` | 模板匹配、文字读取，产出 `Observation` | 触碰 ADB、决定下一步动作 |
| 契约 | `models.py` | `Observation` / `Action` / `Hit` / `Word` 的 JSON 往返 | 引入第三方类型、依赖 numpy 之外的东西 |
| 策略 | `policy.py` | 吃 `Observation` 出 `Action` | 直接调用 ADB、读写文件、持有跨帧可变状态 |
| 夹具 | `record.py`、`replay.py` | 落盘样本、离线重跑、逐帧 diff | 参与线上决策 |
| 配置 | `config.py` | 本机配置读写（adb 路径、串号、校准值） | 存业务参数、模板阈值 |

依赖方向单向：`tools → elona`，`elona.policy → models`，`elona.vision → models + geometry`。反向 import 一律不允许。

## 坐标契约

- 逻辑画布**高度恒为 900、宽度随视口比例等比推出**（`Frame.logical_w`）：16:9 时正好 1600，21:9 时约 2225。业务坐标在 1600×900 资产空间里书写（`models.LOGICAL_W/H`），所有模板 `search` 区域、`anchor` 偏移、OCR 区域、策略里的点位都用这个空间。
- 像素换算只允许出现在 `geometry.Frame`：`to_device()` 出点击坐标，`to_logical()` 把命中框回填；两者共用同一个等比系数 `scale = 900 / viewport.h`。
- 绝不拉伸、绝不裁切去凑 16:9。实测 21:9 拉伸到 1600×900 后方向键模板分从 0.961 掉到 0.78（阈值 0.9），居中裁切会把贴左的整组方向键切走。
- 宽出来的宽度记在 `Frame.extra_w = logical_w - 1600`。游戏 UI 是**左右各自贴边**布局：左贴边模板在 dx=0 命中（实测 `dpad_up_arrow` 0.961、`hud` 0.919），右贴边模板在 dx=extra_w 命中（实测 `quest_tracker_open` 0.941、`hud_toggle` 0.926）。`Templates` 的做法是把 ROI 横向展开成并集窗口 `[x1, x2 + extra_w]`：并集是三个单偏移窗口的超集，分数恒不低于"三偏移取优"（实测 117 条里 45 条更高、0 条更低），因此**不需要给模板标贴边类别**，也不会猜错居中偏移。
- 视口比 16:9 还窄（竖屏/异形）直接抛 `GeometryError`，上层转成"暂停并留证"。画面没有对比度（std < 15）按加载中处理，等待而不是猜——不能报成"比例不对"，否则会把人引去改分辨率。
- 视口**一次定，不要逐帧测**。`detect_viewport` 按亮度投影找黑边，暗场景的底边会被判成黑边：同一局同一窗口上测出过 `2559×1034`、`2559×1051`、`2560×1080` 三个值，差异全来自画面内容。运行时（`tools/record`、主循环）优先取 `config.json` 的存档视口，`--viewport` 可临时覆盖，两者都没有才逐帧检测；回放默认用样本 `meta.viewport`，`--recheck-viewport` 才重检测（用于验几何改动）。

## 校准

`config.json`（gitignore）按 serial 分存每台设备的视口与按键点位：

```json
{
  "version": 1,
  "adb": "",
  "serial": "emulator-5554",
  "profiles": {
    "emulator-5554": {
      "viewport": {"x": 0, "y": 0, "w": 2559, "h": 1035},
      "up": [294, 583],
      "exit_point": null,
      "exit_anchor": [28, 28]
    }
  },
  "options": {}
}
```

- `up` / `exit_point` 存**画布逻辑坐标**（`Frame.to_logical` 的输出），不是截图像素：换分辨率只要重测视口，点位不用重校。上例是实测 21:9 下方向键「上」的位置。
- `exit_anchor` 是"命中框左上角 → 可点位置"的偏移，留给策略层用模板命中推算离开键；校准直接点了按钮时它不参与计算。
- `DeviceProfile.validate()` 由视口反推画布宽度，检查点位在画布内、视口不比 16:9 窄；`load` / `save` 都跑一遍并抛 `ConfigError`。坏值不静默重置：用错坐标点一下的代价比重校准高。
- `DeviceProfile.ready` 表示三项齐全。离开键允许为 `null`（可以分两次校准），但半成品不该进主循环。
- 半成品语义与降级链一致：宁可停下来要人补点，不拿猜的坐标去点。

## 契约

`Observation`（策略唯一输入）：

| 字段 | 含义 |
|---|---|
| `phase` | 当前阶段名，由策略侧传入的提示，不参与识别 |
| `viewport` | 本帧视口，`(x, y, w, h)` 截图像素 |
| `hits` | 模板名 → 命中列表（`Hit` 含 `score`、`box`、`anchor`） |
| `words` | OCR 结果（`Word` 含 `text`、`box`、`score`） |
| `flags` | 布尔判据，例如"按钮不可用""次数耗尽" |
| `unreadable` | 读不出来的字段名，用于降级与留证 |
| `ts` | 采样时间戳 |

`Action`（执行层唯一输入）：`kind ∈ {tap, swipe, wait, pause, abort}`，附带 `point` / `end` / `ms` / `note`。

两条硬约束：策略不返回"下一步阶段"以外的任何副作用；`Action` 不含坐标之外的隐含状态（例如不携带后续动作队列）。

## 录制格式

一次录制 = 一个目录（`runs/<name>/`）：

```text
runs/<name>/
  meta.json            录制时的配置（串号、屏幕/视口/画布、模板表哈希、是否完整）
  frames/000001.png    原始截图，不裁不缩放
  frames.jsonl         每帧一行：{index, ts, frame, obs, action, note}
```

- 存**原始截图**：视口算法一改，历史样本仍然有效；存归一化图会把算法版本焊死在样本里。
- `obs` 存的是当帧实际产出的 `Observation`，`action` 是当时实际执行的动作。回放时用当前代码重新识别，与记录的 `obs` 做 diff。
- `index` 从 1 开始，和 PNG 文件名对齐；`ts` 取 `obs.ts`，便于算动作间隔。
- `action` 允许为 `null`：P2 阶段还没有策略，录的是观察样本（人手动玩，机器只记录）。P3 接上策略后同一条命令会带上动作。
- `meta.frames` / `complete` / `ended` 只在 `close()` 时落定。中途崩溃的样本 `complete=false`，回放时能识别并警示。
- `meta.templates_sha256` 是 `templates.json` 的哈希：阈值一改，样本和当前代码是否同一套配置一眼可判。
- 写盘用 `imencode` + `write_bytes`，不用 `cv2.imwrite`：Windows 上 `imwrite` 遇中文路径会静默失败。
- `replay_sample()` 输出 `ReplayReport`：逐帧列出 `hits` / `words` / `flags` 的差异与策略动作差异，任一帧不一致即 `ok=False`。

## 降级链

识别不达标时按顺序退让，每一步都要留下 `unreadable` 记录：

1. 换同角色的备用模板（`role` 相同、`direction` 不同）。
2. 在当前阈值上放宽一档（`threshold - 0.05`），但不低于模板自身下限。
3. 重新截一帧（丢弃可能的中途动画帧）。
4. 返回 `Action(kind="pause")`，保留当帧截图与 `Observation` 到 `runs/_fail/`。

任何一步都不允许"就近点一下试试"。

## 策略形态

- 粗粒度阶段机 + 每阶段一个子状态机，子状态机的分支数上限 3。
- 每个子状态机是纯函数：`decide(obs: Observation, ctx: PhaseCtx) -> Action`，`ctx` 只含只读参数（超时、重试次数、目标档位）。
- 时序相关逻辑（等待、超时）放在执行循环里，不塞进 `decide`。
- 不复刻单函数数百分支的写法：分支一多就拆子状态机，或改查表。

P3 的最小闭环共 6 相：`map → enter → battle → settle → exit → refresh`。

实现在 `elona/policy.py`，对外三个纯函数：

| 函数 | 职责 |
|---|---|
| `decide(obs, ctx)` | 当前相 + 当前帧 → `Action`。不换相、不动计数 |
| `next_phase(obs, ctx)` | 按 `TRANSITIONS` 表决定换不换相，证据不足就留原地 |
| `step(obs, ctx)` | 执行循环入口：换相 → 决策 → 算 `stall` / `rounds`，返回 `Step` |

三条硬约束（都有测试兜着）：

- **相转移必须可见**。`Vision.see` 按相裁剪，所以转移规则的证据必须落在该相的采样集里，否则规则永不触发。`test_transitions_are_observable` 查这条。
- **只用无掩膜模板**。`EVIDENCE` 声明策略读的每个名字，`test_evidence_is_unmasked_and_declared_once` 查掩膜与存在性。
- **没有证据就不点**。缺口在 `MISSING` 里逐条写清（地宫列表要 OCR、地牢内寻路的 `entrance_*` 是掩膜模板），对应分支一律 `pause` 或 `wait`。城市帧实测：5 帧全部 `wait`，零点击。
- **挂机入口只点一次**。真机上挂机中那个交叉剑图标会加一圈转动金光环，此时再点就是**停止挂机**。所以 `PhaseCtx.auto_started` 置位后 `_enter` 永不碰入口；置位时机是「确认」按下去那一帧（不是点入口那帧，面板没弹出来还得能重试），回城清零。

`ctx.settle_point` 默认 `(1117,735)`（本机实测「点击继续」，设备 `1285,845`）；`exit_point` 用 `config.json` 里的校准值。相内 `stall` 到 12 帧自动 `pause`，交给人——但两种合法等待豁免：战斗图标亮着，以及 `auto_started` 为真且左侧入口还在屏上（挂机等结算）。

## 执行循环

`elona/runner.py` 的 `Runner` 把 `Adb` / `Vision` / `policy.step` 串成一条：

```
截图 → Frame(固定视口) → Vision.see(phase_hint) → policy.step → Action
     → 逻辑坐标 to_device → adb tap / sleep → 下一帧
```

三条硬规则的成因：

| 规则 | 为什么 |
|---|---|
| 每步重新截图 | 策略是纯函数、只吃当帧 `Observation`。沿用上一帧坐标就是猜，而画面每帧都在动 |
| 视口只定一次 | `detect_viewport` 按亮度找黑边，暗场景底边会被当成黑边（同局测出 1034/1051/1080） |
| `pause`/`abort`/异常立刻停 | 高层副本次数不可逆，宁可停着等人看截图 |

被叫停时写 `runs/evidence/<时间戳>-<停因>/`：`screen.png` + `state.json`（hits / flags / unreadable / action / 计数器）。正常到步数或时限的收尾不写盘，否则挂一会儿就攒一堆图。

`Limits` 三个闸门：`interval_ms`（最小间隔，扣掉步内耗时，不是固定睡眠）、`max_steps`、`max_seconds`。`dry_run` 照常决策与打印，只是不发 `tap`；报告里的措辞改成「假想点击」，避免以为动过手。

`clock` / `sleep` 可注入，测试里不真睡也不碰真机。

## 模板匹配

- 无掩膜走 `TM_CCOEFF_NORMED`，有掩膜走 `TM_CCORR_NORMED + mask`（能屏蔽动态元素，例如地图上的玩家精灵）。
- **每个候选峰都用 float64 复算一次相关值**，不只信 cv2 的返回值，而且**一律去均值**（掩膜路径也一样）。三个实测出来的坑：
  - `TM_CCOEFF_NORMED` 在近常数块上数值爆炸：暗区（灰度 std=0.8）对 std=43 的模板报出 0.972，真实相关只有 0.40。float32 的归一化在分母趋零时不可信。
  - `TM_CCORR_NORMED` 不减均值，本质是余弦相似度，对亮度整体缩放免疫：纯黑区能对 std=35 的模板报 0.99。
  - 掩膜路径原来沿用 CCORR 的原始值（不去均值），同一张城市帧上 34 条掩膜模板有 **23 条过了阈值**：空地对着 `tomat_world_portal` 报 0.990，去均值只有 0.209，形状相关（真命中应 >0.9）实测落在 0.13–0.63。改成去均值后同一帧伪命中降到 **0 条**，而无掩膜的 `exit_shortcut` 0.871 / `hud` 0.919 一字未动。代价：这 34 条的阈值是旧口径调的，必须用各阶段真实帧重校。
- 掩膜路径额外要求命中区对比度与模板同量级（std 比值 < 0.3 判为退化），挡"暗背景当模板"这类零对比度伪命中。
- 结论：`mask_file` 模板在重校完成前**不可用于决策**。`elona.policy` 因此只读 `EVIDENCE` 里列出的无掩膜模板，`tests/test_policy.py` 断言这条。
- `match` 只返回过阈值结果，`best` 不看阈值（自检与调参用）；`limit > 1` 时用半模板非极大抑制取多个峰。

## 阶段采样

`Vision.see(frame, phase_hint=...)` 一次只采**一个阶段**的模板子集，产出一份 `Observation`：

- 阶段名由策略侧传入（阶段机自己知道该查什么），感知层不做阶段识别。识别需要跨阶段扫全量，与"按阶段裁剪"自相矛盾；`phase_hint` 不认识时退回 `PROBE`（`hud` / `dpad_up_arrow` / `city_local_footer` / `facility_title` / `refresh_title` / `battle_setup`），并在 `unreadable` 里写 `phase:<名字>`。
- 六个阶段（`map` / `enter` / `battle` / `settle` / `exit` / `refresh`）的模板集合在 `vision.PHASES` 里显式列出，117 条模板全部有归属，`tests/test_vision.py` 断言"阶段表点到的模板都在资产里，且没有模板被漏掉"。
- `only=[...]` 把采样收窄到几个模板，供子状态做点查询（"关闭按钮还在不在"）。**这是实时性上的关键口子**：全阶段采样太慢，见下。
- **文字默认不读**。`read_text=False` 是默认值，需要时显式打开（列表类界面、确认提示语），或用 `text_box` 指定单个区域。原因只有一个：OCR 单区域 1.6–3.2s，比整阶段模板匹配还贵。
- `flags` 由阶段表声明"标记名 → 模板名"，命中即 `True`，避免策略层到处写 `find(name) is not None`。
- `unreadable` 目前会产生四类值：`phase:<名字>`（阶段未知）、`template:<名字>`（阶段表点名的模板资产里没有）、`ocr`（要求读文字但 OCR 不可用）、`text`（要求读文字但不知道该读哪块区域）。它是事实记录，不是"必须暂停"的信号，是否降级由策略层决定。
- 成本实测（21:9 真实帧，预热后第二轮，`map` 35 条 / `enter` 21 / `battle` 16 / `settle` 23 / `exit` 24 / `refresh` 20）：`map` 0.85s、`exit` 0.80s、`enter` 0.49s，其余 0.16–0.24s。P3 给每相补了"退路哨兵"（`world_map` 等跨相模板），条数涨了但成本反而降——掩膜口径改对之后，伪命中不再进入复核循环。即便如此，**策略层不要每帧跑整阶段**：能用 `only=` 点查询就别整相扫。
- 相转移的证据必须在该相的采样集里（`policy.TRANSITIONS` 与 `PHASES` 的一致性由 `tests/test_policy.py` 断言），所以 `world_map` / `settlement` / `refresh_*` 这些"退路与副流程"模板被显式补进了多个相。

## 文字读取

- 可选依赖 `rapidocr-onnxruntime`。`ocr.available()` 只查模块能否导入，不加载模型；不可用时 `Vision` 拿不到 OCR，`unreadable` 记 `ocr`，感知退回纯模板。
- **坐标契约**：`Ocr.read(image, box=...)` 的 `box` 只负责裁剪，返回的 `Word.box` 始终是传入图像的坐标系。`Vision` 传的是 `Frame.logical`，所以出来的就是逻辑坐标；偏移由 OCR 侧补齐，调用方不二次换算。
- **区域短边别低于 200px**（`ocr.MIN_SIDE`）。实测同一帧顶部条带 1600×120 检出 0 条，1600×200 检出 19 条；把薄条带放大 2/3/4 倍、或上下补到 200 高，都仍然是 0 条——det 模型按短边收缩送入网络，薄条带里的字直接被抹掉。所以这是"给对区域"的问题，不是后处理能救的。
- **成本**：模型首次加载约 19s，预热后单区域 1.6–3.2s（1600×240 约 3.2s、1600×900 整帧约 2.9s，耗时主要由检测阶段主导，与区域面积不成正比）。因此只能在需要时读，不能每帧读。
- `row(image, box, max_gap=18)` 按**竖直中心差**聚类成行（不是框边距：同一行字高度不一，用边距会把大小字拆成两行），行内按 x 排序，供地宫列表、设施列表这类界面消费。
- 引擎输出形态在 `_parse` 收口：`(结果, 耗时)` 元组（1.x）、带 `boxes/txts/scores` 的对象（2.x）、裸列表都能吃。版本差异不允许渗到调用方。

## 模板资产

- `assets/templates.json` 每条包含：`file`、`search`（逻辑坐标矩形）、`threshold`，可选 `mask_file`、`anchor`、`role`、`direction`。
- 模板图与掩膜都是逻辑画布下的裁切图，不随模拟器窗口大小变化。
- 资产带来源标记：当前 117 条来自逆向产物，仅作自用参考。对外发布前必须整体替换为自采素材，并在 `meta.json` 里记录模板表哈希以便追溯。
- 改阈值必须有回放依据：先在样本上跑 `replay`，再决定是否上调或下调。
- 单帧场景自检：`python -m tools.selfcheck runs/<dir>` 输出全量分数表与 CSV，返回失效条数。真实室内场景一帧实测 27/117 过阈值——其余绝大多数属于其他阶段的模板（对话框、战斗、设施），本就该缺席。

## 不做什么

- 不读游戏内存、不注入进程、不模拟 Windows 键鼠、不改网络协议。
- 不在主链路引入 LLM：决策必须确定性可断言。
- 不做多开与并发：一个 adb serial 对应一个实例。
- 不做自动登录与授权绕过：需要授权的第三方工具与本项目无关。
