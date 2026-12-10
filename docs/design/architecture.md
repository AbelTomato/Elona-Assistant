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
| 策略 | `policy.py`（P3 引入） | 吃 `Observation` 出 `Action` | 直接调用 ADB、读写文件、持有跨帧可变状态 |
| 夹具 | `record.py`、`replay.py` | 落盘样本、离线重跑、逐帧 diff | 参与线上决策 |
| 配置 | `config.py` | 本机配置读写（adb 路径、串号、校准值） | 存业务参数、模板阈值 |

依赖方向单向：`tools → elona`，`elona.policy → models`，`elona.vision → models + geometry`。反向 import 一律不允许。

## 坐标契约

- 逻辑画布**高度恒为 900、宽度随视口比例等比推出**（`Frame.logical_w`）：16:9 时正好 1600，21:9 时约 2225。业务坐标在 1600×900 资产空间里书写（`models.LOGICAL_W/H`），所有模板 `search` 区域、`anchor` 偏移、OCR 区域、策略里的点位都用这个空间。
- 像素换算只允许出现在 `geometry.Frame`：`to_device()` 出点击坐标，`to_logical()` 把命中框回填；两者共用同一个等比系数 `scale = 900 / viewport.h`。
- 绝不拉伸、绝不裁切去凑 16:9。实测 21:9 拉伸到 1600×900 后方向键模板分从 0.961 掉到 0.78（阈值 0.9），居中裁切会把贴左的整组方向键切走。
- 宽出来的宽度记在 `Frame.extra_w = logical_w - 1600`。游戏 UI 是**左右各自贴边**布局：左贴边模板在 dx=0 命中（实测 `dpad_up_arrow` 0.961、`hud` 0.919），右贴边模板在 dx=extra_w 命中（实测 `quest_tracker_open` 0.941、`hud_toggle` 0.926）。`Templates` 的做法是把 ROI 横向展开成并集窗口 `[x1, x2 + extra_w]`：并集是三个单偏移窗口的超集，分数恒不低于"三偏移取优"（实测 117 条里 45 条更高、0 条更低），因此**不需要给模板标贴边类别**，也不会猜错居中偏移。
- 视口比 16:9 还窄（竖屏/异形）直接抛 `GeometryError`，上层转成"暂停并留证"。画面没有对比度（std < 15）按加载中处理，等待而不是猜——不能报成"比例不对"，否则会把人引去改分辨率。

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
  meta.json            录制时的配置（设备串号、分辨率、代码版本、模板表哈希）
  frames/000001.png    原始截图，不裁不缩放
  frames.jsonl         每帧一行：{index, obs, action, note}
```

- 存**原始截图**：视口算法一改，历史样本仍然有效；存归一化图会把算法版本焊死在样本里。
- `obs` 存的是当帧实际产出的 `Observation`，`action` 是当时实际执行的动作。回放时用当前代码重新识别，与记录的 `obs` 做 diff。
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

## 模板匹配

- 无掩膜走 `TM_CCOEFF_NORMED`，有掩膜走 `TM_CCORR_NORMED + mask`（能屏蔽动态元素，例如地图上的玩家精灵）。
- **每个候选峰都用 float64 复算一次相关值**，不只信 cv2 的返回值。两个实测出来的坑：
  - `TM_CCOEFF_NORMED` 在近常数块上数值爆炸：暗区（灰度 std=0.8）对 std=43 的模板报出 0.972，真实相关只有 0.40。float32 的归一化在分母趋零时不可信。
  - `TM_CCORR_NORMED` 不减均值，本质是余弦相似度，对亮度整体缩放免疫：纯黑区能对 std=35 的模板报 0.99。
- 掩膜路径额外要求命中区对比度与模板同量级（std 比值 < 0.3 判为退化）。这条能挡掉"暗背景当模板"的批量伪命中，但**挡不住同量级对比度的伪命中**：实测在房屋室内场景，`facility_exit_green_*`、`tomat_world_portal` 等掩膜模板同样拿到 0.98，命中的却是地板花纹。
- 因此：**`mask_file` 模板的分数不能用于跨场景判断**，只能由策略层按当前阶段限定查询范围（设施阶段才查 `facility_exit_*`）。这 34 条的阈值需要用各阶段的真实帧重新校准，在那之前一律按"阶段内才可信"对待。
- `match` 只返回过阈值结果，`best` 不看阈值（自检与调参用）；`limit > 1` 时用半模板非极大抑制取多个峰。

## 阶段采样

`Vision.see(frame, phase_hint=...)` 一次只采**一个阶段**的模板子集，产出一份 `Observation`：

- 阶段名由策略侧传入（阶段机自己知道该查什么），感知层不做阶段识别。识别需要跨阶段扫全量，与"按阶段裁剪"自相矛盾；`phase_hint` 不认识时退回 `PROBE`（`hud` / `dpad_up_arrow` / `city_local_footer` / `facility_title` / `refresh_title` / `battle_setup`），并在 `unreadable` 里写 `phase:<名字>`。
- 六个阶段（`map` / `enter` / `battle` / `settle` / `exit` / `refresh`）的模板集合在 `vision.PHASES` 里显式列出，117 条模板全部有归属，`tests/test_vision.py` 断言"阶段表点到的模板都在资产里，且没有模板被漏掉"。
- `only=[...]` 把采样收窄到几个模板，供子状态做点查询（"关闭按钮还在不在"）。**这是实时性上的关键口子**：全阶段采样太慢，见下。
- **文字默认不读**。`read_text=False` 是默认值，需要时显式打开（列表类界面、确认提示语），或用 `text_box` 指定单个区域。原因只有一个：OCR 单区域 1.6–3.2s，比整阶段模板匹配还贵。
- `flags` 由阶段表声明"标记名 → 模板名"，命中即 `True`，避免策略层到处写 `find(name) is not None`。
- `unreadable` 目前会产生四类值：`phase:<名字>`（阶段未知）、`template:<名字>`（阶段表点名的模板资产里没有）、`ocr`（要求读文字但 OCR 不可用）、`text`（要求读文字但不知道该读哪块区域）。它是事实记录，不是"必须暂停"的信号，是否降级由策略层决定。
- 成本实测（21:9 真实帧，`map` 32 条 / `enter` 16 / `battle` 14 / `settle` 20 / `exit` 23 / `refresh` 19）：单相 0.5–3.3s 不等，`map` 与 `exit` 最贵（`search` 覆盖整屏，ROI 展开后没有定位收益），两条模板的点查询约 0.2s。因此**策略层不要每帧跑整阶段**，用 `only=` 按子状态取最小集；粗到精匹配留到 P3 有回放样本后再做。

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
