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

- 逻辑画布固定 `1600×900`（`models.LOGICAL_W/H`），所有模板 `search` 区域、`anchor` 偏移、OCR 区域、策略里的点位都用这个坐标系书写。
- 像素换算只允许出现在 `geometry.Frame`：`to_device()` 出点击坐标，`to_logical()` 把命中框回填。
- `Frame.logical` 把视口区域重采样成 1600×900，模板与 OCR 统一在它上面工作，因此模板图只需采集一次。
- 视口定位失败抛 `GeometryError`，上层转成"暂停并留证"。画面全黑按加载中处理，等待而不是猜。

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

## 模板资产

- `assets/templates.json` 每条包含：`file`、`search`（逻辑坐标矩形）、`threshold`，可选 `mask`、`anchor`、`role`、`direction`。
- 模板图与掩膜都是逻辑画布下的裁切图，不随模拟器窗口大小变化。
- 资产带来源标记：当前 117 条来自逆向产物，仅作自用参考。对外发布前必须整体替换为自采素材，并在 `meta.json` 里记录模板表哈希以便追溯。
- 改阈值必须有回放依据：先在样本上跑 `replay`，再决定是否上调或下调。

## 不做什么

- 不读游戏内存、不注入进程、不模拟 Windows 键鼠、不改网络协议。
- 不在主链路引入 LLM：决策必须确定性可断言。
- 不做多开与并发：一个 adb serial 对应一个实例。
- 不做自动登录与授权绕过：需要授权的第三方工具与本项目无关。
