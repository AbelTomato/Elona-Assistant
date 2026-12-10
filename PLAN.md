# Elona-Assistant

《伊洛纳》PC 侧挂机助手（自研）。ADB 控制模拟器 → 截图识别 → 状态机决策 → 触摸执行，全程本地。

## 设计原则

1. **只走 ADB**：`screencap` 取图、`input tap|swipe` 点击。不读游戏内存、不注入、不模拟 Windows 键鼠。
2. **逻辑坐标系固定 1600×900**：每帧实测游戏视口再映射，禁止在代码里写死截图像素。
3. **三层纯函数**：感知只产 `Observation`，策略只吃 `Observation` 出 `Action`，执行只做动作。任何一层不依赖全局状态。
4. **规则优先，降级有路径**：识别失败 → 换模板/放宽阈值/重截一帧 → 仍失败则暂停留证。LLM 只作为最后的兜底方案，不进入主链路。
5. **可回放**：每个行为改动都要能在录制样本上复现，改阈值前后 diff 可见。

## 目录

```
assets/            模板资产（templates.json + 117 张模板图，含 mask/anchor/role 元数据）
elona/
  geometry.py      视口检测 + 逻辑坐标映射（Frame）
  transport.py     ADB 通道：连接/截图/点击/前台校验/画面稳定等待
  vision.py        模板匹配（ROI 限定、掩膜、方向变体）
  ocr.py           文字读取（RapidOCR，可选依赖）
  models.py        Observation / Action / Word / Hit 的序列化契约
  config.py        本机配置读写（adb 路径、串号、校准值）
  record.py        录制：截图 + Observation + 动作 → jsonl
  replay.py        回放：离线重跑并断言动作
tools/
  calibrate.py     校准界面：定视口、方向键、离开键
  selfcheck.py     全量模板自检，输出命中分数表
runs/              录制产物（不入库）
```

## 阶段与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| P0 | geometry + transport + 校准 | 任意窗口尺寸下同一按钮点 10 次命中 10 次 |
| P1 | vision + ocr | 全量模板自检有分数表，<0.85 标红 |
| P2 | record + replay | 一段真实运行可离线 100% 复现并断言动作 |
| P3 | 最小闭环：map(选地宫)→enter→battle→settle→exit→refresh | 连续 20 轮无人干预 |
| P4 | 裂痕连线 / 扫荡 / 设施 / 捐献 | 各自有回放样本，逐个加 |

策略形态：**粗粒度阶段机 + 每阶段一个子状态机**（每台 ≤3 个动作分支），不复刻单函数数百分支的写法。

## 已定决策

- 首轮里程碑：P0 + P1 + P2 底座先行，再用最小闭环验证。
- 模板资产：复用现有 117 条配置与图片起步，后续逐张替换为自采。
- 原始包与逆向产物已迁出仓库：`D:/AbelTomato_Files/Developer/External/elona-helper-reference/`。

## 待办（未实现，仅骨架）

- [ ] P0 geometry：`detect_viewport` 投影法 + 16:9 修正
- [ ] P0 transport：adb 查找（MuMu 自带 / PATH / 环境变量）、`wait_stable`
- [ ] P1 vision：`TM_CCORR_NORMED + mask` 与 `TM_CCOEFF_NORMED` 双路径
- [ ] P2 回放夹具：jsonl schema 定稿 + 断言器
- [ ] 校准界面保存 `config.json`（viewport / up / exit_point / serial）
