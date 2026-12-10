# 项目开发规则

## 文档位置

- 项目文档统一存放在 `docs/`。
- 开发日志统一存放在 `docs/development-logs/`。
- 实施计划统一存放在 `docs/execution-plans/`。
- 设计规范统一存放在 `docs/design/`。
- 新增文档时放入上述目录，不要在项目根目录散落文档（`README.md` 除外）。

## 文档索引

按任务需要加载，不要一次性全读：

- `README.md`：项目背景与功能基本介绍。
- `docs/development.md`：开发环境、常用命令、ADB/模拟器准备、校准与自检、打包、CI。涉及运行、构建、依赖时加载。
- `docs/git-conventions.md`：分支、提交信息、提交前检查、版本标签、PR 和禁止事项。涉及 `commit`、`push`、`tag`、PR 时加载。
- `docs/design/architecture.md`：分层职责、坐标与录制契约、降级链、模板资产来源。改代码前先看这一份。
- `docs/execution-plans/`：实施计划，开始任务前查看相关计划恢复上下文。
- `docs/development-logs/`：按日期归档的开发日志，查看最近记录恢复上下文。

## README 维护

- 默认不修改 `README.md`；只有用户明确要求修改时才动它。
- `README.md` 只负责项目背景、功能概览、技术栈、平台状态与文档入口，不写开发命令、依赖安装、CI 与发布流程。
- 开发类内容写入 `docs/`：环境与命令放 `docs/development.md`，架构与约定放 `docs/design/`，进度与决策放实施计划和开发日志。
- 功能发生变化时，先更新 `docs/`，不要顺手改 README。

## 本机环境与工具链

- Windows 原生开发；命令默认用 Git Bash（`bash`），涉及注册表、进程、服务时用 PowerShell。
- Python `>= 3.12`。本机当前解释器由 WorkBuddy 托管（`3.13.x`），无系统级 Python 依赖约定。
- 运行时依赖：`numpy`、`opencv-python`。文字读取是可选 extra：`rapidocr-onnxruntime`。
- 开发依赖：`pytest`、`ruff`。安装：`python -m pip install -e ".[dev]"`。
- 提交前必须通过：`python -m pytest -q`、`python -m ruff check .`、`git diff --check`。
- 模拟器：MuMu，ADB 目标 `127.0.0.1:16416`。不把 `adb.exe`、模拟器安装目录写进仓库。
- 原始安装包与逆向产物在仓库外：`D:/AbelTomato_Files/Developer/External/elona-helper-reference/`。仓库只保留自研代码与模板资产。

## 代码约定（本仓库硬约束）

- **坐标**：业务代码只用 1600×900 逻辑坐标。像素换算只允许出现在 `elona/geometry.py` 的 `Frame` 中，禁止在策略层写死截图像素。
- **分层**：感知只产 `Observation`，策略只吃 `Observation` 出 `Action`，执行只做动作。三层不共享全局状态。
- **录制**：写盘存**原始截图**，不存归一化图。视口算法改动后历史样本必须仍然可用。
- **失败**：识别不到就走降级链（换模板 → 放宽阈值 → 重截一帧 → 暂停留证）。不猜、不盲点、不吞异常。
- **主链路不接 LLM**：决策必须是确定性算法，保证可回放、可断言。语言模型最多作为离线辅助，不进入运行时。
- **输入手段**：只用 ADB（`screencap`、`input tap|swipe|drag`）。不读游戏内存、不注入进程、不模拟 Windows 键鼠。
- **资产**：`assets/templates/` 下的模板图来自逆向产物，仅作自用参考；对外发布前必须替换为自采素材。

## 开发日志

- 按日期归档，每天一个 `YYYY-MM-DD.md`，同一天的记录追加到同一个文件，按时间顺序排列。
- 写入前先获取当前本地时间，用它确定日志文件日期与记录时间。
- 第一行固定格式：`#YYYY-MM-DD开发日志`。
- 每条记录的小节标题格式：`## ##hh:mm:ss-xxxxx`（24 小时制，`xxxxx` 是简短主题）。
- 内容只保留恢复上下文所需的信息：目标、已完成的修改、验证结果、当前状态、阻塞项、下一步。不要粘贴完整代码或冗长过程。

## 实施计划

- 计划存放在 `docs/execution-plans/`，文件名说明任务，建议 `<YYYY-MM-DD>-<主题>.md`。
- 计划至少包含：目标、背景与现状、范围、实施步骤、涉及文件、验证方式、风险与回滚、完成标准。
- 执行过程中同步更新状态与步骤进度；重要进展同时写入当天开发日志。
- 新建计划参考 `docs/execution-plans/TEMPLATE.md`。

## 工作约定

- 开始工作前先看相关实施计划与最近两天的开发日志，恢复上下文。
- 涉及 `commit`、`push`、`tag` 或 PR 前，先读 `docs/git-conventions.md` 并按其执行。
- 结束工作前确认文档、代码、日志三者状态一致；有实质进展就补当天日志。
