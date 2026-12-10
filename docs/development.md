# 开发与构建

本文档记录 Elona-Assistant 的开发环境、常用命令、模拟器与 ADB 准备、校准与自检流程、CI。项目背景见 `README.md`，分层与代码约定见 `docs/design/architecture.md`。

## 环境要求

- Windows 10/11。
- Python 3.12 及以上（`pyproject.toml` 的 `requires-python`）。
- MuMu 模拟器 + 游戏《伊洛纳》（以下流程以 MuMu 为准，其他模拟器只要能开 ADB 端口同样适用）。
- 运行依赖：`numpy`、`opencv-python`。文字读取是可选依赖：`rapidocr-onnxruntime`。

## 安装

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash；PowerShell 用 .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pip install -e ".[ocr]"  # 需要 OCR 时
```

`.[dev]` 包含 `pytest`、`ruff`。不装 OCR 依赖时 `elona.ocr.available()` 返回 `False`，感知层自动降级为纯模板识别。

## 常用命令

```bash
python -m pytest -q                 # 单测（契约测试）
python -m ruff check .              # 静态检查
python -m ruff format --check .     # 格式检查
python -m tools.selfcheck --list    # 校验模板配置与图片一一对应
python -m tools.calibrate           # 启动校准窗口
```

## 模拟器与 ADB

1. MuMu 设置里开启 ADB 调试，记下端口（本项目默认 `127.0.0.1:16416`）。
2. `adb` 查找顺序（`transport.find_adb`）：显式路径（`--adb`）→ `PATH` → MuMu 安装目录 → `ANDROID_HOME`。四项都找不到才报错。
3. 连接与验证：

```bash
adb connect 127.0.0.1:16416
adb devices            # 应看到 device 状态，而不是 offline/unauthorized
adb shell dumpsys window | grep mCurrentFocus   # 确认游戏在前台
```

- `transport.Adb.verify_game()` 在每次动作前校验前台 Activity，避免误点桌面或其他应用。
- 分辨率与窗口比例都随意：几何层每帧实测视口，画布按高度等比缩放（16:9 时 1600 宽，21:9 时约 2225 宽）。唯一要求是**横屏且不比 16:9 窄**——竖屏或异形窗口会直接报错。
- 注意：宽屏下模板分两类对位（左贴边 / 右贴边），换比例后务必跑一次校准与模板自检，确认两类都命中。
- 换模拟器、换分辨率或改过窗口比例后必须先跑一次校准，不要复用旧 `config.json`。

## 校准

```bash
python -m tools.calibrate
```

三步：截一张当前画面 → 拖动/点击确定游戏画面四角（或点"自动检测"跑投影法）→ 依次点方向键中心与"离开"按钮。结果写入仓库根目录 `config.json`（已 gitignore）。

- 自动检测失败时手动框四角；框完界面会把框叠加在截图上供确认。
- 校准结果按 adb serial 存一份，换串号要重新校准。
- 校准后立即跑一次模板自检，确认在该渲染下模板都能命中。

## 模板自检

```bash
python -m tools.selfcheck --frames path/to/frames --out hits.csv
python -m tools.selfcheck --list
```

- `--frames` 指向一批评测截图（也可以直接给 `runs/<name>/frames/`），逐张跑全量模板，输出每张模板的最高命中分。
- 分数表里低于模板 `threshold` 的标红，`<0.85` 视为高危：说明该渲染下这张模板基本失效，需要重新采集或调整 ROI。
- 游戏更新后第一件事就是跑这个，不要等挂机跑到一半才发现某一屏识别不出来。

## 录制与回放

```bash
# 录制：跑一轮真实流程，落盘到 runs/<name>/
python -m tools.record --name first-dungeon-run

# 回放：用当前代码重跑样本，逐帧比对 Observation 与动作
python -m tools.replay runs/first-dungeon-run --stop-on-diff
```

- 样本目录结构见 `docs/design/architecture.md` 的"录制格式"，`frames/` 存原始截图，`frames.jsonl` 存每帧 `obs` / `action`。
- 改阈值、改 ROI、改策略后都要跑回放；`ReplayReport.ok=False` 就是回归。
- `runs/` 已 gitignore。需要长期保留的样本挑小段（几十帧）另存，不要整盘塞进仓库。

## CI

GitHub Actions 在推送到 `main` 与针对 `main` 的 PR 上运行：`ruff check`、`ruff format --check`、`pytest`、模板资产一致性检查（`python -m tools.selfcheck --list`）。工作流见 `.github/workflows/ci.yml`。

- CI 只跑不需要模拟器的检查。任何依赖真实截图或 adb 的验证都在本机做，并把结论写进当天开发日志。
- 资产一致性检查必须留在 CI 里：改 `templates.json` 时漏图会让感知层在运行时才炸。

## 已知限制

- 只支持单实例单开。
- 未做代码签名与安装包；目前从源码跑。
- 模板资产来自逆向产物，只作自用参考，对外发布前需替换。
- OCR 依赖版本变动较大，`rapidocr-onnxruntime` 升级后要重跑一次文字区域的自检。
- OCR 区域短边不要低于 200px：实测同一帧顶部条带 1600×120 检出 0 条，放宽到 1600×200 检出 19 条，把薄条带放大 2/3/4 倍或上下补边都无效。区域偏小要改区域，不要指望后处理。
- 模型加载约 19s（首次调用），预热后单区域识别 1.6–3.2s，所以 `Vision.see` 默认不读文字，需要时显式传 `read_text=True`。
