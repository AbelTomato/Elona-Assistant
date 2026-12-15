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
python -m tools.mapread <png>       # 读一张图里的地宫列表（OCR）
```

## 模拟器与 ADB

1. MuMu 设置里开启 ADB 调试。本机 MuMu 12 在 `adb devices` 里显示为 `emulator-5554`；旧版端口 `127.0.0.1:16416` 在这种安装方式下连不上，别照抄。
2. `adb` 查找顺序（`transport.find_adb`）：显式路径（`--adb`）→ `ELONA_ADB` → `PATH` → MuMu 安装目录 → `ANDROID_HOME`。四项都找不到才报错。
3. 连接与验证：

```bash
adb devices            # 应看到 device 状态，而不是 offline/unauthorized
adb shell dumpsys activity activities | grep mResumedActivity   # 确认游戏在前台
```

- `transport.Adb.verify_game()` 在每次动作前校验前台 Activity，避免误点桌面或其他应用。
- 分辨率与窗口比例都随意：几何层每帧实测视口，画布按高度等比缩放（16:9 时 1600 宽，21:9 时约 2225 宽）。唯一要求是**横屏且不比 16:9 窄**——竖屏或异形窗口会直接报错。
- 注意：宽屏下模板分两类对位（左贴边 / 右贴边），换比例后务必跑一次校准与模板自检，确认两类都命中。
- 换模拟器、换分辨率或改过窗口比例后必须先跑一次校准，不要复用旧 `config.json`。

## 校准

```bash
python -m tools.calibrate        # 开窗口，自动预填 + 人工点改
python -m tools.calibrate --auto # 不开窗口，只打印检测结果
python -m tools.calibrate --auto --save  # 检测完直接写 config.json
```

窗口用 OpenCV highgui（本机托管 Python 没有 tkinter）：

| 操作 | 作用 |
|---|---|
| 左键单击 | 记当前步骤的点（依次是上方向键、离开键） |
| 按住拖框 | 重划视口（比例不合格会拒绝并保留原视口） |
| `R` | 重新截图 |
| `A` | 用模板重新预填点位 |
| `S` | 写 `config.json` |
| `Q` / `Esc` | 退出 |

流程：截图 → 自动定位视口（投影法）→ 自动预填方向键与离开键 → 人确认或补点 → 保存。

- 自动预填用 `dpad_up_arrow` 与 `exit_shortcut` 两条模板，过阈值才采用；分数一直显示在窗口底部，低于阈值就手点，不猜坐标。
- 窗口内文字只用 ASCII（Hershey 字体没有中文字形），中文提示在窗口标题与控制台。
- 校准结果写到仓库根目录 `config.json`（已 gitignore），**按 adb serial 分存**，换串号要重校。
- 点位存的是**画布逻辑坐标**（高 900、宽随比例），不是截图像素；换分辨率重跑一次视口检测即可，按键位置不变。
- 离开键可以留空（`exit_point: null`）：能存，但 `DeviceProfile.ready` 为假，开跑前应拦下来。
- 校准后跑一次模板自检，确认该渲染下模板都能命中。

串号不用手填：`adb devices` 里**恰好一台**在线设备时自动采用。0 台或多台直接报错并列出候选，避免把点击发到另一个模拟器上。

## 模板自检

```bash
python -m tools.selfcheck --frames path/to/frames --out hits.csv
python -m tools.selfcheck --list
```

- `--frames` 指向一批评测截图（也可以直接给 `runs/<name>/frames/`），逐张跑全量模板，输出每张模板的最高命中分。
- 分数表里低于模板 `threshold` 的标红，`<0.85` 视为高危：说明该渲染下这张模板基本失效，需要重新采集或调整 ROI。
- 游戏更新后第一件事就是跑这个，不要等挂机跑到一半才发现某一屏识别不出来。

## 采模板

补新界面（进本确认、自动战斗、结算、刷新警告）或游戏改版后重采时用这个，不用手扒截图：

```bash
# 不开窗（推荐）：抓一帧 → 看图定位按钮 → 给框裁草稿
python -m tools.harvest --phase battle --auto
python -m tools.harvest --phase battle --box 1440,960,1520,1040 --name auto_confirm

# 开窗（想自己拖框时）
python -m tools.harvest --phase battle --names auto_confirm

# 复核：草稿在该相所有帧上试分，给真/其它界面的分离度与建议阈值
python -m tools.harvest --review battle --truth 1,2
```

- `--auto` 抓一帧存 `<root>/<phase>/frames/frame_0001.png`，并留一张长边 1280 的 `preview_latest.png`（看图定位用），同时打印该相已知模板的命中分。
- `--box x1,y1,x2,y2` 是**截图设备像素**，不是逻辑像素。直接裁一条草稿，并留 `preview_<name>.png`（橙框=裁剪框、蓝框=实际搜索范围）。坐标换算和窗口共用 `build_draft`，两条路产物完全一致。
- `--frame` 指定来源帧，默认取最新一帧；`--name` 留空自动编号（`phase_a`、`phase_b`…）。
- **`--viewport x,y,w,h` 要和运行时用同一个**（模拟器就是 `0,0,2560,1080`，`config.json` 的 profile 里记着）。留空走 `detect_viewport`：它靠亮度找黑边，而模拟器截图底边有 23 px 黑条，会被当成黑边，逻辑宽从 2133 漂到 2180。按钮类模板只掉到 0.92 还看不出来，**长文字模板直接掉到 0.46**（2026-12-14 实测：`refresh_done` 在错尺度上 0.449，钉死视口后 1.000）。草稿一旦按错的尺度存盘，并进资产后真机永远认不出来，`--review` 里还会显得"区分度很好"（因为错的尺度下全帧都没命中）。
- 抓帧多抓几次就有了对照帧——复核靠的就是"别的界面帧上分数要低"。
- 裁剪在**逻辑画布**上做（和 `Frame.logical_gray` 同尺度），再做一次收紧：框内按边缘能量投影收掉多余背景。收得太狠（<原框 35%）、背景全平、框小于 12 逻辑像素，一律回退原框——宁可不裁也不裁歪。
- `search` 是裁剪框外扩 60 逻辑像素，容忍场景内位移。越出 1600 的框按 `extra_w` 左移回资产空间，`_roi` 展开后仍覆盖原位（贴右、居中两种对位都成立）。
- `off=` 是按钮**邻域**（1.5 个按钮身位）内除真位置外的最高分，屏蔽范围按模板长边走。偏高说明附近还有长得像的图标（一排「确认」就是典型），拿它当证据会指错按钮——换框，别指望调阈值。注意它**不是**在 `search` 里算的：`_roi` 会无条件拉宽 `extra_w`（21:9 下 625px），那个宽 ROI 会把隔壁按钮算进来。
- 复核一定要给 `--truth`（真界面帧序号）。不给就全部算真，只能报最低分，算不出分离度。
- 复核退出码：`0` 出了建议阈值、`1` 有模板区分度不足、`2` 草稿或帧有问题。
- **草稿不写 `assets/templates.json`**：那里是上过验证表的资产，工具自动追加等于放未校验数据进生产索引。确认后把图和条目并进资产表，再跑 `selfcheck` 与 `replay`。
- `runs/harvest/` 已 gitignore。

## 刷新确认框采集

刷新链路（`policy._refresh_entry` → `_refresh_warning`）只把确认框叫出来就 `pause`——刷新次数不可逆，确认键留给人。停下时那张截图就是采集样本：

```bash
# 跑一轮，它会停在刷新确认框；然后
python -m tools.refresh                        # 取 runs/evidence 里最新一次留证
python -m tools.refresh --evidence runs/evidence/20261213-194500-pause
python -m tools.refresh --screen runs/_probe/shot.png --viewport 0,0,2560,1080
```

- 锚点：先认 `refresh_warning`（"世界地图有尚未挑战的地宫，你确定要…"），没有就退到 `refresh_title_north` / `refresh_title`（南北两座神像的面板标题）；都不到 0.80 直接报错，不会瞎裁。
- 对话框范围：按标题下方展开 320 逻辑像素（实测标题 y398、按钮 y599–682，正好套住「取消/确认」）。**别展开太多**：地图右下角那两个刷新/列表按钮在 y760 以下，带进来会污染候选表（第一版展开 430 就是这样，候选里混进了两颗）。
- 产出三样：整帧进 `runs/harvest/refresh/frames/`（`--review` 直接能评）、`dialog.png` + `preview_dialog.png`、框内**绿色按钮候选**（HSV H33–52 / S≥90 / V≥60，连通块面积 ≥1200）。
- 候选按**截图设备像素**打印，可直接喂 `python -m tools.harvest --box …`，末尾会把命令拼好。
- 视口默认取留证里记的那个（中途重检测会让坐标整帧漂，回放必须钉死）；`--ocr` 可顺带把对话框里的字读出来。
- 同样**不写 `assets/templates.json`**。确认按钮合并前必须跑 `--review refresh --names refresh_confirm --truth 2` 看过分离度。
- 真机采到的记录（2026-12-13）：绿「确认」170×80，确认框帧 1.000、神像面板帧 0.329，看着很干净；但一放到 `runs/harvest/battle/frames/frame_0001.png`（自动战斗窗口）上就有 **0.888**——同一个绿按钮在多个对话框里复用，像素分不开。所以它只留在草稿目录，**不进资产、不进 `CONFIRMS`**；区分只能靠「这是哪个框」（标题模板）来做，不能靠按钮长相。

## 地宫列表读取

列表在大世界**右上角小地图**点开后的世界地图右栏。先截图，再跑：

```bash
adb exec-out screencap -p > runs/_probe/worldmap.png
python -m tools.mapread runs/_probe/worldmap.png              # 默认区域（随居中面板平移）
python -m tools.mapread runs/_probe/worldmap.png --raw        # 连 OCR 原文一起打印，校准用
python -m tools.mapread runs/_probe/worldmap.png --box 1576,180,1836,665 --save list.png
```

- `--box` 是**逻辑坐标**（画布高 900、宽随比例），不是截图像素。不给就用 `elona.dungeon.LIST_BOX`（资产空间 1600 宽）并按 `extra_w // 2` 平移；21:9 下实际是 `(1576,180)-(1836,665)`。
- 读出来不对先看 `--raw`：是区域偏了，还是字被读错。区域短边低于 200px 时 OCR 基本检不出字，工具会提示——改区域，别指望放大后处理。
- 识别前会**放大 2 倍再反相**（白字灰底直接读会丢行），这是固定流程，不用手动加参数。
- 主循环要读列表就必须装 OCR 依赖：`python -m tools.run` 启动时会检查，没装会打印提示，map 相只能靠模板走老路（读不到列表时一律 `wait`）。
- 只认 `<名称>难度<数字>`。读不清的行原样进 `unreadable`（`dungeon:<原文>`），工具不猜名称、不猜难度。
- 退出码：`0` 全部行读清、`1` 有读不清的行或一条都没读到、`2` 图/配置/OCR 有问题。
- 目前**没有**"整表读完了"的判据：OCR 漏掉一整行时不会报错。所以它只回答"读到的行可信吗"，不回答"有没有漏行"。

## 录制与回放

```bash
# 录制：手动玩，按间隔抓帧（P3 有策略后同一条命令会带上动作）
python -m tools.record --name 2026-12-10-city --interval 1.0
python -m tools.record --name dungeon --phase enter --max-frames 200

# 回放：用当前代码重跑样本，逐帧比对 Observation 与动作
python -m tools.replay runs/first-dungeon-run --stop-on-diff
python -m tools.replay runs/first-dungeon-run --limit 20      # 先看前 20 帧
python -m tools.replay runs/first-dungeon-run --assets /tmp/assets-new   # 对比另一套阈值
```

- `--phase` 决定查哪些模板：默认 `unknown` 走 `PROBE` 兜底（6 条），单帧约 1.4s；指定六相之一会查该相的子集，慢一些但读数更全。
- `Ctrl+C` 结束；`meta.json` 会补 `frames` / `complete` / `ended`。中途崩溃的样本 `complete=false`，回放时能识别。
- 视口定位失败的帧（加载中/黑屏）直接跳过并计数，不录空帧也不猜坐标；跳过次数会在结束时打印。
- 同名目录已有内容会拒绝，除非显式 `--overwrite`。
- 回放退出码：`0` 全一致、`1` 有差异/有错误、`2` 样本或资产有问题。CI 里直接看退出码即可。
- 比对口径写死在 `elona/replay.py`：分数差 <0.005 放过、命中框必须逐像素相同、视口四边差 ≤2px 放过、`ts` 不比、动作只比 `kind/point/end/ms`（不比 `note`）。
- 回放默认**用样本里存的视口**（`meta.viewport`），只有显式 `--recheck-viewport` 才逐帧重检测。原因见下一条。
- 视口不要逐帧检测。检测靠亮度找黑边，暗场景的底边会被判成黑边：同一局里测出过 `2559±1 × 1034/1051/1080` 三个值，差异全是噪声。录制时同样优先用 `config.json` 的存档视口，`--viewport x,y,w,h` 可临时覆盖，两者都没有才逐帧检测。
- 要验几何改动（换分辨率、改 `Frame` 换算）时给 `--recheck-viewport`，它会把真实漂移暴露成 `hits.*` 的框位移。
- 录制时读过文字的帧，回放也照着读（`read_text = bool(记录里的 words)`），否则 words 必然一边空一边有。
- 样本目录结构见 `docs/design/architecture.md` 的"录制格式"，`frames/` 存原始截图，`frames.jsonl` 存每帧 `obs` / `action`。
- 改阈值、改 ROI、改策略后都要跑回放；`ReplayReport.ok=False` 就是回归。
- `runs/` 已 gitignore。需要长期保留的样本挑小段（几十帧）另存，不要整盘塞进仓库。

## 主循环

```bash
# 先只看不点：确认它认得清、算得对（改完阈值/策略必跑）
python -m tools.run --dry-run --steps 30

# 真跑：每步截图 → 决策 → 点击，间隔 800ms
python -m tools.run --steps 200 --interval 800

# 限时跑，午休挂一会儿
python -m tools.run --seconds 1800 --rounds 5

# 从地牢里接着跑（当前相不是 map 时指定）
python -m tools.run --phase enter --steps 50

# 续跑：已经选好地宫、断在找入口
python -m tools.run --phase map --picked 2398 --steps 50

# 续跑：断在挂机中（本轮自动战斗已开，不再点左侧交叉剑）
python -m tools.run --phase enter --started --steps 50
```

- 刷新确认框弹出后策略会 `pause` 留证（刷新次数不可逆，确认键留给人）。人工点「确认」后，从震动提示续跑 `--phase refresh`；若提示也手动关掉了，用 `--phase ferry` 走「设施传送书 → 家园 → 出口」链路，走完自动回到 `map` 读新列表。

- `--dry-run` 输出里的「假想点击 N 次」是真点过的次数为零，别当成动过手。
- 退出码：`0` 跑到步数/时限为止（含 dry-run）、`1` 策略叫停（`pause`/`abort`）、`2` 设备或资产有问题。CI 只看退出码。
- **被叫停时自动留证**：`runs/evidence/<时间戳>-<停因>/` 下有 `screen.png` 与 `state.json`（当时的 hits / flags / unreadable / action / 计数器）。复盘先看这张图，别猜。
- 到步数或时限的**正常收尾不留证**，否则挂一会儿就攒一堆截图。
- 视口只定一次：`--viewport` → `config.json` 的 `profiles[serial].viewport` → 首帧检测。之后一律复用，中途不重检测。
- 每步都重新截图、重新识别。别指望它"记得上一帧的坐标"——那正是猜。
- 单步耗时 2~4s（截图 + 该相模板匹配），`--interval` 是最小间隔不是固定睡眠，识别慢的时候不会额外拖。
- `pause` / `abort` / 异常一律立刻停，不会"再试一次"。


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
- 地宫列表只保证"读到的行可信"，不保证"没漏行"：缺行槽检测，OCR 漏一整行时不会报 `unreadable`。刷新前要整表核对，得先补这一层。
