# Git 规范

本文件约定 Elona-Assistant 仓库的分支、提交、标签、PR 和提交前检查。涉及 `commit`、`push`、`tag`、PR 的操作前先读这里。项目背景见 `README.md`，开发命令见 `docs/development.md`。

## 分支

- `main` 是唯一长期分支，历史保持线性，不使用 merge commit。
- 小改动（文档、单点修复、版本号调整）可直接提交到 `main`。
- 涉及新功能、多文件重构或需要评审的改动，使用短生命周期分支，命名为 `<type>/<简短主题>`，例如 `feat/viewport-detect`、`fix/mask-threshold`，合并后删除。
- 分支基于最新 `main`；同步上游用 `git rebase origin/main`，不要用 `git merge main` 制造合并提交。

## 提交信息

格式：

```text
<type>(<scope>): <subject>

<body>
```

- `type` 取值：`feat`、`fix`、`docs`、`style`、`refactor`、`perf`、`test`、`build`、`ci`、`chore`、`revert`。
  - `feat`：新增功能；`fix`：修复缺陷；`docs`：仅文档；`style`：仅格式（含 ruff format）；`refactor`：不改变行为的重构；`perf`：性能；`test`：测试；`build`：依赖或构建配置；`ci`：workflow；`chore`：杂项维护。
- `scope` 可选，小写，取模块名，例如 `geometry`、`transport`、`vision`、`ocr`、`record`、`assets`、`ci`、`docs`。
- `subject` 用英文祈使句，首字母小写，不以句号结尾，不超过 72 个字符。
- `body` 与 `subject` 之间空一行，说明"为什么改"和"影响范围"，不要逐条复述 diff。
- 破坏性变更使用 `feat!:` / `fix!:`，或在 body 中写 `BREAKING CHANGE:`。
- 提交信息用英文；开发日志、实施计划和 `docs/` 正文用中文。

## 提交粒度

- 一个提交只做一件事；功能改动与无关的格式化不要混在一起，纯格式化单独用 `style:`。
- 代码与其直接相关的文档（实施计划、开发日志）放在同一提交或紧随其后的提交。
- 不提交运行产物与本地文件：`runs/`、`config.json`、`*.log`、`__pycache__/`、`.venv/`、`dist/`、`build/`。
- 换行符由 `.gitattributes` 固定为 LF（`* text=auto eol=lf`），不要依赖本机 `core.autocrlf`。
- 只暂存本任务涉及的文件，不要用 `git add -A` 扫入无关改动。
- 模板图是二进制资产：整批替换时单独一个提交，不要与代码改动混提。

## 提交前检查

按改动范围执行，通过后再提交：

- Python：`python -m pytest -q`、`python -m ruff check .`、`python -m ruff format --check .`。
- 空白与冲突标记：`git diff --check`。
- 资产一致性：改动 `assets/templates.json` 时跑 `python -m tools.selfcheck --list`，确认每条配置都有对应图片。
- 提交前用 `git status`、`git diff --staged` 确认没有误加入的截图、录制样本、密钥或本机路径。

## 版本与标签

- 版本以 `pyproject.toml` 的 `project.version` 为准。
- 标签格式为 `vX.Y.Z`，必须与 `pyproject.toml` 一致。
- 当前不发布安装包，标签只用于标记可用节点；一旦对外分发，标签含义与产物必须写进 `docs/releases/<标签>.md`。
- 已公开的标签不移动、不重打、不删除；发现问题时发布补丁版本。

## Pull Request

- 标题遵循提交信息规范。
- 描述至少包含：变更内容、验证方式与结果、风险与回滚方式。
- 目标分支为 `main`，CI 全部通过后再合并；优先 squash 或 rebase，保持线性历史。
- 单人仓库也可以走 PR：涉及感知阈值、录制格式这类难回退的改动时强制走 PR，留一份可追溯的验证记录。

## 禁止事项

- 禁止对 `main` 执行 `git push --force`，禁止强推已公开的标签。
- 禁止改写已推送的提交历史（`--amend`、已推送分支的 `rebase`）；需要修正时追加新提交。
- 禁止用 `--no-verify` 跳过钩子；钩子失败先修根因。
- 禁止提交逆向产物、原始安装包、授权文件，以及包含本机绝对路径或模拟器账号的截图与日志。
- 禁止把 `D:/AbelTomato_Files/Developer/External/elona-helper-reference/` 的内容复制进仓库。

## Agent 执行约定

- 涉及 `commit`、`push`、`tag`、PR 前，先读本文件。
- 不要自动提交或推送，除非用户明确要求。
- 提交信息按上述规范用英文书写；完成后按项目规则补当天的开发日志。
