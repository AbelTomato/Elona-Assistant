"""回放：同一份样本，离线重跑感知与策略，和录制时的结果比对。

两种用法：
- 回归：改阈值、改 ROI、改策略后，确认行为没有意外变化（diff 出具体帧和具体项）。
- 调参：不给策略，只重跑感知，看每帧分数往哪边动了。

比对口径写死在本模块，调用点不得放宽：

- 分数差小于 `score_tol` 视为一致；命中框必须逐像素相同（同图同代码应当完全复现）。
- `ts` 不比：`Vision.see` 每次取当前时间，天然不同。
- 动作只比 `kind / point / end / ms`，不比 `note`：note 是给人看的诊断文本，
  改句话不该算行为回归。
- 视口四边偏差不超过 `viewport_tol` 放过：投影法本身有 1px 抖动，报警没有意义。

回放重跑**整条感知链**，包括视口检测——样本存的是原始截图而不是归一化图，
就是为了让几何算法的改动也能被这套回放抓到。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .geometry import Frame, GeometryError, Viewport
from .models import Action, Observation
from .record import RecordError, load_sample, read_frame, templates_digest
from .vision import Templates, Vision

DEFAULT_ASSETS = Path("assets")
SCORE_TOL = 0.005
VIEWPORT_TOL = 2
SUMMARY_LINES = 20


def brief_action(action: Action | None) -> str:
    """动作的一行摘要，给 diff 和日志用。"""
    if action is None:
        return "无动作"
    if action.kind == "tap":
        return f"tap {action.point}"
    if action.kind == "swipe":
        return f"swipe {action.point}→{action.end} {action.ms}ms"
    return f"{action.kind} {action.ms}ms" if action.ms else action.kind


def _action_key(action: Action | None) -> tuple | None:
    """参与比对的字段；`note` 故意不在里面。"""
    if action is None:
        return None
    return (action.kind, action.point, action.end, action.ms)


def _fmt(value: object) -> str:
    if value is None:
        return "无"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(str(v) for v in value) + ")"
    return str(value)


def _words_brief(words: list) -> str:
    text = " ".join(w.text for w in words)
    if len(text) > 28:
        text = text[:28] + "…"
    return f"{len(words)} 词「{text}」" if words else "0 词"


@dataclass(frozen=True, slots=True)
class Mismatch:
    """一帧里的一处不一致。`kind` 决定分类：hits / words / flags / unreadable / viewport / action。"""

    kind: str
    item: str = ""
    recorded: object = None
    replayed: object = None

    def __str__(self) -> str:
        head = f"{self.kind}.{self.item}" if self.item else self.kind
        if self.recorded is None and self.replayed is None:
            return head
        return f"{head}: {_fmt(self.recorded)} → {_fmt(self.replayed)}"


@dataclass
class FrameDiff:
    index: int
    recorded_action: Action | None = None
    replayed_action: Action | None = None
    mismatches: list[Mismatch] = field(default_factory=list)

    @property
    def same(self) -> bool:
        return not self.mismatches


@dataclass
class ReplayReport:
    sample: Path
    frames: int = 0
    matched: int = 0
    compared_actions: int = 0
    diffs: list[FrameDiff] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    digest_recorded: str = ""
    digest_current: str = ""

    @property
    def ok(self) -> bool:
        return not self.diffs and not self.errors

    @property
    def mismatch_count(self) -> int:
        return sum(len(d.mismatches) for d in self.diffs)

    def summary(self, *, lines: int = SUMMARY_LINES) -> str:
        head = (
            f"样本 {self.sample.name}：{self.frames} 帧｜一致 {self.matched}｜"
            f"差异 {len(self.diffs)} 帧｜错误 {len(self.errors)}"
        )
        if self.compared_actions:
            head += f"｜比对动作 {self.compared_actions} 帧"
        out = [head]
        out += [f"  ! {w}" for w in self.warnings]
        out += [f"  × {e}" for e in self.errors]

        shown = 0
        for diff in self.diffs:
            for mismatch in diff.mismatches:
                if shown >= lines:
                    break
                out.append(f"  帧 {diff.index}: {mismatch}")
                shown += 1
            if shown >= lines:
                break
        if self.mismatch_count > shown:
            out.append(f"  …另有 {self.mismatch_count - shown} 处未列出")

        if self.ok:
            out.append("结论：一致。")
        else:
            out.append(f"结论：{self.mismatch_count} 处不一致、{len(self.errors)} 处错误。")
        return "\n".join(out)


def compare_observations(
    recorded: Observation,
    replayed: Observation,
    *,
    score_tol: float = SCORE_TOL,
    viewport_tol: int = VIEWPORT_TOL,
) -> list[Mismatch]:
    """逐项比对两次 `Observation`。顺序固定，便于 diff 和测试断言。"""
    out: list[Mismatch] = []

    old_vp, new_vp = recorded.viewport, replayed.viewport
    if len(old_vp) == len(new_vp) and any(
        abs(a - b) > viewport_tol for a, b in zip(old_vp, new_vp, strict=True)
    ):
        out.append(Mismatch("viewport", "", old_vp, new_vp))

    for name in sorted(set(recorded.hits) | set(replayed.hits)):
        old = max(recorded.hits.get(name, []), key=lambda h: h.score, default=None)
        new = max(replayed.hits.get(name, []), key=lambda h: h.score, default=None)
        if old is None:
            out.append(Mismatch("hits", name, None, new.score))
        elif new is None:
            out.append(Mismatch("hits", name, old.score, None))
        elif abs(old.score - new.score) > score_tol:
            out.append(Mismatch("hits", name, old.score, new.score))
        elif old.box != new.box:
            # 分数稳但位置挪了：多半是 ROI 或模板尺寸改过，比分数漂移更该查
            out.append(Mismatch("hits", name, old.box, new.box))

    old_words = [(w.text, w.box) for w in recorded.words]
    new_words = [(w.text, w.box) for w in replayed.words]
    if old_words != new_words:
        out.append(
            Mismatch("words", "", _words_brief(recorded.words), _words_brief(replayed.words))
        )

    for flag in sorted(set(recorded.flags) | set(replayed.flags)):
        old, new = recorded.flags.get(flag), replayed.flags.get(flag)
        if old != new:
            out.append(Mismatch("flags", flag, old, new))

    for item in sorted(set(recorded.unreadable) ^ set(replayed.unreadable)):
        out.append(
            Mismatch("unreadable", item, item in recorded.unreadable, item in replayed.unreadable)
        )

    return out


def replay_sample(
    dir: Path,
    *,
    policy: Callable[[Observation], Action] | None = None,
    stop_on_diff: bool = False,
    vision: Vision | None = None,
    assets: Path = DEFAULT_ASSETS,
    limit: int | None = None,
    score_tol: float = SCORE_TOL,
    recheck_viewport: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> ReplayReport:
    """重跑一个样本目录。

    不给 `policy` 时只重跑感知，用于模板调参；给了就顺带比对动作。`policy` 约定是
    纯函数 `Observation -> Action`，需要上下文就用 `functools.partial` 绑进去。
    `vision` 可注入（测试或换资产）；不给时按 `assets` 现装一套。

    视口默认取 meta 里的存档值。逐帧重检测虽然能捕获几何改动，但检测靠亮度找黑边，
    暗场景会被判小（同一局内测出过 1034 和 1080），差异全是噪声。要验几何就显式
    给 `recheck_viewport=True`。
    """
    root = Path(dir)
    meta, records = load_sample(root)  # 目录本身不对就抛，谈不上回放
    report = ReplayReport(sample=root)
    report.digest_recorded = str(meta.get("templates_sha256", ""))
    report.digest_current = templates_digest(assets)
    if vision is None:
        vision = Vision(Templates(assets).load())

    pinned: Viewport | None = None
    raw_view = meta.get("viewport")
    if not recheck_viewport and isinstance(raw_view, dict):
        try:
            pinned = Viewport(**{k: int(raw_view[k]) for k in ("x", "y", "w", "h")})
        except (KeyError, TypeError, ValueError):
            report.warnings.append(f"样本视口无法解析（{raw_view}），改回逐帧检测")
            pinned = None

    if limit is not None:
        records = records[:limit]
    total = len(records)

    if meta.get("complete") is False:
        report.warnings.append("样本不完整（meta.complete=false），末帧之后可能还缺数据")
    if report.digest_recorded and report.digest_current:
        if report.digest_recorded != report.digest_current:
            report.warnings.append(
                f"模板表已变：录制 {report.digest_recorded} → 当前 {report.digest_current}，"
                "分数差异可能只是阈值改动"
            )
    if policy is None and any(r.get("action") for r in records):
        report.warnings.append("样本里有动作但没给策略：本次只比感知，动作未比对")

    for done, record in enumerate(records, 1):
        report.frames += 1
        index = int(record.get("index") or done)
        recorded: Observation = record["obs"]
        try:
            frame = Frame.capture(read_frame(root / record["frame"]), pinned)
        except (RecordError, GeometryError) as exc:
            report.errors.append(f"帧 {index}: {exc}")
            if progress:
                progress(done, total)
            continue

        # 录制时读过文字就照着读：否则 words 必然一边空一边有，报的全是假差异
        try:
            fresh = vision.see(frame, phase_hint=recorded.phase, read_text=bool(recorded.words))
        except Exception as exc:  # noqa: BLE001 —— 一帧识别炸了不能带走整段回放
            report.errors.append(f"帧 {index}: 识别失败：{exc}")
            if progress:
                progress(done, total)
            continue

        mismatches = compare_observations(
            recorded, fresh, score_tol=score_tol, viewport_tol=VIEWPORT_TOL
        )

        action_old = record.get("action")
        action_new: Action | None = None
        if policy is not None:
            try:
                action_new = policy(fresh)
            except Exception as exc:  # noqa: BLE001
                report.errors.append(f"帧 {index}: 策略抛错：{exc}")
                if progress:
                    progress(done, total)
                continue
            report.compared_actions += 1
            if _action_key(action_old) != _action_key(action_new):
                mismatches.append(
                    Mismatch("action", "", brief_action(action_old), brief_action(action_new))
                )

        if mismatches:
            report.diffs.append(
                FrameDiff(
                    index=index,
                    recorded_action=action_old,
                    replayed_action=action_new,
                    mismatches=mismatches,
                )
            )
            if stop_on_diff:
                report.frames = done
                if progress:
                    progress(done, total)
                break
        else:
            report.matched += 1
        if progress:
            progress(done, total)

    return report
