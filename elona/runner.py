"""执行循环：感知 → 策略 → 动作，带节流、超时、暂停留证。

三条硬规则，都是前面踩坑换来的：

1. **每步重新截图**。策略是纯函数、只吃当帧 `Observation`；沿用上一帧的坐标就是
   "猜"，而游戏画面每帧都在动（人物走动、动画、弹窗）。
2. **视口只在开头定一次**。`detect_viewport` 靠亮度找黑边，暗场景会把底边当成黑边
   判小（同一局同一窗口测出过 1080 / 1051 / 1034 三个值）。中途重检测会让所有坐标
   整帧漂，所以这里首帧定死、后续复用。
3. **`pause` / `abort` 立刻停并留证**。高层副本次数不可逆，宁可停下来等人看截图，
   也不"再试一次"。

动作坐标是逻辑坐标（1600×900 资产空间），点击前用 `Frame.to_device` 换成截图
像素——这一步必须每帧算，视口一变就对不上。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .geometry import Frame, GeometryError, Viewport, detect_viewport
from .models import Action, Observation
from .policy import LOCATORS, PhaseCtx, Step
from .policy import step as policy_step
from .transport import AdbError
from .vision import TemplateError, Vision

DEFAULT_INTERVAL_MS = 800
# 进本/换图的加载黑屏最多等这么多帧，超过就当异常（防止游戏崩在黑屏里空转）
BLANK_LIMIT = 20
DEFAULT_EVIDENCE_DIR = Path("runs/evidence")

# 停止原因。`done` 只出现在"跑够了"的正常结束上；被拦下来的一律带证据目录。
STOP_DONE = "done"
STOP_PAUSE = "pause"
STOP_ABORT = "abort"
STOP_LIMIT = "limit"
STOP_ERROR = "error"


@dataclass(frozen=True, slots=True)
class Limits:
    """跑多久、跑几步的闸门。0 表示不限。

    `interval_ms` 是每步之间的**最小**间隔（扣掉步内耗时），不是固定睡眠——识别
    本身就要 0.5~1.5s，再无条件睡 800ms 会让一轮变慢一倍。
    """

    interval_ms: int = DEFAULT_INTERVAL_MS
    max_steps: int = 0
    max_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Turn:
    """一步的记录：哪个相、做了什么、走到哪。"""

    index: int
    phase: str
    action: Action
    phase_after: str
    stall: int
    rounds: int
    auto_started: bool
    dungeon_picked: bool = False
    seconds: float = 0.0


@dataclass
class RunReport:
    turns: list[Turn] = field(default_factory=list)
    stopped: str = STOP_DONE
    note: str = ""
    evidence: Path | None = None
    seconds: float = 0.0
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return self.stopped in {STOP_DONE, STOP_LIMIT}

    def summary(self) -> str:
        taps = sum(1 for t in self.turns if t.action.kind == "tap")
        phases = sorted({t.phase for t in self.turns})
        # dry-run 一次都没真点，写"点击 N 次"会让人以为动过手
        verb = "假想点击" if self.dry_run else "点击"
        head = (
            f"{len(self.turns)} 步 / {self.seconds:.1f}s / {verb} {taps} 次 / "
            f"经过 {','.join(phases) or '-'} / 停因 {self.stopped}"
        )
        if self.note:
            head += f"（{self.note}）"
        if self.evidence is not None:
            head += f"\n证据目录：{self.evidence}"
        return head


class Runner:
    """把 `Adb` + `Vision` + 策略串起来。可注入时钟与睡眠，测试里不真睡。"""

    def __init__(
        self,
        adb,
        vision: Vision,
        *,
        limits: Limits | None = None,
        ctx: PhaseCtx | None = None,
        viewport: Viewport | None = None,
        dry_run: bool = False,
        evidence_dir: Path | None = DEFAULT_EVIDENCE_DIR,
        clock=time.monotonic,
        sleep=time.sleep,
        on_turn=None,
    ) -> None:
        self._adb = adb
        self._vision = vision
        self._limits = limits or Limits()
        self._ctx = ctx or PhaseCtx()
        # 给了就钉死，不给就首帧检测一次
        self._viewport = viewport
        self._dry_run = dry_run
        self._evidence_dir = evidence_dir
        self._clock = clock
        self._sleep = sleep
        self._on_turn = on_turn

    # ---------- 主循环 ----------

    def run(self) -> RunReport:
        started = self._clock()
        report = RunReport(dry_run=self._dry_run)
        ctx = self._ctx
        image: np.ndarray | None = None
        obs: Observation | None = None
        step: Step | None = None
        reason = ""
        blank = 0

        try:
            while True:
                stop = self._limit_reached(report, started)
                if stop is not None:
                    report.stopped = stop
                    reason = report.note  # _limit_reached 已经把具体原因写进去了
                    break

                t0 = self._clock()
                image = self._adb.screenshot()
                if self._viewport is None:
                    # 首帧定死：之后所有坐标都按它换算，不再重检测
                    self._viewport = detect_viewport(image)
                try:
                    frame = Frame.capture(image, self._viewport)
                except GeometryError:
                    # 进本/换图的加载黑屏不是故障：等下一帧再看。连续黑太久才当异常，
                    # 否则一次传送就把整个循环停掉。
                    blank += 1
                    if blank > BLANK_LIMIT:
                        raise
                    self._sleep(max(0.2, self._limits.interval_ms / 1000))
                    continue
                blank = 0
                # 右贴边点位（小地图）要按画布余量平移，必须在决策之前填好，
                # 否则首帧 extra_w=0，第一步会点到画面中间去
                ctx = replace(ctx, extra_w=frame.extra_w)

                # 两种 OCR 都很贵，按上一帧的证据开关：入口标签扫一片可玩区域实测 12s，
                # 地宫列表一次 12–19s。两者互斥——列表只在世界地图开着时存在，「难度 xxxx」
                # 只在大世界/地里出现。另外大世界地图一弹确认框，列表就不参与决策了，
                # 那几帧别再重读；进本加载那几帧（`entering`）读入口也没用。
                on_map = obs is not None and (
                    obs.flags.get("world_map_open", False) or obs.find("refresh_button") is not None
                )
                dialog_up = obs is not None and obs.find("worldmap_confirm") is not None
                obs = self._vision.see(
                    frame,
                    phase_hint=ctx.phase,
                    also=LOCATORS if ctx.dungeon_picked else (),
                    read_list=on_map and not dialog_up,
                    read_entrance=ctx.dungeon_picked and ctx.entering == 0 and not on_map,
                )
                step = policy_step(obs, ctx)
                action = step.action

                turn = Turn(
                    index=len(report.turns),
                    phase=ctx.phase,
                    action=action,
                    phase_after=step.phase,
                    stall=step.stall,
                    rounds=step.rounds,
                    auto_started=step.auto_started,
                    dungeon_picked=step.dungeon_picked,
                    seconds=self._clock() - t0,
                )
                report.turns.append(turn)
                if self._on_turn is not None:
                    self._on_turn(turn)

                if action.kind in {STOP_PAUSE, STOP_ABORT}:
                    report.stopped = action.kind
                    reason = action.note
                    break

                self._execute(action, frame)
                ctx = replace(
                    ctx,
                    phase=step.phase,
                    stall=step.stall,
                    rounds=step.rounds,
                    auto_started=step.auto_started,
                    dungeon_picked=step.dungeon_picked,
                    picked_level=step.picked_level,
                    map_taps=step.map_taps,
                    map_wait=step.map_wait,
                    entrance_taps=step.entrance_taps,
                    last_entrance=step.last_entrance,
                    entering=step.entering,
                    dead=step.dead,
                    dead_tries=step.dead_tries,
                    refresh_taps=step.refresh_taps,
                    refresh_wait=step.refresh_wait,
                    refresh_uses=step.refresh_uses,
                    wild_taps=step.wild_taps,
                    ferry_taps=step.ferry_taps,
                    ferry_wait=step.ferry_wait,
                    scene_taps=step.scene_taps,
                    scene_wait=step.scene_wait,
                    scene_leaving=step.scene_leaving,
                )
                self._throttle(action, t0)

        except (AdbError, GeometryError, TemplateError) as exc:
            report.stopped = STOP_ERROR
            reason = f"{type(exc).__name__}: {exc}"
        finally:
            report.seconds = self._clock() - started
            report.note = reason
            # 被拦下来才留证（到步数/时限的正常收尾不写盘）；截图 + 当时的读数
            # 与决策，事后能复盘"它当时到底看见了什么"
            if report.stopped in {STOP_PAUSE, STOP_ABORT, STOP_ERROR} and image is not None:
                try:
                    report.evidence = self._keep_evidence(image, obs, step, ctx, report.stopped)
                except OSError as exc:  # 留证失败不能盖掉真正的停因
                    report.note = f"{reason}（留证失败：{exc}）" if reason else f"留证失败：{exc}"
        return report

    # ---------- 内部 ----------

    def _limit_reached(self, report: RunReport, started: float) -> str | None:
        if self._limits.max_steps and len(report.turns) >= self._limits.max_steps:
            report.note = f"到步数上限 {self._limits.max_steps}"
            return STOP_LIMIT
        if self._limits.max_seconds and self._clock() - started >= self._limits.max_seconds:
            report.note = f"到时限 {self._limits.max_seconds:g}s"
            return STOP_LIMIT
        return None

    def _execute(self, action: Action, frame: Frame) -> None:
        """执行一个动作。逻辑坐标 → 设备坐标；`dry_run` 时只看不点。"""
        if action.kind == "tap":
            if action.point is None:
                return
            x, y = frame.to_device(action.point)
            if not self._dry_run:
                self._adb.tap(x, y)
        elif action.kind == "swipe":
            if action.point is None or action.end is None:
                return
            x1, y1 = frame.to_device(action.point)
            x2, y2 = frame.to_device(action.end)
            if not self._dry_run:
                self._adb.swipe((x1, y1), (x2, y2), action.ms or 200)
        # wait 由 _throttle 统一处理；pause/abort 在 run() 里就退出，不会到这里

    def _throttle(self, action: Action, t0: float) -> None:
        """睡到"间隔"和"这一步自己要求的等待"里更长的那个，扣掉已耗时。"""
        wanted = self._limits.interval_ms
        if action.kind == "wait":
            wanted = max(wanted, action.ms)
        delay = wanted / 1000 - (self._clock() - t0)
        if delay > 0:
            self._sleep(delay)

    def _keep_evidence(
        self,
        image: np.ndarray,
        obs: Observation | None,
        step: Step | None,
        ctx: PhaseCtx,
        reason: str,
    ) -> Path:
        root = self._evidence_dir
        if root is None:
            raise OSError("未配置留证目录")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = Path(root) / f"{stamp}-{reason}"
        target.mkdir(parents=True, exist_ok=True)
        _write_png(target / "screen.png", image)
        (target / "state.json").write_text(
            json.dumps(_snapshot(obs, step, ctx, reason), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target


def _write_png(path: Path, image: np.ndarray) -> None:
    """走 imencode + 字节写：`cv2.imwrite` 在中文路径上会静默失败。"""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"编码 PNG 失败：{path}")
    path.write_bytes(buf.tobytes())


def _snapshot(obs: Observation | None, step: Step | None, ctx: PhaseCtx, reason: str) -> dict:
    """落盘的现场：读数、决策、计数器。字段名与 `Observation` 对齐，回放能直接读。"""
    data: dict = {
        "reason": reason,
        "phase": ctx.phase,
        "stall": ctx.stall,
        "rounds": ctx.rounds,
        "auto_started": ctx.auto_started,
        "dungeon_picked": ctx.dungeon_picked,
        "picked_level": ctx.picked_level,
        "map_taps": ctx.map_taps,
        "map_wait": ctx.map_wait,
        "entrance_taps": ctx.entrance_taps,
        "dead": list(ctx.dead),
        "dead_tries": ctx.dead_tries,
        "refresh_taps": ctx.refresh_taps,
        "refresh_wait": ctx.refresh_wait,
        "refresh_uses": ctx.refresh_uses,
        "wild_taps": ctx.wild_taps,
        "ferry_taps": ctx.ferry_taps,
        "ferry_wait": ctx.ferry_wait,
        "scene_taps": ctx.scene_taps,
        "scene_wait": ctx.scene_wait,
        "scene_leaving": ctx.scene_leaving,
        "settle_point": list(ctx.settle_point),
        "exit_point": list(ctx.exit_point) if ctx.exit_point else None,
    }
    if obs is not None:
        data["viewport"] = list(obs.viewport)
        data["flags"] = dict(obs.flags)
        data["unreadable"] = list(obs.unreadable)
        data["hits"] = {
            name: [
                {"score": round(h.score, 4), "box": list(h.box), "center": list(h.center)}
                for h in hits
            ]
            for name, hits in obs.hits.items()
        }
        data["words"] = [{"text": w.text, "box": list(w.box)} for w in obs.words]
        # 列表与入口候选：排查"为什么选了这座 / 为什么点这儿"只有它们能说清
        data["dungeons"] = [asdict(row) for row in obs.dungeons]
        data["entrances"] = [
            {"point": list(e.point), "level": e.level, "box": list(e.box), "source": e.source}
            for e in obs.entrances
        ]
    if step is not None:
        data["phase_after"] = step.phase
        data["action"] = asdict(step.action)
    return data
