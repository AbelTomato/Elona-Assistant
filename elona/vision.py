"""模板匹配感知。

templates.json 每条含：file / search(ROI，逻辑坐标) / threshold / 可选 mask_file、
anchor(可点偏移)、direction、role、kind、city、region。

匹配策略：
- 有 mask → TM_CCORR_NORMED + mask（能屏蔽动态元素）；无 mask → TM_CCOEFF_NORMED。
- 只在 search ROI 内搜，减少误命中并提速；ROI 比模板还小时直接放弃，不硬凑。
- 宽画布（21:9 等）下 UI 可能贴左、居中或贴右。ROI 横向展开成并集窗口
  `[x1, x2 + extra_w]`，一次匹配覆盖三种对位。并集是三个单偏移窗口的超集，所以
  分数恒不低于“三偏移各搜一遍取最高分”（实测 117 条中 45 条更高、0 条更低），
  因此不需要给模板标贴边类别，也不必猜居中偏移是不是 extra_w/2。
- 阈值默认取配置，调用方可覆盖（降级重试时放宽）。`match` 只返回过阈值的结果，
  `best` 不看阈值，给自检与调参用。
- `Vision.see` 按阶段取模板子集，一次采样产出一份 `Observation`。阶段名由策略侧给
  （阶段机自己知道该查什么），这里不做跨阶段识别，也不扫全量。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import Frame
from .models import LOGICAL_H, LOGICAL_W, Hit, Observation, Word

DEFAULT_THRESHOLD = 0.9
DIRECTIONS = ("up", "down", "left", "right")
_META_KEYS = ("role", "kind", "city", "region")
_MAX_CANDIDATES = 8  # 单次匹配最多复核几个候选峰（退化的会被丢弃，需要继续找）
_MIN_CONTRAST_RATIO = 0.3  # 掩膜路径的对比度下限：命中区 std 不足模板的 30% 判为退化


class TemplateError(RuntimeError):
    """模板缺失或配置非法。"""


@dataclass(frozen=True, slots=True)
class Spec:
    name: str
    path: Path
    search: tuple[int, int, int, int]
    threshold: float
    mask: Path | None = None
    anchor: tuple[int, int] | None = None
    direction: str | None = None
    meta: dict[str, str] = field(default_factory=dict)


class Templates:
    """资产装载与匹配。图片首次用到时才读盘。"""

    def __init__(self, assets: Path) -> None:
        self.assets = Path(assets)
        self.specs: dict[str, Spec] = {}
        self._templates: dict[str, np.ndarray] = {}
        self._masks: dict[str, np.ndarray] = {}

    def load(self) -> Templates:
        """读 templates.json 并逐条校验，问题一次性报全，失败抛 TemplateError。"""
        index = self.assets / "templates.json"
        if not index.is_file():
            raise TemplateError(f"缺少模板配置：{index}")
        try:
            raw = json.loads(index.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TemplateError(f"{index} 不是合法 JSON：{exc}") from exc
        if not isinstance(raw, dict) or not raw:
            raise TemplateError(f"{index} 内容为空")

        specs: dict[str, Spec] = {}
        problems: list[str] = []
        for name, entry in raw.items():
            try:
                specs[name] = self._parse(name, entry)
            except TemplateError as exc:
                problems.append(str(exc))
        if problems:
            head = "；".join(problems[:5])
            more = f"（另有 {len(problems) - 5} 条未列出）" if len(problems) > 5 else ""
            raise TemplateError(f"模板配置有 {len(problems)} 处问题：{head}{more}")

        self.specs = specs
        self._templates.clear()
        self._masks.clear()
        return self

    def __len__(self) -> int:
        return len(self.specs)

    def match(
        self, frame: Frame, name: str, *, threshold: float | None = None, limit: int = 1
    ) -> list[Hit]:
        """单模板匹配：只返回达到阈值的命中，按分数降序，至多 limit 条。"""
        spec = self._spec(name)
        thr = spec.threshold if threshold is None else float(threshold)
        return [h for h in self._scan(frame, spec, limit) if h.score >= thr]

    def best(self, frame: Frame, name: str) -> Hit | None:
        """最高分命中，不看阈值。ROI 放不下模板时返回 None。"""
        hits = self._scan(frame, self._spec(name), 1)
        return hits[0] if hits else None

    def match_any(self, frame: Frame, names: list[str]) -> dict[str, list[Hit]]:
        """批量匹配，只保留有命中的名字（可直接塞进 Observation.hits）。"""
        out: dict[str, list[Hit]] = {}
        for name in names:
            hits = self.match(frame, name)
            if hits:
                out[name] = hits
        return out

    def directions(self, frame: Frame) -> dict[str, Hit]:
        """方向键（`role=dpad_arrow`）→ 上/下/左/右。同方向多条取最高分。

        出口标记（`city_exit_*` / `facility_exit_*`）虽然也带 `direction`，但语义是
        “往哪个方向走能出去”，不是按键位置，混进来会让移动决策点错地方；需要时按名字
        单独查。实测室内场景下掩膜版 `facility_exit_green_down` 会以 0.983 误命中地板。
        """
        found: dict[str, Hit] = {}
        for spec in self.specs.values():
            if spec.direction is None or spec.meta.get("role") != "dpad_arrow":
                continue
            hits = self.match(frame, spec.name)
            if not hits:
                continue
            hit = hits[0]
            if spec.direction not in found or hit.score > found[spec.direction].score:
                found[spec.direction] = hit
        return found

    # ---------- 内部 ----------

    def _spec(self, name: str) -> Spec:
        try:
            return self.specs[name]
        except KeyError:
            raise TemplateError(f"未知模板：{name}") from None

    def _parse(self, name: str, entry: object) -> Spec:
        if not isinstance(entry, dict):
            raise TemplateError(f"{name}: 配置项不是对象")
        filename = entry.get("file")
        if not filename:
            raise TemplateError(f"{name}: 缺少 file")
        path = self.assets / "templates" / str(filename)
        if not path.is_file():
            raise TemplateError(f"{name}: 图片不存在 {path.name}")

        box = entry.get("search")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise TemplateError(f"{name}: search 需要 4 个整数，实际 {box}")
        x1, y1, x2, y2 = (int(v) for v in box)
        if not (0 <= x1 < x2 <= LOGICAL_W and 0 <= y1 < y2 <= LOGICAL_H):
            raise TemplateError(
                f"{name}: search {(x1, y1, x2, y2)} 越出 {LOGICAL_W}×{LOGICAL_H} 逻辑空间"
            )

        threshold = float(entry.get("threshold", DEFAULT_THRESHOLD))
        if not 0.0 < threshold <= 1.0:
            raise TemplateError(f"{name}: threshold {threshold} 应在 (0, 1]")

        mask: Path | None = None
        if entry.get("mask_file"):
            mask = self.assets / "templates" / str(entry["mask_file"])
            if not mask.is_file():
                raise TemplateError(f"{name}: 掩膜不存在 {mask.name}")

        anchor: tuple[int, int] | None = None
        if entry.get("anchor") is not None:
            raw_anchor = entry["anchor"]
            if not isinstance(raw_anchor, (list, tuple)) or len(raw_anchor) != 2:
                raise TemplateError(f"{name}: anchor 需要 2 个整数，实际 {raw_anchor}")
            anchor = (int(raw_anchor[0]), int(raw_anchor[1]))

        return Spec(
            name=name,
            path=path,
            search=(x1, y1, x2, y2),
            threshold=threshold,
            mask=mask,
            anchor=anchor,
            direction=_direction_of(name, entry),
            meta={k: str(entry[k]) for k in _META_KEYS if k in entry},
        )

    def _roi(self, frame: Frame, spec: Spec) -> tuple[int, int, int, int]:
        """search 矩形按宽画布余量横向展开：覆盖贴左、居中、贴右三种对位。"""
        x1, y1, x2, y2 = spec.search
        right = min(x2 + max(0, frame.extra_w), frame.logical_w)
        return x1, y1, right, min(y2, LOGICAL_H)

    def _template(self, spec: Spec) -> np.ndarray:
        image = self._templates.get(spec.name)
        if image is None:
            image = cv2.imread(str(spec.path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise TemplateError(f"{spec.name}: 图片读不出来 {spec.path.name}")
            self._templates[spec.name] = image
        return image

    def _mask(self, spec: Spec) -> np.ndarray | None:
        if spec.mask is None:
            return None
        mask = self._masks.get(spec.name)
        if mask is None:
            mask = cv2.imread(str(spec.mask), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise TemplateError(f"{spec.name}: 掩膜读不出来 {spec.mask.name}")
            self._masks[spec.name] = mask
        return mask

    def _scan(self, frame: Frame, spec: Spec, limit: int) -> list[Hit]:
        template = self._template(spec)
        th, tw = template.shape[0], template.shape[1]
        x1, y1, x2, y2 = self._roi(frame, spec)
        roi = frame.logical_gray[y1:y2, x1:x2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            return []

        mask = self._mask(spec)
        if mask is None:
            result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        else:
            if mask.shape[:2] != template.shape[:2]:
                raise TemplateError(
                    f"{spec.name}: 掩膜 {mask.shape[:2]} 与模板 {template.shape[:2]} 尺寸不一致"
                )
            result = cv2.matchTemplate(roi, template, cv2.TM_CCORR_NORMED, mask=mask)
        # 全零掩膜区域会算出 nan/inf，统一压到 -1（低于任何阈值）
        result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)

        hits: list[Hit] = []
        attempts = 0
        while len(hits) < max(1, int(limit)) and attempts < _MAX_CANDIDATES:
            attempts += 1
            _, raw, _, loc = cv2.minMaxLoc(result)
            if raw <= -1.0:
                break
            # 抹掉候选位置附近半个模板再找下一个峰，避免同一目标重复计数
            rx = max(1, tw // 2)
            ry = max(1, th // 2)
            result[
                max(0, loc[1] - ry) : loc[1] + ry + 1, max(0, loc[0] - rx) : loc[0] + rx + 1
            ] = -1.0

            patch = roi[loc[1] : loc[1] + th, loc[0] : loc[0] + tw]
            score = _verify_score(template, patch, mask)
            if score < 0.0:
                # 近常数块等退化场景，cv2 给的分数不可信，丢弃并继续找下一个峰
                continue
            hits.append(
                Hit(
                    name=spec.name,
                    score=score,
                    box=(x1 + loc[0], y1 + loc[1], x1 + loc[0] + tw, y1 + loc[1] + th),
                    anchor=spec.anchor,
                )
            )
        return hits


def _verify_score(template: np.ndarray, patch: np.ndarray, mask: np.ndarray | None) -> float:
    """用 float64 复算候选峰的相关值，返回负数表示不可信。

    两条实测出来的坑：

    1. `TM_CCOEFF_NORMED` 在近常数块上数值爆炸：暗区（std=0.8）对 std=43 的模板报
       0.972，真实相关只有 0.40。分母趋零时 float32 归一化不可信，所以每个候选峰都
       用 float64 复核（单块 4k 像素，可忽略）。
    2. `TM_CCORR_NORMED + mask` 不减均值，本质是余弦相似度，**对亮度整体缩放免疫**：
       纯黑区对 std=35 的模板能给 0.99。这类命中在暗背景上批量出现，所以掩膜路径额外
       要求命中区与模板的对比度同量级（比值 < 0.3 判为退化）。
    """
    weight = np.ones(template.shape, np.float64)
    if mask is not None:
        weight = mask.astype(np.float64) / 255.0
    total = float(weight.sum())
    if total <= 0.0:
        return -1.0

    a = template.astype(np.float64)
    b = patch.astype(np.float64)
    mean_a = float((weight * a).sum() / total)
    mean_b = float((weight * b).sum() / total)
    std_a = float(np.sqrt(max(0.0, (weight * (a - mean_a) ** 2).sum() / total)))
    std_b = float(np.sqrt(max(0.0, (weight * (b - mean_b) ** 2).sum() / total)))

    if mask is None:
        a = a - mean_a
        b = b - mean_b
    else:
        if std_b < _MIN_CONTRAST_RATIO * std_a:
            return -1.0
        # 掩膜路径也必须去均值。`TM_CCORR_NORMED` 不减均值，等价于比"亮度分布"而不是
        # 比图案：实测城市空地对着 tomat_world_portal 报 0.990，去均值后只有 0.209，
        # 同一帧上 34 条掩膜模板有 23 条靠这个偏差过了阈值。去均值后与模板内路径同口径。
        a = a - mean_a
        b = b - mean_b

    denom = float(np.sqrt((weight * a * a).sum() * (weight * b * b).sum()))
    if denom <= 1e-9:
        return -1.0
    return float((weight * a * b).sum() / denom)


def _direction_of(name: str, entry: dict) -> str | None:
    """方向语义：显式 direction 优先，其次按 dpad 模板名推断。"""
    explicit = entry.get("direction")
    if explicit:
        return str(explicit)
    if entry.get("role") != "dpad_arrow":
        return None
    for word in DIRECTIONS:
        if word in name:
            return word
    return None


@dataclass(frozen=True, slots=True)
class PhaseSpec:
    """一个阶段要采样的模板集合，以及要读的文字区域。

    `templates` 是该阶段**可能出现在屏幕上**的模板。别的阶段的模板不查——不只是在
    省时间：34 条带掩膜的模板在无关场景里也能给 0.98（室内地板花纹命中
    `facility_exit_green_top`），跨阶段查询等于自己制造伪命中。
    """

    name: str
    templates: tuple[str, ...]
    flags: tuple[tuple[str, str], ...] = ()  # 标记名 → 模板名，命中即 True
    text: tuple[tuple[int, int, int, int], ...] = ()  # OCR 区域（逻辑坐标）


# 阶段集合与 `models.Observation.phase` 同名：map → enter → battle → settle → exit → refresh。
# 划分依据是模板的 role / kind / city 语义，属于**暂定**分类：真实帧覆盖各阶段后，
# 应按“哪些模板当时确实出现在屏幕上”重新裁一遍，现在别当成结论。
PHASES: dict[str, PhaseSpec] = {
    "map": PhaseSpec(
        name="map",
        templates=(
            "world_map",
            "settlement",
            "portal",
            "world_portal",
            "tomat_world_portal",
            "exit_shortcut",
            "refresh_button",
            "refresh_title",
            "refresh_notice",
            "hud",
            "hud_toggle",
            "dpad_up_arrow",
            "quest_tracker_open",
            "quest_tracker_collapsed",
            "region_south",
            "region_north",
            "city_local_footer",
            "city_local_close",
            "city_map_卡普尔港",
            "city_map_韦尔尼斯",
            "city_map_帕罗米亚",
            "city_map_特尔斐",
            "city_map_约恩村",
            "city_map_鲁米艾斯特",
            "city_map_托马特",
            "city_map_莱茵斯赫尔",
            "city_scene_托马特",
            "city_scene_托马特_roof",
            "city_scene_韦尔尼斯",
            "scene_player",
            "scene_player_left",
            "scene_player_top",
            "scene_player_top_left",
            "scene_player_profile_left",
            "scene_player_profile_right",
        ),
        flags=(
            ("hud", "hud"),
            ("dpad", "dpad_up_arrow"),
            ("city_panel", "city_local_footer"),
            ("quest_open", "quest_tracker_open"),
            ("world_map_open", "world_map"),
            ("refresh_panel", "refresh_title"),
        ),
        text=((0, 0, 1600, 240),),
    ),
    "enter": PhaseSpec(
        name="enter",
        templates=(
            "entrance_forest",
            "entrance_forest_crown",
            "entrance_castle",
            "entrance_castle_dpad",
            "entrance_cave",
            "entrance_tower",
            "entrance_tower_top",
            "encounter_arrow",
            "encounter_wild",
            "npc_goodbye",
            "npc_walkaway",
            "portal",
            "hud",
            "dpad_up_arrow",
            "scene_player_indoor",
            "scene_player_indoor_left",
            "battle_setup",
            "battle_melee",
            "battle_ranged",
            "enter_confirm_go",
            "enter_confirm_cancel",
            "auto_title",
            "auto_confirm",
            "auto_cancel",
            "auto_entry",
            "settlement",
            "world_map",
        ),
        flags=(
            ("dpad", "dpad_up_arrow"),
            ("hud", "hud"),
            ("setup", "battle_setup"),
            ("melee", "battle_melee"),
            ("ranged", "battle_ranged"),
            ("enter_confirm", "enter_confirm_go"),
            ("auto_panel", "auto_title"),
            ("auto_entry", "auto_entry"),
            ("settled", "settlement"),
            ("world_map_open", "world_map"),
        ),
        text=((0, 0, 1600, 240),),
    ),
    "battle": PhaseSpec(
        name="battle",
        templates=(
            "battle_setup",
            "battle_melee",
            "battle_ranged",
            "battle_checked",
            "battle_unchecked",
            "auto_title",
            "auto_confirm",
            "auto_cancel",
            "bandit_resist",
            "bandit_curse",
            "orc_fight",
            "encounter_wild",
            "spell_list_title",
            "spell_list_close",
            "scene_actor_star_red",
            "scene_player_visible_orb_left",
            "scene_player_visible_orb_right",
            "settlement",
            "world_map",
        ),
        flags=(
            ("setup", "battle_setup"),
            ("melee", "battle_melee"),
            ("ranged", "battle_ranged"),
            ("spell_list", "spell_list_title"),
            ("auto_panel", "auto_title"),
            ("settled", "settlement"),
            ("world_map_open", "world_map"),
        ),
        text=((0, 600, 1600, 900),),
    ),
    "settle": PhaseSpec(
        name="settle",
        templates=(
            "facility_title",
            "facility_close",
            "facility_read",
            "facility_report_fold",
            "facility_help_title",
            "facility_help_close",
            "facility_transfer_confirm",
            "facility_cross_confirm",
            "facility_discard_warning",
            "facility_charge_title",
            "facility_charge_coin",
            "inventory_close",
            "backpack_handle",
            "backpack_safe",
            "wardrobe_hanger",
            "travel_confirm_title",
            "travel_reminder_label",
            "travel_reminder_checked",
            "travel_reminder_unchecked",
            "scene_completion_star",
            "settlement",
            "exit_shortcut",
            "world_map",
        ),
        flags=(
            ("facility", "facility_title"),
            ("report", "facility_report_fold"),
            ("help", "facility_help_title"),
            ("confirm", "facility_transfer_confirm"),
            ("settled", "settlement"),
            ("exit_ready", "exit_shortcut"),
            ("world_map_open", "world_map"),
        ),
        text=((300, 200, 1300, 700),),
    ),
    "exit": PhaseSpec(
        name="exit",
        templates=(
            "facility_exit_arc",
            "facility_exit_green_down",
            "facility_exit_green_right",
            "facility_exit_green_top",
            "facility_exit_pale_down",
            "exit_down_partial",
            "exit_shortcut",
            "city_exit_up",
            "city_exit_down",
            "city_exit_left",
            "city_exit_right",
            "city_exit_white_up",
            "city_exit_white_down",
            "city_exit_white_left",
            "city_exit_white_right",
            "city_local_exit_up",
            "city_local_exit_down",
            "city_local_exit_left",
            "city_local_exit_right",
            "dpad_up_arrow",
            "hud",
            "map_close",
            "map_player",
            "world_map",
        ),
        flags=(
            ("dpad", "dpad_up_arrow"),
            ("map_open", "map_player"),
            ("world_map_open", "world_map"),
        ),
        text=(),
    ),
    "refresh": PhaseSpec(
        name="refresh",
        templates=(
            "refresh_title",
            "refresh_title_north",
            "refresh_warning",
            "refresh_close",
            "refresh_close_north",
            "refresh_button",
            "refresh_notice",
            "loading_text",
            "video_title",
            "video_close",
            "opacity_title",
            "system_title",
            "operation_title",
            "operation_close",
            "menu_settings",
            "menu_close",
            "menu_launcher",
            "classic_selected",
            "ui_close",
            "world_map",
        ),
        flags=(
            ("refresh_panel", "refresh_title"),
            ("refresh_warning", "refresh_warning"),
            ("loading", "loading_text"),
            ("world_map_open", "world_map"),
        ),
        text=((300, 150, 1300, 750),),
    ),
}

# 阶段未知时的兜底探测集：只用跨阶段都可靠的模板，扫完就能判断自己在哪。
PROBE: tuple[str, ...] = (
    "hud",
    "dpad_up_arrow",
    "city_local_footer",
    "facility_title",
    "refresh_title",
    "battle_setup",
)
UNKNOWN_PHASE = PhaseSpec(name="unknown", templates=PROBE, flags=(("hud", "hud"),))


class Vision:
    """感知门面：模板 + OCR 合成一帧 Observation。

    一次 `see` 只采**一个阶段**的模板子集：实测全量 117 条在真实帧上要 7.5s，
    按阶段裁剪后才可能进实时循环；而且跨阶段查询会把掩膜模板的伪命中带进来。
    """

    def __init__(
        self,
        templates: Templates,
        ocr=None,
        *,
        phases: dict[str, PhaseSpec] | None = None,
    ) -> None:
        self.templates = templates
        self.ocr = ocr
        self.phases = PHASES if phases is None else dict(phases)

    def spec(self, phase: str) -> PhaseSpec:
        """阶段名 → 采样方案。未知阶段退回 `PROBE`，由 `unreadable` 标记出来。"""
        return self.phases.get(phase, UNKNOWN_PHASE)

    def see(
        self,
        frame: Frame,
        *,
        phase_hint: str = "unknown",
        only: list[str] | None = None,
        read_text: bool = False,
        text_box: tuple[int, int, int, int] | None = None,
    ) -> Observation:
        """产出一帧 Observation：命中的模板、可读文字、读不出来的项。

        `phase_hint` 由策略侧传入（阶段机自己知道该查什么），这里不做阶段识别：
        识别需要跨阶段扫全量，和“按阶段裁剪”自相矛盾。`only` 用于临时收窄到几个
        模板（例如只想知道“关闭按钮还在不在”）。

        `read_text` 默认关闭：一次典型识别 1.6–3.2s（1600×240 区域 3.2s、1600×900 整帧
        2.9s），比模板匹配贵一个量级，只能按需读（列表类界面、需要确认提示语时）。
        打开时读 `PhaseSpec.text`，或用 `text_box` 指定单个区域。
        """
        spec = self.spec(phase_hint)
        names = tuple(only) if only is not None else spec.templates
        hits, missing = self._sample(frame, names)
        unreadable = [f"template:{n}" for n in missing]
        if phase_hint not in self.phases:
            unreadable.insert(0, f"phase:{phase_hint}")

        words: list[Word] = []
        if read_text:
            words, problem = self._read(frame, spec, text_box)
            if problem:
                unreadable.append(problem)

        flags = {flag: name in hits for flag, name in spec.flags if name in names}
        return Observation(
            phase=phase_hint,
            viewport=(frame.viewport.x, frame.viewport.y, frame.viewport.w, frame.viewport.h),
            hits=hits,
            words=words,
            flags=flags,
            unreadable=unreadable,
            ts=time.time(),
        )

    def _sample(
        self, frame: Frame, names: tuple[str, ...]
    ) -> tuple[dict[str, list[Hit]], list[str]]:
        """逐个匹配，返回命中表和“配置里点名但资产里没有”的名字。"""
        hits: dict[str, list[Hit]] = {}
        missing: list[str] = []
        for name in names:
            if name not in self.templates.specs:
                missing.append(name)
                continue
            found = self.templates.match(frame, name)
            if found:
                hits[name] = found
        return hits, missing

    def _read(
        self,
        frame: Frame,
        spec: PhaseSpec,
        text_box: tuple[int, int, int, int] | None,
    ) -> tuple[list[Word], str]:
        """读文字区域。返回 (词, 问题)；问题为空表示读成功。

        `Ocr.read` 收到的是逻辑画布，`box` 只裁剪，返回的坐标仍是逻辑坐标——所以
        这里不做二次偏移。
        """
        regions = (text_box,) if text_box is not None else spec.text
        if not regions:
            return [], "text"
        if self.ocr is None:
            return [], "ocr"
        words: list[Word] = []
        for box in regions:
            words.extend(self.ocr.read(frame.logical, box=box))
        return words, ""
