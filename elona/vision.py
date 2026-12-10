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
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import Frame
from .models import LOGICAL_H, LOGICAL_W, Hit, Observation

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
    elif std_b < _MIN_CONTRAST_RATIO * std_a:
        return -1.0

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


class Vision:
    """感知门面：模板 + OCR 合成一帧 Observation。"""

    def __init__(self, templates: Templates, ocr=None) -> None:
        self.templates = templates
        self.ocr = ocr

    def see(self, frame: Frame, *, phase_hint: str = "unknown") -> Observation:
        """产出一帧 Observation：命中的模板、可读文字、不可读项清单。"""
        raise NotImplementedError
