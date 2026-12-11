"""采模板：抓帧、框按钮、裁草稿。产物是草稿，不是资产。

为什么不直接写 `assets/templates.json`：那里 117 条是上过验证表的，工具自动追加
等于放未校验数据进生产索引。草稿落在 `runs/harvest/`（已 gitignore），人看过图、
`--review` 确认过区分度，再手工合并。

裁剪必须在**逻辑画布**上做：模板要和 `Frame.logical_gray` 同尺度。拿截图原始像素
裁出来的模板差一个 `scale`，匹配永远对不上，而且差得不明显——只会表现为分数偏低。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import CANVAS_H, LOGICAL_W

DRAFTS_FILE = "drafts.json"
TEMPLATE_DIR = "templates"
FRAME_DIR = "frames"
DEFAULT_SEARCH_PAD = 60  # 逻辑像素：search 比模板外扩多少，容忍场景内位移
DEFAULT_THRESHOLD = 0.90
PAD_TIGHTEN = 2  # 收紧后外扩，保住抗锯齿边
MIN_KEEP = 0.35  # 收紧后小于原框这个比例就判为不可靠，回退原框
MIN_SIDE = 12  # 逻辑像素：比这还小的框不裁，一定是手抖


class HarvestError(RuntimeError):
    """采模板过程中的可预期错误（框太小、图写不进去、草稿文件坏了）。"""


@dataclass(slots=True)
class Draft:
    """一条待合并的模板草稿。

    `search` 是给 `templates.json` 用的逻辑矩形；`box` 是实际裁剪框（收紧后），
    留作追溯——图改了但框没改时能看出是同一处。
    """

    name: str
    file: str
    search: tuple[int, int, int, int]
    phase: str = ""
    threshold: float = DEFAULT_THRESHOLD
    box: tuple[int, int, int, int] | None = None
    frame: str = ""
    unique: float | None = None  # 同一帧里"除真位置外"的最高分，越低越唯一

    def entry(self) -> dict:
        """可直接并进 `templates.json` 的条目。"""
        return {"file": self.file, "search": list(self.search), "threshold": self.threshold}

    def to_dict(self) -> dict:
        out = self.entry() | {"name": self.name, "phase": self.phase, "frame": self.frame}
        if self.box is not None:
            out["box"] = list(self.box)
        if self.unique is not None:
            out["unique"] = round(float(self.unique), 4)
        return out

    @classmethod
    def from_dict(cls, raw: dict) -> Draft:
        try:
            return cls(
                name=str(raw["name"]),
                file=str(raw["file"]),
                search=tuple(int(v) for v in raw["search"]),  # type: ignore[arg-type]
                phase=str(raw.get("phase", "")),
                threshold=float(raw.get("threshold", DEFAULT_THRESHOLD)),
                box=tuple(int(v) for v in raw["box"]) if raw.get("box") else None,  # type: ignore[arg-type]
                frame=str(raw.get("frame", "")),
                unique=float(raw["unique"]) if raw.get("unique") is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HarvestError(f"草稿条目坏了：{raw}（{exc}）") from exc


def _span(profile: np.ndarray) -> tuple[int, int] | tuple[None, None]:
    """首个到末个"有内容"的位置；整条投影都是平的返回 `(None, None)`。"""
    peak = float(profile.max())
    if peak <= 1e-6:
        return None, None
    threshold = max(peak * 0.15, float(profile.mean()))
    idx = np.flatnonzero(profile > threshold)
    if idx.size == 0:
        return None, None
    return int(idx[0]), int(idx[-1])


def tighten(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    pad: int = PAD_TIGHTEN,
    min_keep: float = MIN_KEEP,
) -> tuple[int, int, int, int]:
    """按边缘能量投影收掉框内多余背景。

    人拖框总会带进一圈地板/天空，模板里背景越多，匹配越容易被背景牵着走。
    收紧失败（纯色块、投影全平、收得太狠）一律回退原框——宁可不裁，也不裁歪。
    """
    x1, y1, x2, y2 = box
    patch = gray[y1:y2, x1:x2]
    h, w = patch.shape[:2]
    if h < 8 or w < 8:
        return box
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.magnitude(gx, gy)

    left, right = _span(energy.mean(axis=0))
    top, bottom = _span(energy.mean(axis=1))
    if left is None or top is None:
        return box
    nx1, nx2 = x1 + left, x1 + right + 1
    ny1, ny2 = y1 + top, y1 + bottom + 1
    if (nx2 - nx1) < w * min_keep or (ny2 - ny1) < h * min_keep:
        return box
    return (
        max(x1, nx1 - pad),
        max(y1, ny1 - pad),
        min(x2, nx2 + pad),
        min(y2, ny2 + pad),
    )


def expand_search(
    box: tuple[int, int, int, int],
    *,
    pad: int = DEFAULT_SEARCH_PAD,
    width: int = LOGICAL_W,
) -> tuple[int, int, int, int]:
    """裁剪框外扩成搜索区，并夹进资产空间。"""
    x1, y1, x2, y2 = box
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(width, x2 + pad),
        min(CANVAS_H, y2 + pad),
    )


def fit_search(
    box: tuple[int, int, int, int], *, extra_w: int, width: int = LOGICAL_W
) -> tuple[int, int, int, int]:
    """把越出 1600 的搜索区按 `extra_w` 左移回资产空间。

    `Templates._roi` 会把 `search` 右边界展开 `extra_w`，所以左移之后展开回去仍然
    覆盖原位——贴右的按钮这么写，居中的按钮左移只会让 ROI 更宽，两种都对。
    """
    x1, y1, x2, y2 = box
    if x2 > width and extra_w > 0:
        shift = x2 - width
        x1, x2 = x1 - shift, width
    return (max(0, x1), max(0, y1), min(width, x2), min(CANVAS_H, y2))


def crop_draft(
    frame, box: tuple[int, int, int, int]
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """逻辑框 → (模板图, 收紧后的逻辑框)。"""
    tight = tighten(frame.logical_gray, box)
    return frame.crop_logical(tight), tight


def build_draft(
    frame,
    box_device: tuple[int, int, int, int],
    *,
    name: str,
    phase: str = "",
    threshold: float = DEFAULT_THRESHOLD,
    source: str = "",
) -> tuple[Draft, np.ndarray]:
    """截图框 → 收紧 → 裁逻辑图 → 草稿（不落盘）。框不合格抛 `HarvestError`。

    窗口拖框与命令行 `--box` 都走这里：坐标换算只有一份，不会出现"窗口裁得对、
    命令行裁偏了"这种事。
    """
    p1 = frame.to_logical((box_device[0], box_device[1]))
    p2 = frame.to_logical((box_device[2], box_device[3]))
    x1, x2 = sorted((p1[0], p2[0]))
    y1, y2 = sorted((p1[1], p2[1]))
    if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
        raise HarvestError(f"框太小：{x2 - x1}×{y2 - y1} 逻辑像素，下限 {MIN_SIDE}")
    image, tight = crop_draft(frame, (x1, y1, x2, y2))
    if image.size == 0:
        raise HarvestError(f"框落在画布外：{box_device}")
    search = fit_search(expand_search(tight), extra_w=frame.extra_w, width=frame.logical_w)
    # 唯一性只看按钮邻域，不用 search：`_roi` 会无条件拉宽 `extra_w`（21:9 下 625px），
    # 那个宽 ROI 是为"贴左/居中/贴右三种对位"服务的，拿它算唯一性会把隔壁的按钮算进来。
    reach = max(tight[2] - tight[0], tight[3] - tight[1])
    near = expand_search(tight, pad=int(reach * 1.5))
    draft = Draft(
        name=name,
        file=f"{name}.png",
        search=search,
        phase=phase,
        threshold=threshold,
        box=tight,
        frame=source,
        unique=off_peak(frame.logical_gray, image, near, tight),
    )
    return draft, image


def to_gray(image: np.ndarray) -> np.ndarray:
    """匹配只在灰度空间比，彩色图进来先转掉。"""
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def off_peak(
    gray: np.ndarray,
    template: np.ndarray,
    search: tuple[int, int, int, int],
    target: tuple[int, int, int, int],
    *,
    guard: int | None = None,
) -> float | None:
    """同一帧里除真位置外的最高分。

    高说明这个图标在界面上不止一处（一排「确认」按钮就是典型），
    拿它当证据会指错按钮。只在结果图上抹掉真位置，不动图像本身，不制造伪影。

    `guard` 默认取模板长边：含边框的整块按钮平移十几像素仍能拿 0.7+（自相关），
    屏蔽范围小于一个模板身位，量到的就全是自己的影子，不是隔壁的图标。
    """
    x1, y1, x2, y2 = search
    roi = gray[y1:y2, x1:x2]
    th, tw = template.shape[:2]
    if guard is None:
        guard = max(th, tw)
    if roi.shape[0] < th or roi.shape[1] < tw:
        return None
    res = cv2.matchTemplate(roi, to_gray(template), cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    tx, ty = target[0] - x1, target[1] - y1
    res[
        max(0, ty - guard) : min(res.shape[0], ty + th + guard),
        max(0, tx - guard) : min(res.shape[1], tx + tw + guard),
    ] = -1.0
    _, peak, _, _ = cv2.minMaxLoc(res)
    return None if peak < -0.5 else float(peak)


def suggest_threshold(
    truth: list[float], other: list[float], *, margin: float = 0.02
) -> float | None:
    """真界面最低分与其它界面最高分之间的推荐阈值。

    区分度不到 `2 * margin` 就返回 None：那种模板上线只会制造伪命中，换框或加掩膜
    比调阈值有用。
    """
    if not truth:
        return None
    low = min(truth)
    high = max(other) if other else 0.0
    if low - high < 2 * margin:
        return None
    return round(min(low - 0.005, max(high + margin, (low + high) / 2)), 2)


def save_image(path: Path, image: np.ndarray) -> Path:
    """`imencode + write_bytes`：Windows 下 `imwrite` 遇中文路径会静默失败。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise HarvestError(f"图片编码失败：{path}")
    path.write_bytes(buffer.tobytes())
    return path


def load_image(path: Path) -> np.ndarray:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise HarvestError(f"读不出来：{path}") from exc
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise HarvestError(f"不是有效图片：{path}")
    return image


def frame_name(index: int) -> str:
    return f"frame_{index:04d}.png"


def read_drafts(path: Path) -> list[Draft]:
    """读草稿表；文件不存在当空表（第一次采），坏文件抛错不静默重置。"""
    p = Path(path)
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarvestError(f"{p} 读不出来：{exc}") from exc
    items = raw.get("items", []) if isinstance(raw, dict) else []
    return [Draft.from_dict(item) for item in items]


def write_drafts(path: Path, drafts: list[Draft]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "items": [d.to_dict() for d in drafts],
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def upsert(drafts: list[Draft], draft: Draft) -> list[Draft]:
    """同名覆盖，不堆叠——重新框同一个按钮是在修它，不是新增。"""
    for index, existing in enumerate(drafts):
        if existing.name == draft.name:
            drafts[index] = draft
            return drafts
    drafts.append(draft)
    return drafts


def suggest_name(phase: str, used: set[str]) -> str:
    """`--names` 用完后按 `phase_a/b/c…` 续命，避免手输。"""
    for letter in "abcdefghijklmnopqrstuvwxyz":
        candidate = f"{phase}_{letter}"
        if candidate not in used:
            return candidate
    index = 1
    while f"{phase}_{index}" in used:
        index += 1
    return f"{phase}_{index}"
