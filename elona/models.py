"""层间契约：感知产出 Observation，策略产出 Action。

所有坐标一律为 1600×900 逻辑坐标，(x, y) 为左上起点、(x1, y1, x2, y2) 为矩形。
两类对象都必须可 JSON 往返，录制与回放依赖这一点。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

LOGICAL_W = 1600
LOGICAL_H = 900


@dataclass(frozen=True, slots=True)
class Word:
    """OCR 结果。"""

    text: str
    box: tuple[int, int, int, int]
    score: float = 0.0

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Word:
        return cls(text=d["text"], box=tuple(d["box"]), score=d.get("score", 0.0))


@dataclass(frozen=True, slots=True)
class Hit:
    """模板命中。box 为模板占位，center 用于点击。"""

    name: str
    score: float
    box: tuple[int, int, int, int]
    anchor: tuple[int, int] | None = None

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if self.anchor:
            # anchor 指命中框内“可点位置”相对模板左上角的偏移
            return x1 + self.anchor[0], y1 + self.anchor[1]
        return cx, cy

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Hit:
        anchor = d.get("anchor")
        return cls(
            name=d["name"],
            score=d["score"],
            box=tuple(d["box"]),
            anchor=tuple(anchor) if anchor else None,
        )


@dataclass(slots=True)
class Observation:
    """一帧的结构化读数。策略层的唯一输入。"""

    phase: str
    viewport: tuple[int, int, int, int]
    hits: dict[str, list[Hit]] = field(default_factory=dict)
    words: list[Word] = field(default_factory=list)
    flags: dict[str, bool] = field(default_factory=dict)
    unreadable: list[str] = field(default_factory=list)
    ts: float = 0.0

    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    def find(self, name: str) -> Hit | None:
        bucket = self.hits.get(name) or []
        return max(bucket, key=lambda h: h.score) if bucket else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "viewport": list(self.viewport),
            "hits": {k: [h.to_dict() for h in v] for k, v in self.hits.items()},
            "words": [w.to_dict() for w in self.words],
            "flags": dict(self.flags),
            "unreadable": list(self.unreadable),
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Observation:
        return cls(
            phase=d["phase"],
            viewport=tuple(d["viewport"]),
            hits={k: [Hit.from_dict(h) for h in v] for k, v in d.get("hits", {}).items()},
            words=[Word.from_dict(w) for w in d.get("words", [])],
            flags=dict(d.get("flags", {})),
            unreadable=list(d.get("unreadable", [])),
            ts=d.get("ts", 0.0),
        )


ACTION_KINDS = ("tap", "swipe", "wait", "pause", "abort")


@dataclass(frozen=True, slots=True)
class Action:
    """策略输出。执行层只认这四种。"""

    kind: str
    point: tuple[int, int] | None = None
    end: tuple[int, int] | None = None
    ms: int = 0
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ACTION_KINDS:
            raise ValueError(f"未知动作：{self.kind}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Action:
        return cls(
            kind=d["kind"],
            point=tuple(d["point"]) if d.get("point") else None,
            end=tuple(d["end"]) if d.get("end") else None,
            ms=d.get("ms", 0),
            note=d.get("note", ""),
        )
