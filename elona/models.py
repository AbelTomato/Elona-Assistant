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


@dataclass(frozen=True, slots=True)
class Entrance:
    """大世界里的一个地宫入口候选。

    `point` 是入口精灵中心（点它就弹「前往」），`box` 是压在入口下方那行「难度 xxxx」
    文字的框——证据只到这里，不猜。`level` 是从文字里读到的难度，用来认出"哪一个是
    本轮选中的那座"：传送落地后一屏会有好几座（实测 2398 与 231 同屏），点错就白跑。

    `source` 记候选是怎么来的：`label` 是 OCR 读到的难度行，`template:<名字>` 是模板
    定位器。两者只决定"点哪儿"，不参与相转移——定位器读错一次只是多点一下，判定读错
    会把整轮判到别的相去。
    """

    point: tuple[int, int]
    level: int = 0
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    source: str = "label"

    def to_dict(self) -> dict[str, Any]:
        return {
            "point": list(self.point),
            "level": self.level,
            "box": list(self.box),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Entrance:
        return cls(
            point=tuple(d["point"]),
            level=int(d.get("level", 0)),
            box=tuple(d.get("box", (0, 0, 0, 0))),
            source=str(d.get("source", "label")),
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
    # 只在世界地图打开时填（`Vision.see(read_list=True)`）。空表示没读或没读清，
    # 两者靠 `unreadable` 里的 `dungeon*` 区分。
    dungeons: tuple[Dungeon, ...] = ()
    # 大世界里能点到的地宫入口，按难度降序（`Vision.see(read_entrance=True)`）。
    # 空表示没读到或没读清，两者靠 `unreadable` 里的 `entrance` 区分。
    entrances: tuple[Entrance, ...] = ()
    ts: float = 0.0

    @property
    def entrance(self) -> tuple[int, int] | None:
        """难度最高的那个入口点位。只要一个点位时用它。"""
        best = self.best_entrance()
        return best.point if best is not None else None

    @property
    def entrance_level(self) -> int:
        best = self.best_entrance()
        return best.level if best is not None else 0

    def best_entrance(self) -> Entrance | None:
        if not self.entrances:
            return None
        return max(self.entrances, key=lambda e: (e.level, -e.point[1]))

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
            "dungeons": [d.to_dict() for d in self.dungeons],
            "entrances": [e.to_dict() for e in self.entrances],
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
            dungeons=tuple(Dungeon.from_dict(x) for x in d.get("dungeons", [])),
            entrances=tuple(Entrance.from_dict(x) for x in d.get("entrances", [])),
            ts=d.get("ts", 0.0),
        )


# 地宫类型判定：参考实现里出现过 OCR 混淆（堡→墨、林→沐/沭），宁可归错类也不漏。
# 认不出返回 None，不猜。
_KIND_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("塔", ("塔",)),
    ("城堡", ("城堡", "堡", "墨")),
    ("森林", ("森林", "林", "沐", "沭")),
    ("洞窟", ("洞", "窟")),
)


def dungeon_type(label: str) -> str | None:
    """按名称判地宫类型；认不出来返回 None。"""
    for kind, hints in _KIND_HINTS:
        if any(hint in label for hint in hints):
            return kind
    return None


@dataclass(frozen=True, slots=True)
class Dungeon:
    """世界地图右栏里的一行。`box` 是整行文字的并集，`center` 可直接喂点击。

    `label` 是 OCR 原文（「森林」常被读成「林」，不补全）；选地宫只按 `level` 和
    `kind`，别拿 `label` 做等值比较。

    `cleared` 来自行首那颗金色五角星：带星 = 这一座已经打过，**门已经消失**，传送过去
    只会弹出「这个地宫的门已经消失了」。星不在文字里（OCR 2 倍放大读不到它），
    靠 `dungeon.read_stars` 按颜色单独认，所以它是独立字段、不参与 `label` 解析。
    """

    label: str
    level: int
    box: tuple[int, int, int, int]
    cleared: bool = False

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def y(self) -> int:
        return self.center[1]

    @property
    def kind(self) -> str | None:
        return dungeon_type(self.label)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Dungeon:
        return cls(
            label=d["label"],
            level=int(d["level"]),
            box=tuple(d["box"]),
            cleared=bool(d.get("cleared", False)),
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
