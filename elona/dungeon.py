"""地宫列表读取：世界地图右栏 OCR + 行解析。

世界地图是一块**居中**面板，不是右贴边：21:9 下左右各多出 `extra_w / 2`，列表跟着
面板一起居中。所以 `LIST_BOX` 在运行时按 `extra_w // 2` 平移；按整个 `extra_w` 右移
会把区域推到面板外面，一个字都读不到（本机实测：右移 533 时只读到地图地名）。

解析只认一种形状：`<名称>难度<数字>`。读不清的行进 `unreadable`，不猜名称、不猜难度：
选错地宫会白跑一层，误判"没有符合的地宫"还会把刷新次数用掉。

两条已知缺口（都要真实帧才能补）：

1. 没有"列表里到底有几行"的独立判据。OCR 漏掉一整行时，这一行连 `unreadable`
   都不会出现；判断"整表已读完"必须再加一条行槽检测（参考实现按行底色找分隔）。

行首那颗金色五角星是**已通关**，代表这一座的门已经消失（传送过去只会弹「这个地宫的门
已经消失了」）。它不在文字里——2 倍放大的反相灰图上 OCR 读不到，放大 4 倍才勉强出 `★`，
所以由 `read_stars` 按颜色单独认，再按行归属成 `Dungeon.cleared`。

大世界入口（`read_entrances`）读的是另一块东西：屏幕上每一行「难度 xxxx」，各自
反推出一个入口点位。**一屏可以同时有好几座**（实测传送落地旁 2398 与 231 同屏），
所以这里返回全部候选、按难度降序，选哪座是策略的事。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Frame
from .models import Dungeon, Entrance, Word, dungeon_type
from .ocr import group_rows

# 资产空间（1600×900）里的列表区域。面板居中：运行时按 extra_w // 2 平移。
LIST_BOX = (1310, 180, 1570, 665)
ROW_GAP = 16  # 行内文字块的竖直中心差上限；列表行距实测约 61（21:9 逻辑坐标）
MIN_LEVEL = 100  # 实测地宫难度都是三四位数；两位数多半是「2444→44」这种丢位误读
MAX_LEVEL = 999999
_SHORT = 24  # unreadable 里保留多少字，够定位又不刷屏
# 列表字小、白字压在灰/蓝按钮上，直接读会整行丢失（实测 8 行只读到 6 行，且丢的
# 正是带星标的选中行）。放大两倍再反相成「黑字浅底」后 8 行全出，这是唯一必要的
# 预处理，别再叠加 CLAHE 之类——实测反而把「洞窟」读成「洞」。
OCR_SCALE = 2

# 行首星标的列（资产空间）。星是 25×30 的金黄色块，落在 x 1329..1354；
# 左边 8px 就是面板边缘（面板外是草地/土路，实测暗但色相也偏黄），所以列取得紧一点。
# 高度用整栏，逐个斑块再按行归属。
STAR_BOX = (1318, 180, 1362, 665)
# 金色：色相 14~40（橙黄），高饱和高亮。面板把身后地形的颜色压暗（实测 S 20~90、
# V 80~136），所以 S/V 的门槛同时把地形挡住了。
STAR_GOLD_LO = (14, 120, 140)
STAR_GOLD_HI = (40, 255, 255)
STAR_MIN_AREA = 120  # 真帧实测 460 上下；低于这个多半是地面杂色
STAR_TOL = 10  # 星心落在行文字框上下这么多以内就算这一行的

# 大世界入口：难度文字压在入口正下方。两帧实测（塔 2398，两次不同落点）——
# 文字中心 x - 15 = 入口中心 x，文字顶边 - 62 = 入口中心 y（入口约 88×111）。
# 入口精灵本身没有可靠的无掩膜模板（同一类建筑有好几种画法，紧裁后实测 0.98 误命中），
# 所以主线一律用「难度」这行文字定位：文本证据、可断言、还带难度。
# 扫描区域默认是**整块画布**：传送落点不固定，入口可能在任意角落；21:9 下画布宽 2133，
# 写死 1600 会把右下角那座（实测 2395 在 x=1929..2077）直接漏掉。
ENTRANCE_BOX = (0, 0, 1600, 900)  # 16:9 下的默认区域，仅供显式传参/测试用
ENTRANCE_DX = -15
ENTRANCE_DY = -62
ENTRANCE_MERGE = 60  # 两个候选点位相距小于这个就当成同一个入口（OCR 把一行拆块）
ENTRANCE_X_GAP = 80  # 一行里横向隔这么远就不是同一句话（难度标签 vs 旁边的日期/提示）
# 标签中心 → 入口精灵中心的最大吸附距离。实测标签压在入口正下方 60–80px，取 180
# 是给「标签被右侧 HUD 挤开、精灵其实在斜上方」留余量；再远就不该吸——那是隔壁那座。
SNAP_RADIUS = 180

# 数据结构住在 models（层间契约），这里转出一份，调用方照旧 from elona.dungeon import。
__all__ = [
    "LIST_BOX",
    "OCR_SCALE",
    "STAR_BOX",
    "ENTRANCE_BOX",
    "read_entrance",
    "read_entrances",
    "read_stars",
    "Dungeon",
    "DungeonRead",
    "Entrance",
    "dungeon_type",
    "list_box",
    "parse_row",
    "read",
    "read_words",
]

# 去掉星标等装饰：行首常带已通关星标，OCR 会把它读成各种符号
_DECOR = "★☆✦✧*·•◇◆■□ "
# 名称与难度之间的分隔符容忍全角/半角冒号。
# 不锚定行尾：选中行右侧会多出装饰字（实测把 `BK` 读进同一行），锚定会整行作废。
_ROW = re.compile(r"(?P<label>.+?)难度[:：]?(?P<level>\d{2,6})(?!\d)")
# 入口那行是「难度 2398」。OCR 经常把「难」漏掉只剩「度」，所以「难」必须可选。
_LEVEL = re.compile(r"难?度[:：]?(?P<level>\d{2,6})(?!\d)")


@dataclass(frozen=True, slots=True)
class DungeonRead:
    """一次读取的结果。`unreadable` 为空且 `dungeons` 非空才算读清。"""

    dungeons: tuple[Dungeon, ...] = ()
    unreadable: tuple[str, ...] = ()
    box: tuple[int, int, int, int] | None = None

    @property
    def ok(self) -> bool:
        return bool(self.dungeons) and not self.unreadable

    @property
    def alive(self) -> tuple[Dungeon, ...]:
        """去掉带星（已通关）的那些。空元组 = 这一屏全是打过的，得刷新。"""
        return tuple(d for d in self.dungeons if not d.cleared)

    def best(self) -> Dungeon | None:
        """难度最高的**可进**那一行；并列取最靠上的（列表本身已按难度大致升序）。"""
        alive = self.alive
        if not alive:
            return None
        return max(alive, key=lambda d: (d.level, -d.y))


def parse_row(text: str) -> tuple[str, int] | None:
    """一行文字 → (名称, 难度)；形状不对返回 None。

    只认 `<名称>难度<数字>`。OCR 会在中间插空格、把冒号读成全角，所以先去掉所有空白
    再匹配。数字位数与范围也卡住：难度是三位到六位的整数，两位数以下多半是把别的
    数字（层数、剩余次数）读串了。名称前后的星标等装饰一并剥掉。
    """
    raw = str(text).strip().strip(_DECOR)
    compact = re.sub(r"\s+", "", raw)
    match = _ROW.search(compact)
    if match is None:
        return None
    label = match.group("label").strip(_DECOR + "：:·•-—")
    level = int(match.group("level"))
    if not label or not MIN_LEVEL <= level <= MAX_LEVEL:
        return None
    return label, level


def read_entrances(
    ocr,
    frame: Frame,
    box: tuple[int, int, int, int] | None = None,
    *,
    min_score: float = 0.2,
) -> tuple[Entrance, ...]:
    """读出屏幕上**所有**「难度 xxxx」标签，逐个换算成入口点击点。

    一屏可以同时有好几座地宫（实测传送落点旁 2398 与 231 同屏），所以不能只取第一个：
    取哪个是本轮选中的那座，得由策略按难度挑。这里只负责把候选全给出来，按难度降序。

    返回空元组表示一个字都没读到——调用方一律不点，也不猜点位。
    这里不放大反相：入口文字是白字带描边压在草地上，直接读就够（实测 0.70–0.85）。
    """
    x1, y1, x2, y2 = (0, 0, frame.logical_w, 900) if box is None else box
    region = (
        max(0, min(x1, frame.logical_w)),
        max(0, min(y1, 900)),
        max(0, min(x2, frame.logical_w)),
        max(0, min(y2, 900)),
    )
    if region[2] <= region[0] or region[3] <= region[1]:
        return ()

    found: list[Entrance] = []
    words = ocr.read(frame.logical, box=region, min_score=min_score)
    # 必须按行聚一次：OCR 常把「难度 904」拆成「难度」「904」两块（实测 0.67/0.62），
    # 逐块解析等于把带数字的那块丢掉。按行合并后再解析，点位取整行的并集。
    # 同时要按横向间距切段：顶部「难度2399」与右边「4月10日」同 y 带，不切就会把
    # 日期粘到难度后面（读成 23994），并框横跨全屏、点位落到两者中间。
    for row in group_rows(words, max_gap=ROW_GAP, max_x_gap=ENTRANCE_X_GAP):
        match = _LEVEL.search(re.sub(r"\s+", "", "".join(word.text for word in row)))
        if match is None:
            continue
        level = int(match.group("level"))
        if not MIN_LEVEL <= level <= MAX_LEVEL:
            continue
        box = _union(row)
        point = ((box[0] + box[2]) // 2 + ENTRANCE_DX, box[1] + ENTRANCE_DY)
        # 同一行被 OCR 拆成两三块时会给出几乎重合的点位，按点位合并，保留先到的
        if any(_near(point, item.point, ENTRANCE_MERGE) for item in found):
            continue
        found.append(Entrance(point=point, level=level, box=box))
    return tuple(sorted(found, key=lambda e: (e.level, -e.point[1]), reverse=True))


def snap_to_sprites(
    entrances: tuple[Entrance, ...],
    sprites: tuple[tuple[str, tuple[int, int]], ...],
    *,
    radius: int = SNAP_RADIUS,
) -> tuple[Entrance, ...]:
    """把每个入口的点位吸附到最近的入口精灵中心（`radius` 以内）。

    `ENTRANCE_DX/DY` 只是「标签正下方那座建筑」的固定偏移，标签与入口同心时才成立。
    标签被右侧 HUD 挤开、或入口画在标签斜上方时，推算点会落到空地/快捷图标上——实测
    点进装备列，开出「选择使用道具」面板，面板盖住列表、后面所有点击全被它吃掉。
    精灵是「点它就弹前往」的那个东西本身，所以**有精灵就以精灵为准，标签只负责难度**。

    `sprites` 是 `(来源名, 中心点)` 的可迭代，来自模板定位器（一屏可以好几座）。一个都
    吸不上就原样返回：点位仍是标签推算值，`source` 留在 `label`，策略据此知道这是猜的。
    """
    found = tuple(sprites)
    if not entrances or not found:
        return entrances
    out: list[Entrance] = []
    for item in entrances:
        best = min(found, key=lambda s: _distance(s[1], item.point))
        if _distance(best[1], item.point) > radius:
            out.append(item)
            continue
        out.append(
            Entrance(
                point=best[1],
                level=item.level,
                box=item.box,
                source=f"template:{best[0]}",
            )
        )
    return tuple(out)


def _distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def read_entrance(
    ocr,
    frame: Frame,
    box: tuple[int, int, int, int] | None = None,
    *,
    min_score: float = 0.2,
) -> tuple[tuple[int, int], int] | None:
    """难度最高的那个入口，返回 `((x, y), 难度)`；一个都读不到返回 None。

    单入口场景用它；一屏多座时调用方应该用 `read_entrances`，否则可能拿到邻居那座。
    """
    found = read_entrances(ocr, frame, box, min_score=min_score)
    if not found:
        return None
    return found[0].point, found[0].level


def _near(a: tuple[int, int], b: tuple[int, int], limit: int) -> bool:
    return abs(a[0] - b[0]) <= limit and abs(a[1] - b[1]) <= limit


def list_box(
    frame: Frame, box: tuple[int, int, int, int] | None = None
) -> tuple[int, int, int, int]:
    """列表区域换算到当前画布：面板居中，按 `extra_w // 2` 平移，再收敛到画布内。"""
    return _shift_box(frame, LIST_BOX if box is None else box)


def _shift_box(frame: Frame, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """资产空间矩形 → 当前画布。世界地图这整块面板是**居中**的，所以平移量是一半。"""
    x1, y1, x2, y2 = box
    dx = max(0, frame.extra_w) // 2
    x1 = max(0, min(x1 + dx, frame.logical_w))
    x2 = max(x1, min(x2 + dx, frame.logical_w))
    y1 = max(0, min(y1, 900))
    y2 = max(y1, min(y2, 900))
    return x1, y1, x2, y2


def read_stars(
    frame: Frame, box: tuple[int, int, int, int] | None = None
) -> tuple[tuple[int, int], ...]:
    """读出列表最左列所有金色五角星的中心（逻辑坐标）。

    星 = 已通关标记。它是**图形**不是文字：OCR 在 2 倍放大的反相图上读不到它，
    所以只能按颜色认。只扫星标那一窄列（`STAR_BOX`），既避开面板外的地形，
    也避开右侧文字与选中行的高亮。

    读不到星不代表"没有星"能自证：面板把身后地形压暗之后，这一列实测只有星有金色，
    所以"零个斑块"就当"全都活着"用；真要出错也只会是多跑一趟（还有「门已经消失了」
    那道兜底），不会漏掉活的地宫。
    """
    region = _shift_box(frame, STAR_BOX if box is None else box)
    x1, y1, x2, y2 = region
    crop = frame.logical[y1:y2, x1:x2]
    if crop.size == 0:
        return ()
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(STAR_GOLD_LO), np.array(STAR_GOLD_HI))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    found: list[tuple[int, int]] = []
    for i in range(1, count):
        width, height, area = stats[i][2], stats[i][3], stats[i][4]
        if area < STAR_MIN_AREA or width < 10 or height < 10:
            continue
        found.append((int(centroids[i][0]) + x1, int(centroids[i][1]) + y1))
    return tuple(found)


def _starred(box: tuple[int, int, int, int], stars: tuple[tuple[int, int], ...]) -> bool:
    """这一行有没有星：只看竖向上对得上，横向固定在星标列，不需要比 x。"""
    return any(box[1] - STAR_TOL <= y <= box[3] + STAR_TOL for _, y in stars)


def read(
    ocr,
    frame: Frame,
    box: tuple[int, int, int, int] | None = None,
    *,
    max_gap: int = ROW_GAP,
    min_score: float = 0.5,
) -> DungeonRead:
    """读一帧的地宫列表。OCR 不可用时由调用方兜底，这里只管读与解析。"""
    region = list_box(frame, box)
    words = read_words(ocr, frame, region, min_score=min_score)
    rows = group_rows(words, max_gap=max_gap)
    stars = read_stars(frame)

    dungeons: list[Dungeon] = []
    unreadable: list[str] = []
    for row in rows:
        text = "".join(word.text for word in row)
        parsed = parse_row(text)
        if parsed is None:
            unreadable.append(f"dungeon:{text.strip()[:_SHORT]}")
            continue
        label, level = parsed
        box_ = _union(row)
        dungeons.append(Dungeon(label=label, level=level, box=box_, cleared=_starred(box_, stars)))

    if not rows:
        # 一个字都没读到：区域给错、OCR 没装、或者这一屏压根不是列表
        unreadable.append("dungeon")
    return DungeonRead(tuple(dungeons), tuple(unreadable), region)


def read_words(
    ocr, frame: Frame, region: tuple[int, int, int, int], *, min_score: float
) -> list[Word]:
    """放大 + 反相后再识别，返回**逻辑坐标**下的文字块。

    `Word.box` 的契约是"传入图像的坐标系"，所以放大倍数和裁剪偏移都得在这里还回去，
    调用方拿到的仍然是 `Frame.logical` 坐标。
    """
    x1, y1, x2, y2 = region
    crop = frame.logical[y1:y2, x1:x2]
    if crop.size == 0:
        return []
    k = OCR_SCALE
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY) if big.ndim == 3 else big
    big = cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2BGR)
    words = ocr.read(big, min_score=min_score)
    return [
        Word(
            text=word.text,
            box=(
                word.box[0] // k + x1,
                word.box[1] // k + y1,
                word.box[2] // k + x1,
                word.box[3] // k + y1,
            ),
            score=word.score,
        )
        for word in words
    ]


def _union(row: list[Word]) -> tuple[int, int, int, int]:
    return (
        min(word.box[0] for word in row),
        min(word.box[1] for word in row),
        max(word.box[2] for word in row),
        max(word.box[3] for word in row),
    )
