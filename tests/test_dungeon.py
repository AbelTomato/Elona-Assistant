"""地宫列表读取测试：行解析、居中换算、行聚合与降级。

不起 OCR 模型：注入假引擎，只验"给一段文字块，能不能读成正确的行"。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from elona import dungeon
from elona import vision as vision_mod
from elona.dungeon import Dungeon, DungeonRead, dungeon_type, list_box, parse_row, read
from elona.geometry import Frame, Viewport
from elona.ocr import Ocr
from elona.vision import Templates, Vision


def quad(x1: int, y1: int, x2: int, y2: int) -> list[list[float]]:
    return [
        [float(x1), float(y1)],
        [float(x2), float(y1)],
        [float(x2), float(y2)],
        [float(x1), float(y2)],
    ]


class FakeEngine:
    """按预定结果返回；同时记录被裁进来的区域尺寸。"""

    def __init__(self, items):
        self.items = items
        self.shapes: list[tuple[int, ...]] = []

    def __call__(self, image):
        self.shapes.append(image.shape)
        return self.items, 0.01


def frame(width: int = 1600, height: int = 900) -> Frame:
    return Frame(np.zeros((height, width, 3), np.uint8), Viewport(0, 0, width, height))


# ---------- 行解析 ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("森林难度3400", ("森林", 3400)),
        ("森林 难度 3400", ("森林", 3400)),
        ("城堡：难度：3450", ("城堡", 3450)),
        ("洞窟难度12345", ("洞窟", 12345)),
        ("★ 迷之森难度3400", ("迷之森", 3400)),
        ("森林难 度 3400", ("森林", 3400)),
        # 选中行右侧会多出装饰字，行尾噪声不能把整行作废
        ("林：难度2396BK", ("林", 2396)),
        ("森林难度3400层", ("森林", 3400)),
    ],
)
def test_parse_row_accepts_common_shapes(text, expected):
    assert parse_row(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "难度3400",  # 没有名称
        "森林",  # 没有难度
        "森林难度3",  # 一位数，多半读串了别的数字
        "塔难度99",  # 两位数：实测「2444→44」这种丢位误读，宁可作废
        "剩余40次",  # 另一类行
    ],
)
def test_parse_row_rejects_unknown_shapes(text):
    assert parse_row(text) is None


def test_parse_row_strips_decorations():
    assert parse_row("  ★森林难度3400◆ ") == ("森林", 3400)


def test_dungeon_type_maps_ocr_confusions():
    assert dungeon_type("森林") == "森林"
    assert dungeon_type("迷之林") == "森林"
    assert dungeon_type("沐光森林") == "森林"
    assert dungeon_type("古堡") == "城堡"
    assert dungeon_type("墨城") == "城堡"  # 参考实现里 堡 被读成 墨
    assert dungeon_type("法师塔") == "塔"
    assert dungeon_type("无名洞窟") == "洞窟"
    assert dungeon_type("平原") is None


def test_dungeon_exposes_center_and_kind():
    item = Dungeon(label="森林", level=3400, box=(1320, 200, 1400, 224))
    assert item.center == (1360, 212)
    assert item.y == 212
    assert item.kind == "森林"


# ---------- 区域换算 ----------


def test_list_box_shifts_by_half_extra_w():
    """世界地图是居中面板：21:9 下左右各多 extra_w/2，不是整体右贴边。"""
    assert list_box(frame()) == dungeon.LIST_BOX
    assert list_box(frame(2225)) == (1622, 180, 1882, 665)


def test_list_box_clamps_to_canvas():
    assert list_box(frame(), (1500, 180, 1700, 700)) == (1500, 180, 1600, 700)


# ---------- 读取 ----------


def test_read_parses_rows_in_logical_coordinates():
    engine = FakeEngine(
        [
            (quad(10, 20, 60, 44), "森林难度3400", 0.95),
            (quad(10, 66, 60, 90), "城堡难度3450", 0.93),
        ]
    )
    result = read(Ocr(engine=engine), frame())

    # 引擎看到的是放大 2 倍、反相后的图（短边 485→970）
    assert engine.shapes == [(970, 520, 3)]
    assert [d.label for d in result.dungeons] == ["森林", "城堡"]
    assert [d.level for d in result.dungeons] == [3400, 3450]
    # 放大倍数与裁剪偏移都要还回去：框是逻辑坐标，不是放大图里的坐标
    assert result.dungeons[0].box == (1315, 190, 1340, 202)
    assert result.box == dungeon.LIST_BOX
    assert result.unreadable == ()
    assert result.ok is True


def test_read_joins_split_words_into_one_row():
    engine = FakeEngine(
        [
            (quad(10, 20, 40, 44), "森林", 0.95),
            (quad(50, 22, 120, 46), "难度3400", 0.94),
        ]
    )
    result = read(Ocr(engine=engine), frame())

    assert [(d.label, d.level) for d in result.dungeons] == [("森林", 3400)]
    assert result.dungeons[0].box == (1315, 190, 1370, 203)


def test_read_keeps_rows_apart_when_gap_is_large():
    engine = FakeEngine(
        [
            (quad(10, 20, 60, 44), "森林难度3400", 0.95),
            (quad(10, 80, 60, 104), "城堡难度3450", 0.93),
        ]
    )
    result = read(Ocr(engine=engine), frame(), max_gap=16)
    assert len(result.dungeons) == 2


def test_read_reports_unreadable_row_with_its_text():
    engine = FakeEngine(
        [
            (quad(10, 20, 60, 44), "森林难度3400", 0.95),
            (quad(10, 66, 60, 90), "地宫列表", 0.9),
        ]
    )
    result = read(Ocr(engine=engine), frame())

    assert [d.label for d in result.dungeons] == ["森林"]
    assert result.unreadable == ("dungeon:地宫列表",)
    assert result.ok is False


def test_read_reports_empty_result():
    result = read(Ocr(engine=FakeEngine([])), frame())

    assert result.dungeons == ()
    assert result.unreadable == ("dungeon",)
    assert result.ok is False


def test_read_uses_shifted_box_on_wide_canvas():
    engine = FakeEngine([(quad(10, 20, 60, 44), "森林难度3400", 0.95)])
    result = read(Ocr(engine=engine), frame(2225))

    assert result.box == (1622, 180, 1882, 665)
    assert result.dungeons[0].box == (1627, 190, 1652, 202)


# ---------- 星标：已通关 ----------

GOLD = (30, 165, 240)  # 行首五角星的金色（BGR）


def frame_with_stars(*ys: int, extra_w: int = 0) -> Frame:
    """在星标列上画几颗星。`ys` 是逻辑坐标的星心 y，一行只画一颗。"""
    width = 1600 + extra_w
    img = np.zeros((900, width, 3), np.uint8)
    x = dungeon.STAR_BOX[0] + extra_w // 2 + 6
    for y in ys:
        cv2.rectangle(img, (x, y - 14), (x + 26, y + 14), GOLD, -1)
    return Frame(img, Viewport(0, 0, width, 900))


def test_read_stars_finds_the_star_column():
    stars = dungeon.read_stars(frame_with_stars(196))

    assert len(stars) == 1
    assert stars[0][1] == pytest.approx(196, abs=2)


def test_read_marks_the_starred_rows_as_cleared():
    """带星 = 已通关，门已消失。星只按竖向上对得上归行，横向固定在星标列。"""
    engine = FakeEngine(
        [
            (quad(10, 20, 60, 44), "森林难度3400", 0.95),
            (quad(10, 80, 60, 104), "城堡难度3450", 0.93),
        ]
    )
    result = read(Ocr(engine=engine), frame_with_stars(196))

    assert [d.cleared for d in result.dungeons] == [True, False]
    assert [d.cleared for d in result.alive] == [False]


def test_read_stars_shift_with_the_centered_panel():
    """21:9 面板居中：星标列也要按 extra_w//2 平移，否则一颗星都读不到。"""
    engine = FakeEngine([(quad(10, 20, 60, 44), "森林难度3400", 0.95)])
    result = read(Ocr(engine=engine), frame_with_stars(196, extra_w=625))

    assert result.dungeons[0].cleared is True


def test_read_stars_ignore_the_same_color_outside_the_panel():
    """面板左边就是草地和土路：只用星标那一窄列，别把外面的黄色认成星。"""
    img = np.zeros((900, 2225, 3), np.uint8)
    cv2.rectangle(img, (1318, 182), (1344, 210), GOLD, -1)
    assert dungeon.read_stars(Frame(img, Viewport(0, 0, 2225, 900))) == ()


def test_read_stars_ignore_dimmed_terrain():
    """面板把身后地形压暗（实测 S 20~90、V 80~136），阈值必须挡住它。"""
    img = np.zeros((900, 1600, 3), np.uint8)
    cv2.rectangle(img, (1324, 182), (1350, 210), (30, 90, 120), -1)
    assert dungeon.read_stars(Frame(img, Viewport(0, 0, 1600, 900))) == ()


def test_best_skips_cleared_rows():
    rows = DungeonRead(
        (
            Dungeon(label="塔", level=2399, box=(0, 0, 10, 10), cleared=True),
            Dungeon(label="林", level=2398, box=(0, 20, 10, 30)),
        )
    )
    assert rows.best().level == 2398
    assert len(rows.alive) == 1


def test_best_is_none_when_every_row_is_cleared():
    rows = DungeonRead((Dungeon(label="塔", level=2399, box=(0, 0, 10, 10), cleared=True),))
    assert rows.best() is None


# ---------- 感知门面 ----------


def test_vision_read_dungeons_without_ocr_degrades():
    vision = Vision(Templates("assets").load(), None)
    result = vision.read_dungeons(frame())

    assert isinstance(result, DungeonRead)
    assert result.unreadable == ("ocr",)
    assert result.box == dungeon.LIST_BOX


def test_vision_read_dungeons_uses_ocr():
    engine = FakeEngine([(quad(10, 20, 60, 44), "森林难度3400", 0.95)])
    vision = Vision(Templates("assets").load(), Ocr(engine=engine))
    result = vision.read_dungeons(frame())

    assert [(d.label, d.level) for d in result.dungeons] == [("森林", 3400)]


# ---------- 感知门面：see 里的按需读列表 ----------


def test_see_reads_the_list_only_when_the_world_map_is_open():
    """`read_list=True` 不等于"每帧都读"：世界地图没打开就不该花那 2–3 秒。"""
    engine = FakeEngine([(quad(10, 20, 60, 44), "森林难度3400", 0.95)])
    vision = Vision(Templates("assets").load(), Ocr(engine=engine))

    closed = vision.see(frame(), phase_hint="map", read_list=True)
    assert closed.dungeons == ()
    assert engine.shapes == []  # 一次 OCR 都没跑


# ---------- 大世界入口：从「难度 xxxx」反推点位 ----------


def _engine_with(text: str, box: tuple[int, int, int, int], score: float = 0.77):
    return FakeEngine([(quad(*box), text, score)])


def test_read_entrance_maps_text_to_the_entrance_center():
    """两帧实测：文字中心 x-15、文字顶边-62 就是入口中心（入口 88×111）。"""
    # 假引擎看到的是裁剪后的图，坐标要相对 ENTRANCE_BOX 的左上角
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = _engine_with("度2398", (884 - x1, 552 - y1, 1008 - x1, 585 - y1))
    found = dungeon.read_entrance(Ocr(engine=engine), frame())
    assert found is not None
    point, level = found
    assert level == 2398
    assert point == (946 - 15, 552 - 62)


def test_read_entrances_scans_the_whole_wide_canvas():
    """21:9 画布宽 2133：写死 1600 会把右下角那座（实测 2395 在 x=1929..2077）整条漏掉。"""
    engine = FakeEngine([(quad(1900, 520, 2060, 560), "难度2395", 0.85)])
    found = dungeon.read_entrances(Ocr(engine=engine), frame(2225))

    assert engine.shapes == [(900, 2225, 3)]
    assert [e.level for e in found] == [2395]


def test_read_entrances_splits_labels_from_neighbouring_text():
    """顶部「难度2399」和右边「4月10日」同 y 带：不分家会把难度粘成 23994。"""
    engine = FakeEngine(
        [
            (quad(758, 10, 903, 44), "难度2399", 0.78),
            (quad(1500, 12, 1967, 46), "4月10日黄昏愚人节", 0.8),
        ]
    )
    found = dungeon.read_entrances(Ocr(engine=engine), frame())

    assert [e.level for e in found] == [2399]
    assert found[0].box == (758, 10, 903, 44)


def test_read_entrance_accepts_the_missing_leading_character():
    """OCR 经常把「难」漏掉，只剩「度2398」，不能因此判失败。"""
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = _engine_with("度2398", (884 - x1, 552 - y1, 1008 - x1, 585 - y1))
    assert dungeon.read_entrance(Ocr(engine=engine), frame()) is not None


def test_read_entrance_returns_none_when_nothing_matches():
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = _engine_with("古城", (1167 - x1, 370 - y1, 1240 - x1, 406 - y1))
    assert dungeon.read_entrance(Ocr(engine=engine), frame()) is None


def test_read_entrance_rejects_too_small_levels():
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = _engine_with("度9", (884 - x1, 552 - y1, 1008 - x1, 585 - y1))
    assert dungeon.read_entrance(Ocr(engine=engine), frame()) is None


def test_see_fills_the_entrance_only_when_asked():
    """`read_entrance` 扫一片可玩区域就要 12s，不能进默认路径。"""
    # `Vision.see` 读入口时裁的是 ENTRANCE_TOP..ENTRANCE_BOTTOM 那条带，不是整帧：
    # 假引擎拿到的是**带内坐标**，所以这里要按带的上边界摆文字。
    x1, y1 = 0, vision_mod.ENTRANCE_TOP
    engine = _engine_with("度2398", (884 - x1, 552 - y1, 1008 - x1, 585 - y1))
    vision = Vision(Templates("assets").load(), Ocr(engine=engine))

    quiet = vision.see(frame(), phase_hint="map")
    assert quiet.entrance is None
    assert engine.shapes == []

    loud = vision.see(frame(), phase_hint="map", read_entrance=True)
    assert loud.entrance == (946 - 15, 552 - 62)
    assert loud.entrance_level == 2398
    assert len(engine.shapes) == 1


def test_read_entrances_returns_every_label_on_screen():
    """实测一屏两座（2398 与 231）：只取第一个会点错到邻居家去。"""
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = FakeEngine(
        [
            (quad(884 - x1, 552 - y1, 1008 - x1, 585 - y1), "度2398", 0.82),
            (quad(1500 - x1, 700 - y1, 1600 - x1, 733 - y1), "难度 231", 0.70),
        ]
    )
    found = dungeon.read_entrances(Ocr(engine=engine), frame())

    assert [(e.level, e.point) for e in found] == [
        (2398, (946 - 15, 552 - 62)),
        (231, (1550 - 15, 700 - 62)),
    ]
    assert all(e.source == "label" for e in found)


def test_read_entrances_merges_a_label_split_into_two_words():
    """OCR 把「难度 904」拆成「难度」「904」两块：按行合并后才解析得出难度。"""
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = FakeEngine(
        [
            (quad(884 - x1, 552 - y1, 960 - x1, 585 - y1), "难度", 0.67),
            (quad(966 - x1, 552 - y1, 1008 - x1, 585 - y1), "904", 0.62),
        ]
    )
    found = dungeon.read_entrances(Ocr(engine=engine), frame())
    assert [e.level for e in found] == [904]


def test_read_entrances_merges_the_same_label_split_in_two():
    """同一行被 OCR 拆成两块时点位几乎重合：按距离合并，别当成两座地宫。"""
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = FakeEngine(
        [
            (quad(884 - x1, 552 - y1, 1008 - x1, 585 - y1), "度2398", 0.82),
            (quad(890 - x1, 560 - y1, 1010 - x1, 590 - y1), "难度2398", 0.80),
        ]
    )
    assert len(dungeon.read_entrances(Ocr(engine=engine), frame())) == 1


def test_read_entrance_takes_the_hardest_when_several_are_visible():
    x1, y1 = dungeon.ENTRANCE_BOX[:2]
    engine = FakeEngine(
        [
            (quad(1500 - x1, 700 - y1, 1600 - x1, 733 - y1), "难度 231", 0.70),
            (quad(884 - x1, 552 - y1, 1008 - x1, 585 - y1), "度2398", 0.82),
        ]
    )
    point, level = dungeon.read_entrance(Ocr(engine=engine), frame())
    assert level == 2398 and point == (946 - 15, 552 - 62)


# ---------- 入口精灵吸附 ----------


def test_snap_to_sprites_moves_the_point_onto_the_nearest_entrance():
    """标签只给难度；点位以精灵为准——标签被 HUD 挤开时，推算点会落到快捷图标上。"""
    label = dungeon.Entrance(point=(1710, 585), level=2398, box=(1660, 630, 1790, 663))
    snapped = dungeon.snap_to_sprites((label,), (("entrance_castle", (1764, 579)),))

    assert [e.point for e in snapped] == [(1764, 579)]
    assert snapped[0].source == "template:entrance_castle"
    # 难度与标签框要留着：选哪座靠难度，留证靠标签框
    assert snapped[0].level == 2398
    assert snapped[0].box == label.box


def test_snap_to_sprites_keeps_the_label_point_when_no_sprite_is_close():
    """精灵在 180px 以外就不是这一座了（隔壁地宫），不能瞎吸。"""
    label = dungeon.Entrance(point=(700, 640), level=2398, box=(660, 620, 780, 660))
    snapped = dungeon.snap_to_sprites((label,), (("entrance_castle", (1200, 300)),))

    assert snapped[0].point == (700, 640)
    assert snapped[0].source == "label"


def test_snap_to_sprites_picks_the_closest_of_several_sprites():
    """一屏两座（实测 2398 与 1093）：每行标签吸到自己头顶那座，别串门。"""
    left = dungeon.Entrance(point=(570, 470), level=2398, box=(510, 460, 640, 493))
    right = dungeon.Entrance(point=(1030, 560), level=1093, box=(970, 550, 1100, 583))
    snapped = dungeon.snap_to_sprites(
        (left, right),
        (("entrance_castle", (572, 414)), ("entrance_castle", (1022, 504))),
    )

    assert [(e.level, e.point) for e in snapped] == [(2398, (572, 414)), (1093, (1022, 504))]
