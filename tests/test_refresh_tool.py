"""刷新确认框采集工具的测试：锚点展开、绿按钮候选、整条命令能不能跑通。

用合成帧，不依赖真机截图：一条 1600×900 的画布（视口给同尺寸，`scale=1`，坐标不用换算），
上面贴 `refresh_warning` 那行标题和一个绿色按钮，工具该把它认出来。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from elona.geometry import Frame, Viewport
from elona.vision import Templates
from tools import refresh

ASSETS = "assets"
WIDTH, HEIGHT = 1600, 900
# 一颗与游戏里「确认」同色的按钮（H 41 / S 146 / V 154，实测中位数）
BUTTON = (700, 560, 834, 614)


def _button_patch(height: int = 54, width: int = 134) -> np.ndarray:
    hsv = np.full((height, width, 3), (41, 146, 154), dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _frame(*, button: bool = True, grey: bool = False) -> Frame:
    image = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    title = cv2.imread(f"{ASSETS}/templates/refresh_warning.png")
    image[360 : 360 + title.shape[0], 520 : 520 + title.shape[1]] = title
    if button:
        x1, y1, x2, y2 = BUTTON
        image[y1:y2, x1:x2] = _button_patch(y2 - y1, x2 - x1)
    if grey:
        patch = cv2.cvtColor(cv2.cvtColor(_button_patch(), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        image[560 : 560 + patch.shape[0], 900 : 900 + patch.shape[1]] = patch
    return Frame(image, Viewport(0, 0, WIDTH, HEIGHT))


def test_dialog_box_expands_below_the_warning_title():
    frame = _frame()
    box = refresh.dialog_box(frame, "refresh_warning", (520, 360, 1112, 391))
    # 按钮在标题下方，所以下方必须留够：实测标题 y≈360、按钮 y≈600–680
    assert box[1] < 360 and box[3] >= 680
    assert box[0] < 520 and box[2] > 1112


def test_dialog_box_is_clamped_inside_the_canvas():
    frame = _frame()
    box = refresh.dialog_box(frame, "refresh_title", (10, 5, 300, 45))
    assert box[0] >= 0 and box[1] >= 0
    assert box[2] <= frame.logical_w and box[3] <= 900


def test_green_candidates_finds_the_button_and_ignores_grey():
    frame = _frame(grey=True)
    dialog = refresh.dialog_box(frame, "refresh_warning", (520, 360, 1112, 391))
    found = refresh.green_candidates(frame, dialog)
    assert found, "框里的绿色按钮应该被找到"
    box, area = found[0]
    # 候选框落在按钮附近（收紧后不会完全等价，允许一个描边宽度）
    assert abs(box[0] - BUTTON[0]) <= 6 and abs(box[1] - BUTTON[1]) <= 6
    assert abs(box[2] - BUTTON[2]) <= 6 and abs(box[3] - BUTTON[3]) <= 6
    assert area > refresh.GREEN_MIN_AREA
    # 灰色「取消」不该进候选
    assert all(b[0] < 900 or b[0] > 1034 for b, _ in found)


def test_latest_evidence_picks_the_last_stamped_dir(tmp_path):
    for name in ("20261213-100000-pause", "20261213-120000-pause", "20261213-110000-pause"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "screen.png").write_bytes(b"x")
    (tmp_path / "20261213-130000-pause").mkdir()  # 没截图的不算
    assert refresh.latest_evidence(tmp_path).name == "20261213-120000-pause"
    assert refresh.latest_evidence(tmp_path / "nope") is None


def test_anchor_hit_prefers_the_saved_reading():
    frame = _frame()
    templates = Templates(ASSETS).load()
    state = {"hits": {"refresh_warning": [{"score": 0.97, "box": [520, 360, 1112, 391]}]}}
    name, score, box = refresh.anchor_hit(frame, templates, state)
    assert name == "refresh_warning" and score == pytest.approx(0.97)
    assert box == (520, 360, 1112, 391)


def test_anchor_hit_falls_back_to_matching_the_frame():
    frame = _frame()
    name, score, box = refresh.anchor_hit(frame, Templates(ASSETS).load(), {})
    assert name == "refresh_warning"
    assert score >= refresh.MIN_ANCHOR
    assert box[1] == 360


def test_collect_writes_a_frame_and_a_dialog_crop(tmp_path):
    frame = _frame()
    shot = tmp_path / "shot.png"
    assert cv2.imwrite(str(shot), frame.image)

    code = refresh.collect(
        None,
        screen=shot,
        viewport_raw=[0, 0, WIDTH, HEIGHT],
        root=tmp_path / "harvest",
        assets=ASSETS,
        with_ocr=False,
    )

    assert code == 0
    phase = tmp_path / "harvest" / "refresh"
    assert (phase / "frames" / "frame_0001.png").is_file()
    assert (phase / "dialog.png").is_file()
    assert (phase / "preview_dialog.png").is_file()


def test_collect_fails_loudly_when_the_frame_is_not_the_refresh_dialog(tmp_path):
    shot = tmp_path / "shot.png"
    assert cv2.imwrite(str(shot), np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8))
    code = refresh.collect(
        None,
        screen=shot,
        viewport_raw=[0, 0, WIDTH, HEIGHT],
        root=tmp_path / "harvest",
        assets=ASSETS,
        with_ocr=False,
    )
    assert code == 2
