"""几何层测试：视口检测、比例契约、坐标映射。

全部用合成帧，不依赖模拟器 —— 这是 P0 能在 CI 里跑的前提。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from elona.geometry import Frame, GeometryError, Viewport, detect_viewport


def canvas(w: int, h: int, content: tuple[int, int, int, int], *, fill: int = 90) -> np.ndarray:
    """黑底上贴一块 16:9 内容，像素取中间灰，保证 99 分位高于阈值。"""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    x1, y1, x2, y2 = content
    block = np.full((y2 - y1, x2 - x1, 3), fill, dtype=np.uint8)
    # 加一点确定性纹理，避免纯色导致匹配/百分位退化
    block[::7, ::7] = 200
    img[y1:y2, x1:x2] = block
    return img


def test_detect_viewport_letterbox():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    view = detect_viewport(img)
    assert view == Viewport(160, 90, 1600, 900)


def test_detect_viewport_full_frame():
    img = canvas(1600, 900, (0, 0, 1600, 900))
    assert detect_viewport(img) == Viewport(0, 0, 1600, 900)


def test_detect_viewport_black_frame_raises():
    with pytest.raises(GeometryError, match="加载中"):
        detect_viewport(np.zeros((1080, 1920, 3), dtype=np.uint8))


def test_detect_viewport_flat_gradient_is_loading():
    """黑屏只剩背景渐变（真实帧 std≈12.6）要报加载中，不能报比例不对。"""
    img = np.tile(np.arange(44, dtype=np.uint8), (1080, 1920 // 44 + 1))[:1080, :1920]
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    with pytest.raises(GeometryError, match="加载中"):
        detect_viewport(img)


def test_detect_viewport_empty_frame_raises():
    with pytest.raises(GeometryError):
        detect_viewport(np.zeros((0, 0, 3), dtype=np.uint8))


def test_detect_viewport_accepts_ultrawide():
    """21:9 视口要被接受：画布等比变宽，而不是拉伸或裁切。"""
    img = canvas(2560, 1080, (0, 0, 2559, 1035))
    view = detect_viewport(img)
    assert view == Viewport(0, 0, 2559, 1035)


def test_frame_widens_canvas_on_ultrawide():
    img = canvas(2560, 1080, (0, 0, 2559, 1035))
    frame = Frame.capture(img)
    assert frame.logical.shape == (900, frame.logical_w, 3)
    assert frame.logical_w == 2225
    assert frame.extra_w == 625


def test_frame_extra_is_zero_on_16_9():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    frame = Frame.capture(img)
    assert frame.extra_w == 0
    assert frame.logical_w == 1600


def test_detect_viewport_keeps_raw_rect_on_drift():
    """不做比例吸附：检测到多少就是多少，比例靠 Frame 等比消化。"""
    img = canvas(1920, 1080, (160, 90, 1766, 990))
    view = detect_viewport(img)
    assert view == Viewport(160, 90, 1606, 900)


def test_detect_viewport_ignores_single_noise_row():
    img = canvas(1920, 1080, (160, 180, 1760, 1080))
    img[0, :] = 255
    view = detect_viewport(img)
    assert view.y == 180


def test_detect_viewport_ignores_inner_dark_seam():
    """画面内部的纯黑竖缝不能被当成视口边界（真实帧踩到过）。"""
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    img[:, 900:905] = 0
    view = detect_viewport(img)
    assert view == Viewport(160, 90, 1600, 900)


def test_viewport_validate_rejects_bad_geometry():
    with pytest.raises(GeometryError):
        Viewport(0, 0, 0, 900).validate(1920, 1080)
    with pytest.raises(GeometryError):
        Viewport(0, 0, 160, 90).validate(1920, 1080)
    with pytest.raises(GeometryError):
        Viewport(500, 500, 1600, 900).validate(1920, 1080)
    with pytest.raises(GeometryError, match="16:9"):
        Viewport(0, 0, 1600, 1000).validate(1920, 1080)


def test_frame_logical_is_1600x900():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    frame = Frame.capture(img)
    assert frame.logical.shape == (900, 1600, 3)


def test_frame_capture_honours_explicit_viewport():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    frame = Frame.capture(img, Viewport(160, 90, 1600, 900))
    assert frame.viewport.x == 160


def test_frame_mapping_corners_and_roundtrip():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    frame = Frame.capture(img)
    assert frame.to_device((0, 0)) == (160, 90)
    assert frame.to_device((1599, 899)) == (1759, 989)
    assert frame.to_logical((160, 90)) == (0, 0)
    assert frame.to_logical((1759, 989)) == (1599, 899)
    for point in ((0, 0), (800, 450), (1599, 899), (1370, 745)):
        back = frame.to_logical(frame.to_device(point))
        assert abs(back[0] - point[0]) <= 1
        assert abs(back[1] - point[1]) <= 1


def test_frame_to_device_clamps_out_of_range():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    frame = Frame.capture(img)
    assert frame.to_device((-50, -50)) == (160, 90)
    assert frame.to_device((9999, 9999)) == (1759, 989)


def test_crop_logical_clamps_to_canvas():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    frame = Frame.capture(img)
    assert frame.crop_logical((-10, -10, 100, 100)).shape[:2] == (100, 100)
    assert frame.crop_logical((1550, 850, 2000, 1200)).shape[:2] == (50, 50)
    assert frame.crop_logical((100, 100, 50, 50)).size == 0


def test_logical_is_cached():
    img = canvas(1920, 1080, (160, 90, 1760, 990))
    frame = Frame.capture(img)
    assert frame.logical is frame.logical
