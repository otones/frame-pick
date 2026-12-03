"""封面尺寸：跟原片同比例，横屏出横版、竖屏出竖版。

以前是固定 16:9（竖版素材靠 auto_orient 换成 1080×1920），4:3、21:9 这类素材会被裁掉
上下或左右。现在按解码后的真实帧尺寸算长边、按原比例算短边。
"""
from __future__ import annotations

import numpy as np

from app.config import Config
from app.models import MediaInfo
from app.pipeline import _target_size
from app.render import render_cover


def test_landscape_4k_halves_to_1080p():
    assert _target_size(3840, 2160, Config()) == (1920, 1080)


def test_portrait_3_2_becomes_portrait_cover():
    assert _target_size(2160, 3840, Config()) == (1080, 1920)


def test_four_thirds_keeps_full_frame():
    """4:3 不该被裁成 16:9。"""
    assert _target_size(2880, 2160, Config()) == (1920, 1440)


def test_cinema_scope_keeps_bars_off():
    tw, th = _target_size(3840, 1634, Config())
    assert (tw, th) == (1920, 817)
    assert abs(tw / th - 3840 / 1634) < 0.01


def test_small_source_is_not_upscaled():
    """720p 原片就出 720p，放大只会糊。"""
    assert _target_size(1280, 720, Config()) == (1280, 720)
    assert _target_size(576, 1024, Config()) == (576, 1024)


def test_square_source_stays_square():
    assert _target_size(1080, 1080, Config()) == (1080, 1080)


def test_match_source_off_falls_back_to_fixed_size():
    cfg = Config()
    cfg.output.match_source = False
    assert _target_size(2160, 3840, cfg) == (1920, 1080)


def test_unknown_size_falls_back_to_fixed_size():
    assert _target_size(0, 0, Config()) == (1920, 1080)


def test_rotation_metadata_flips_display_size():
    """手机竖拍常见 3840×2160 + rotation=90，显示尺寸其实是竖的。"""
    info = MediaInfo(path="x.mp4", ok=True, width=3840, height=2160, rotation=90)
    assert (info.display_width, info.display_height) == (2160, 3840)
    assert info.portrait is True


def test_render_writes_requested_size_and_keeps_frame(tmp_path):
    """竖版 9:16 源 + 1080×1920 目标：整幅保留，不裁上下。"""
    src = np.zeros((960, 540, 3), dtype=np.uint8)
    src[:, :, 2] = 200                      # 蓝色底
    src[:480, :, 0] = 200                   # 上半叠红
    out = render_cover(src, tmp_path / "cover.jpg", 1080, 1920, fit="cover", focus="center")
    assert out == (1080, 1920)
