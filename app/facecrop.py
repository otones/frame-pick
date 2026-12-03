"""人脸方形裁窗：给分类器（遮挡 / 表情）准备输入。

训练集（`train/build_set.py`）用的是「以人脸框中心为心、边长 = 长边 × expand 的正方形，
并且整块必须落在画面内」—— 不补边。上线必须逐位复现同一几何，否则遮挡模型看到的
取景和它训练时的分布不一致，分数会漂。
"""
from __future__ import annotations

import cv2
import numpy as np

from .models import Face


def square_crop(bgr: np.ndarray, f: Face, expand: float = 2.0) -> np.ndarray | None:
    """裁一块完整落在画面内的正方形。画面比裁窗还小时退化为整帧。"""
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    side = int(round(max(f.w, f.h) * expand))
    side = max(8, min(side, w, h))
    x1 = min(max(int(round(f.cx - side / 2)), 0), w - side)
    y1 = min(max(int(round(f.cy - side / 2)), 0), h - side)
    crop = bgr[y1:y1 + side, x1:x1 + side]
    return crop if crop.size else None


def resize_square(crop: np.ndarray, side: int) -> np.ndarray:
    return cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
