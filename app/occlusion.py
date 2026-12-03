"""面部遮挡概率（MobileNetV3-Small 二分类，ONNX）。

模型来自 `train/train.py`（当前 models/occlusion_cls_v16.onnx）：输入 384 方形裁片里
center-crop 224，输出 [干净, 遮挡] 两路 logits。口径是「话筒/手/道具压住唇线，或悬在
唇前 1-2 cm」都算遮挡 —— 见 train/README.md 的变更记录。

没有 onnxruntime 或权重缺失时 `available=False`，打分侧按"不惩罚"处理（不能因为缺资产
把所有帧判成遮挡）。
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .facecrop import square_crop
from .models import Face

PKG_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = [
    PKG_ROOT / "models" / "occlusion_cls_v16.onnx",
    Path("/models/occlusion_cls_v16.onnx"),
    PKG_ROOT / "models" / "occlusion_cls.onnx",
    Path("/models/occlusion_cls.onnx"),
]

PATCH = 384          # 训练裁片边长
SIZE = 224           # 网络输入
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _resolve(model: str | Path | None) -> Path | None:
    if model:
        p = Path(model)
        if not p.is_absolute():
            p = PKG_ROOT / p
        return p if p.exists() else None
    return next((p for p in CANDIDATES if p.exists()), None)


class OcclusionScorer:
    """线程内复用同一个 session；onnxruntime 的 run() 本身线程安全。"""

    def __init__(self, model: str | Path | None = "models/occlusion_cls_v16.onnx"):
        self.path = _resolve(model)
        self.backend = "none"
        self._sess = None
        self._lock = threading.Lock()
        if self.path is not None:
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                so.intra_op_num_threads = 1          # 外层已有 inner 并发，别再抢核
                so.log_severity_level = 3
                self._sess = ort.InferenceSession(str(self.path),
                                                  sess_options=so,
                                                  providers=["CPUExecutionProvider"])
                self._input = self._sess.get_inputs()[0].name
                self.backend = "onnx"
            except Exception:                        # noqa: BLE001 - 缺库/缺文件都降级
                self._sess = None

    @property
    def available(self) -> bool:
        return self._sess is not None

    def _tensor(self, crop: np.ndarray) -> np.ndarray:
        im = cv2.resize(crop, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        big = int(round(SIZE * 1.16))
        im = cv2.resize(im, (big, big), interpolation=cv2.INTER_AREA)
        o = (big - SIZE) // 2
        im = im[o:o + SIZE, o:o + SIZE]
        x = (im.astype(np.float32) / 255.0 - MEAN) / STD
        return x.transpose(2, 0, 1)[None]

    def prob(self, bgr: np.ndarray, f: Face) -> float | None:
        """返回遮挡概率 0..1；不可用时 None。"""
        if self._sess is None:
            return None
        crop = square_crop(bgr, f, expand=2.0)
        if crop is None or min(crop.shape[:2]) < 24:
            return None
        x = self._tensor(crop)
        try:
            with self._lock:
                out = self._sess.run(None, {self._input: x})[0]
        except Exception:                            # noqa: BLE001
            return None
        e = np.exp(out - out.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return float(p[0, 1])


_cache: dict[str, OcclusionScorer] = {}
_cache_lock = threading.Lock()


def get_scorer(model: str | Path | None = "models/occlusion_cls_v16.onnx") -> OcclusionScorer:
    key = str(model or "")
    with _cache_lock:
        if key not in _cache:
            _cache[key] = OcclusionScorer(model)
        return _cache[key]
