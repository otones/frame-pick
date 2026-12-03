"""面部属性：睁眼 / 笑容（MediaPipe FaceLandmarker，478 点 + 52 个 blendshape）。

为什么要它：YuNet 只给 5 个点（两眼中心、鼻尖、两嘴角），拿不到眼睑，判不了睁闭眼；
嘴角上扬也只能靠"嘴角相对眼睛水平抬高多少"这个极粗的代理。FaceLandmarker 直接输出
`eyeBlinkLeft/Right` 与 `mouthSmileLeft/Right` 三组 0..1 分数，实测（1243 张舞台裁片）
blink≥0.45 的样本逐张看过，全是闭眼或明显眯眼，可直接当硬判据。

没有 mediapipe / 没有 .task 权重时 `available=False`，打分侧退回关键点几何估计。
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from .models import Face

os.environ.setdefault("GLOG_minloglevel", "2")     # 别让 tflite 的 INFO 刷日志

log = logging.getLogger("stagecover")

PKG_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = [
    PKG_ROOT / "models" / "face_landmarker.task",
    Path("/models/face_landmarker.task"),
]

PAD = 0.35          # 关键点模型需要一点上下文，裁窗比人脸框宽 35%
MIN_SIDE = 56       # 再小人脸关键点就不稳了，宁可不判


def _resolve(model: str | Path | None) -> Path | None:
    if model:
        p = Path(model)
        if not p.is_absolute():
            p = PKG_ROOT / p
        return p if p.exists() else None
    return next((p for p in CANDIDATES if p.exists()), None)


def _crop(bgr: np.ndarray, f: Face) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    pad = max(f.w, f.h) * PAD
    x1 = max(0, int(f.x - pad)); y1 = max(0, int(f.y - pad))
    x2 = min(w, int(f.x + f.w + pad)); y2 = min(h, int(f.y + f.h + pad))
    if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
        return None
    crop = bgr[y1:y2, x1:x2]
    return crop if crop.size else None


class AttrScorer:
    """每个线程一个 landmarker：MediaPipe 的 task 实例不是线程安全的。"""

    def __init__(self, model: str | Path | None = "models/face_landmarker.task"):
        self.path = _resolve(model)
        self.backend = "none"
        self._local = threading.local()
        self._warned = False
        if self.path is not None:
            try:
                import mediapipe  # noqa: F401  确认装了再算可用
                self.backend = "mediapipe"
            except Exception:                        # noqa: BLE001
                self.backend = "none"

    @property
    def available(self) -> bool:
        return self.backend == "mediapipe"

    def _landmarker(self):
        lm = getattr(self._local, "lm", None)
        if lm is not None:
            return lm
        from mediapipe.tasks.python import vision, BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

        opt = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        lm = FaceLandmarker.create_from_options(opt)
        self._local.lm = lm
        return lm

    def analyze(self, bgr: np.ndarray, f: Face) -> dict | None:
        """返回 {blink, smile}；不可用/判不了时 None。"""
        if not self.available:
            return None
        crop = _crop(bgr, f)
        if crop is None:
            return None
        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._landmarker().detect(img)
            if not res.face_blendshapes:
                # 偶发空结果（新进程第一单里见过：同一帧重跑就有值）。重试一次，
                # 免得那一帧因为"没判闭眼"混进候选，导致两次跑出的张数不一致。
                res = self._landmarker().detect(img)
        except Exception as exc:                     # noqa: BLE001
            # 静默返回 None 会让"线上全是 eyes=-1"这种问题极难查（踩过：容器缺 libEGL）
            if not self._warned:
                self._warned = True
                log.warning("FaceLandmarker 调用失败，睁眼/笑容退回关键点几何：%r", exc)
            return None
        if not res.face_blendshapes:
            return None
        bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        if "eyeBlinkLeft" not in bs:
            return None
        return {"blink": max(bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0)),
                "smile": (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) / 2.0}


_cache: dict[str, AttrScorer] = {}
_cache_lock = threading.Lock()


def get_scorer(model: str | Path | None = "models/face_landmarker.task") -> AttrScorer:
    key = str(model or "")
    with _cache_lock:
        if key not in _cache:
            _cache[key] = AttrScorer(model)
        return _cache[key]
