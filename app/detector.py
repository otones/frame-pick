"""Face detection.

Primary backend: OpenCV YuNet (ONNX, vendored in models/). It gives a confidence
score and 5 landmarks (eyes, nose, mouth corners) at ~5 ms/frame, which is what
the expression/occlusion scoring needs.

If the model is missing the detector degrades to "none": covers are still
produced from frame-level quality, but face-aware scoring is disabled and the
run report says so explicitly.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .models import Face

MODEL_CANDIDATES = [
    Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx",
    Path("/models/face_detection_yunet_2023mar.onnx"),
]

# YuNet landmark layout
LM_RIGHT_EYE, LM_LEFT_EYE, LM_NOSE, LM_MOUTH_R, LM_MOUTH_L = 0, 1, 2, 3, 4


class FaceDetector:
    def __init__(self, conf: float = 0.6, max_side: int = 960, backend: str = "auto"):
        self.conf = conf
        self.max_side = max_side
        self.backend = "none"
        self._det = None
        self._size = (0, 0)
        if backend in {"auto", "yunet"}:
            path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
            if path is not None:
                try:
                    self._det = cv2.FaceDetectorYN_create(
                        str(path), "", (320, 320), conf, 0.3, 50)
                    self.backend = "yunet"
                except cv2.error:
                    self._det = None

    @property
    def available(self) -> bool:
        return self._det is not None

    def detect(self, bgr: np.ndarray) -> list[Face]:
        if self._det is None or bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        scale = 1.0
        probe = bgr
        if max(h, w) > self.max_side:
            scale = self.max_side / float(max(h, w))
            probe = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ph, pw = probe.shape[:2]
        if (pw, ph) != self._size:
            try:
                self._det.setInputSize((pw, ph))
            except cv2.error:
                return []
            self._size = (pw, ph)
        try:
            _, raw = self._det.detect(probe)
        except cv2.error:
            return []
        faces: list[Face] = []
        if raw is None:
            return faces
        for row in raw:
            x, y, fw, fh = (float(v) / scale for v in row[:4])
            # YuNet appends landmarks relative to the *probe* size; undo the scale too.
            lms = [((float(row[4 + 2 * i]) / scale), (float(row[5 + 2 * i]) / scale))
                   for i in range(5)]
            score = float(row[-1])
            if fw < 8 or fh < 8:
                continue
            faces.append(Face(x=x, y=y, w=fw, h=fh, score=score,
                              landmarks=lms, frontal=_is_frontal(lms, fw, fh)))
        _mark_occlusion(faces)
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces


def _is_frontal(lms: list[tuple[float, float]], w: float, h: float) -> bool:
    if len(lms) < 5:
        return True
    (rx, ry), (lx, ly) = lms[LM_RIGHT_EYE], lms[LM_LEFT_EYE]
    nx, ny = lms[LM_NOSE]
    eye_dx = abs(lx - rx) or 1e-6
    eye_y_gap = abs(ly - ry) / max(h, 1e-6)
    nose_off = abs(nx - (rx + lx) / 2) / eye_dx
    mouth_mid = ((lms[LM_MOUTH_R][0] + lms[LM_MOUTH_L][0]) / 2)
    mouth_off = abs(mouth_mid - (rx + lx) / 2) / eye_dx
    # 正面：两眼水平、鼻尖与嘴中心都在眼中心线附近
    return eye_y_gap < 0.06 and nose_off < 0.28 and mouth_off < 0.3


def _iou(a: Face, b: Face) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _mark_occlusion(faces: list[Face], overlap: float = 0.30) -> None:
    for i, f in enumerate(faces):
        for j, g in enumerate(faces):
            if i == j:
                continue
            if _iou(f, g) > overlap:
                f.occluded = True
                break
