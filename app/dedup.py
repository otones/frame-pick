"""Perceptual duplicate removal and final top-N selection.

Two different problems, one module:
  * `dedup`  - collapse burst/near-identical frames (a 25 fps clip sampled every
               1.5 s still contains slow pans that look the same).
  * `select` - choose N covers that are both high scoring *and* visually
               different from each other, so the user gets real alternatives.
"""
from __future__ import annotations

import cv2
import numpy as np

from .models import Frame


def dhash(bgr: np.ndarray, size: int = 8) -> int:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    out = 0
    for i, b in enumerate(bits):
        if b:
            out |= 1 << i
    return out


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def dedup(frames: list[Frame], threshold: int = 8, min_gap: float = 1.0) -> list[Frame]:
    """Keep the best frame of every near-identical cluster."""
    # 同分时按时间排序，保证同样的输入产出同样的封面；判 0 分的帧则靠 graded
    # 让"最不遮"的那张当簇代表（它们 score 全是 0，不比 graded 就退化成按时间取）
    ordered = _rank_key_sorted(frames)
    kept: list[Frame] = []
    for f in ordered:
        dup = False
        for k in kept:
            if abs(f.ts - k.ts) < min_gap or hamming(f.dhash, k.dhash) < threshold:
                dup = True
                break
        if not dup:
            kept.append(f)
    return kept


def _rank_key(f: Frame) -> tuple[float, float, float]:
    """(分数, 分级分, 时间) —— 判 0 分的帧靠 graded 保持"遮挡越少越好"的顺序。"""
    return (-f.score, -float(f.detail.get("graded", 0.0) or 0.0), f.ts)


def _rank_key_sorted(frames: list[Frame]) -> list[Frame]:
    return sorted(frames, key=_rank_key)


def select(frames: list[Frame], n: int, min_gap: float = 1.0,
           threshold: int = 8, relax: int = 4) -> list[Frame]:
    """Greedy max-relevance selection with a distance-first pass, then relaxed fill."""
    ordered = sorted(frames, key=_rank_key)
    picked: list[Frame] = []

    def far_enough(f: Frame, guard: int, gap: float) -> bool:
        return all(hamming(f.dhash, p.dhash) >= guard and abs(f.ts - p.ts) >= gap for p in picked)

    for f in ordered:
        if len(picked) >= n:
            break
        if far_enough(f, threshold, min_gap):
            picked.append(f)
    for f in ordered:  # 数量不足时放宽相似度，但时间间隔仍守住（同一瞬间只出一张）
        if len(picked) >= n:
            break
        if f not in picked and far_enough(f, relax, min_gap):
            picked.append(f)
    return sorted(picked, key=_rank_key)
