from __future__ import annotations

import numpy as np

from app.dedup import dedup, dhash, hamming, select
from app.models import Frame


def frame(ts: float, score: float, h: int) -> Frame:
    return Frame(path=f"{ts}.jpg", ts=ts, width=800, height=450, score=score, dhash=h)


def test_dhash_stable_and_discriminative():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)
    b = a.copy()
    c = 255 - a
    assert dhash(a) == dhash(b)
    assert hamming(dhash(a), dhash(c)) > 10


def test_dedup_keeps_best_of_burst():
    base = 0b1010101010101010
    frames = [frame(1.0, 0.5, base), frame(1.02, 0.9, base), frame(5.0, 0.7, 0xFFFF)]
    kept = dedup(frames, threshold=8, min_gap=1.0)
    assert len(kept) == 2
    assert kept[0].score == 0.9


def test_select_enforces_time_gap_and_count():
    rng = np.random.default_rng(3)
    hashes = [int(h) for h in rng.integers(1, 2**63, 20)]
    frames = [frame(i * 0.2, 0.9 - i * 0.01, hashes[i]) for i in range(20)]
    picked = select(frames, 3, min_gap=1.0, threshold=4, relax=2)
    assert len(picked) == 3
    ts = sorted(p.ts for p in picked)
    assert all(b - a >= 1.0 for a, b in zip(ts, ts[1:]))


def test_select_fills_when_few_diverse_frames():
    frames = [frame(1.0, 0.9, 0b1111), frame(3.0, 0.8, 0b10000)]
    picked = select(frames, 3, min_gap=0.5, threshold=12, relax=1)
    assert len(picked) == 2
