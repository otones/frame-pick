"""选时刻规则：161 点网格上均匀取 15 个时刻（带随机偏移）→ 每处 3 帧 → 取簇内最高。

流程是：网格上均匀挑时刻 → 每个时刻前后各 1 帧（含本身 3 帧）→ 簇内取最高 → 凑满
9 张就停 → 「重新生成」跳过已看过的时刻再取下一批。所以这里测的是 plan_seeds
（挑时刻）、cluster_timestamps（簇内取帧）与 _dupe（挡重复），不是打分本身。
"""
from __future__ import annotations

import random

from app.config import Config
from app.models import Frame
from app.pipeline import _dupe, cluster_timestamps, plan_seeds, spread_pick

CFG = Config()


def grid(n: int = 161, step: float = 1.0) -> list[float]:
    return [round((i + 1) * step, 3) for i in range(n)]


def frame(ts: float, score: float = 0.6, dhash_v: int = 0) -> Frame:
    return Frame(path=f"f{ts}", ts=ts, width=1600, height=900,
                 dhash=dhash_v, score=score)


def test_seeds_cover_the_whole_clip():
    """15 个时刻铺满全片：不会因为后半段好看就全挤在那一段。"""
    g = grid()
    seeds = plan_seeds(g, 15, [], 1.2, 0.35, random.Random(7))
    assert len(seeds) == 15
    assert seeds == sorted(seeds)
    assert seeds[0] < g[0] + 12 and seeds[-1] > g[-1] - 12     # 首尾都要摸到
    gaps = [b - a for a, b in zip(seeds, seeds[1:])]
    assert max(gaps) < 2.5 * min(gaps)                          # 间隔大致均匀


def test_jitter_moves_every_batch_but_stays_in_range():
    """加了随机偏移：每一批都不在同一秒，但也不会跑出网格范围。"""
    g = grid()
    a = plan_seeds(g, 15, [], 1.2, 0.35, random.Random(1))
    b = plan_seeds(g, 15, [], 1.2, 0.35, random.Random(2))
    assert a != b
    assert all(g[0] <= t <= g[-1] for t in a + b)


def test_same_rng_is_reproducible():
    """同一随机源 → 同一批时刻（排查/回归测试要能复现）。"""
    g = grid()
    a = plan_seeds(g, 15, [], 1.2, 0.35, random.Random(11))
    b = plan_seeds(g, 15, [], 1.2, 0.35, random.Random(11))
    assert a == b


def test_seeds_skip_moments_already_seen():
    """重新生成：已展示过的时刻 ±窗口 整段跳过，不会把同一秒再端上来。"""
    g = grid()
    seen = [10.0, 20.0, 30.0]
    seeds = plan_seeds(g, 15, seen, 1.2, 0.35, random.Random(3))
    assert seeds
    for t in seeds:
        assert all(abs(t - s) >= 1.2 for s in seen)


def test_seeds_never_fall_into_excluded_gap():
    """回归（3.5.0）：以前"先过滤网格点、再按首尾线性插值"，插值会落回被剔掉的空隙。

    线上表现：「重新生成」传了 exclude=[30, 50, 58]，返回的时刻里有 30.33 ——
    距 30 只有 0.33s，等于把上一批的同一秒又截了一张。0.6s 一格的真实网格上，
    多跑几个随机源都得守住 ±window。
    """
    g = grid(161, 0.625)
    seen = [30.0, 50.0, 58.0]
    for seed in range(20):
        seeds = plan_seeds(g, 15, seen, 1.8, 0.35, random.Random(seed))
        assert seeds
        for t in seeds:
            assert all(abs(t - s) >= 1.8 for s in seen), f"seed={seed} t={t}"


def test_short_grid_uses_what_is_left():
    """可用时刻不足 15 个就用多少算多少，别硬凑重复的。"""
    g = grid(8)
    seeds = plan_seeds(g, 15, [], 1.2, 0.0, random.Random(1))
    assert 1 <= len(seeds) <= 8
    assert all(b - a >= 0.4 for a, b in zip(seeds, seeds[1:]))


def test_everything_seen_gives_empty():
    g = grid(20)
    assert plan_seeds(g, 15, g, 1.2, 0.35, random.Random(1)) == []


def test_cluster_is_seed_plus_minus_window():
    """一个时刻 → 前后各 0.6s 共 3 帧；片头不会解到负数。"""
    assert cluster_timestamps(10.0, 3, 0.6, 180.0) == [9.4, 10.0, 10.6]
    assert cluster_timestamps(0.2, 3, 0.6, 180.0) == [0.0, 0.2, 0.8]
    assert cluster_timestamps(10.0, 1, 0.6, 180.0) == [10.0]
    assert cluster_timestamps(10.0, 5, 0.6, 180.0) == [9.4, 9.7, 10.0, 10.3, 10.6]


def test_dupe_blocks_same_moment_and_same_picture():
    kept = [frame(10.0, 0.7, dhash_v=0)]
    assert _dupe(frame(10.2, 0.8, dhash_v=0), kept, CFG, strict=True) is True
    # 时间挨着但画面完全不同：可以放行
    assert _dupe(frame(10.2, 0.8, dhash_v=(1 << 40) - 1), kept, CFG, strict=True) is False
    # 画面很像但隔着好几秒：也算不同画面
    assert _dupe(frame(15.0, 0.8, dhash_v=0), kept, CFG, strict=True) is False


def test_dupe_relax_still_keeps_time_gap():
    kept = [frame(10.0, 0.7, dhash_v=0)]
    # 汉明距离 6：严格档（<8）挡掉，宽松档（<4）放行 —— 凑不满时才这么退让
    assert _dupe(frame(10.1, 0.8, dhash_v=0b111111), kept, CFG, strict=True) is True
    assert _dupe(frame(10.1, 0.8, dhash_v=0b111111), kept, CFG, strict=False) is False


def test_spread_pick_covers_the_remaining_range():
    """补足时也要铺开：不能因为随机就全落在同一段。"""
    rest = [float(t) for t in range(1, 101)]
    picked = spread_pick(rest, 9, 1.2, random.Random(5))
    assert len(picked) == 9
    assert picked[0] < 10 and picked[-1] > 90
