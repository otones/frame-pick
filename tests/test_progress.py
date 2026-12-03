"""进度感知：ETA 与「出一张显示一张」。

ETA 只用作业自身的进度速率外推，不依赖视频；这里测三件事：没进度时不乱报、
跑起来后随进度收敛、结束后归零。covers 在跑的过程里就是增量的（前端靠它插位）。
"""
from __future__ import annotations

import time

from app.web import Job, _on_event


def job(**kw) -> Job:
    j = Job(id="j1", video="/data/in/a.MP4", exclude=[], count=9, status="running")
    j.started = time.time() - 30
    for k, v in kw.items():
        setattr(j, k, v)
    return j


def test_eta_zero_before_and_after():
    idle = job(status="queued", progress=0.0)
    assert idle.eta() == 0.0
    done = job(status="done", progress=1.0)
    assert done.eta() == 0.0


def test_eta_uses_prior_before_samples():
    j = job(progress=0.06)                      # 刚开工，还没有速率样本
    assert 100 <= j.eta() <= 200


def test_eta_shrinks_as_pace_builds():
    j = job()
    j.pace, j.progress = 0.01, 0.5              # 每秒 1% → 还剩 50 秒
    assert 45 <= j.eta() <= 55
    j.progress = 0.9
    assert 5 <= j.eta() <= 15


def test_eta_is_clamped():
    j = job()
    j.pace, j.progress = 1e-6, 0.01
    assert j.eta() <= 900
    j.pace, j.progress = 10.0, 0.99
    assert j.eta() >= 1.0


def test_stage_events_move_progress_and_pace():
    j = job()
    j.pace_t, j.pace_p, j.created = time.time() - 5, 0.0, time.time() - 8
    _on_event(j, {"event": "stage", "name": "sample", "text": "逐个看 15 个时刻（每处 3 帧）"})
    assert j.stage == "sample" and j.message.startswith("逐个看")
    _on_event(j, {"event": "cover", "done": 3, "total": 9, "text": "已出 3/9 张"})
    assert 0.30 < j.progress < 0.45
    assert j.message == "已出 3/9 张"
    _on_event(j, {"event": "cover", "done": 9, "total": 9})
    assert j.progress > 0.95


def test_note_event_only_updates_message():
    j = job(progress=0.2, stage="sample")
    _on_event(j, {"event": "note", "text": "这幅画面判了遮挡，跳过"})
    assert j.progress == 0.2 and "遮挡" in j.message


def test_live_covers_are_sorted_by_score_while_running():
    """跑着的时候：已经出图的按分数排好发出去，名次随着新图到达而变化。"""
    j = job(progress=0.5)
    j.live = [
        {"id": "c01", "ts": 12.0, "score": 0.42, "width": 1920, "height": 1080,
         "path": "/tmp/a/c01.jpg", "detail": {}, "index": -1},
        {"id": "c02", "ts": 30.0, "score": 0.71, "width": 1920, "height": 1080,
         "path": "/tmp/a/c02.jpg", "detail": {}, "index": -1},
    ]
    body = j.to_dict()
    assert [c["id"] for c in body["covers"]] == ["c02", "c01"]   # 高分在前
    assert [c["index"] for c in body["covers"]] == [0, 1]
    assert body["covers"][0]["url"].endswith("/img/c02")

    j.status = "done"
    j.result = {"covers": j.live}
    assert [c["id"] for c in j.to_dict()["covers"]] == ["c02", "c01"]


def test_eta_is_stage_aware():
    """采样进度到一半、已花 30 秒 → 还剩 30 秒，再加出图的历史耗时。"""
    j = job(stage="sample", stage_t0=time.time() - 30, stage_frac=0.5)
    j.shares = {"sample": 60.0, "render": 4.0}
    assert 30 <= j.eta() <= 38


def test_eta_falls_back_to_stage_prior_at_stage_start():
    """阶段刚开头还没有完成比例：先按该阶段历史耗时的一半估，别报 1 秒。"""
    j = job(stage="sample", stage_t0=time.time(), stage_frac=0.0)
    j.shares = {"sample": 30.0, "render": 4.0}
    assert 17 <= j.eta() <= 24


def test_store_learns_stage_durations_but_skips_cached_jobs():
    from app.web import JobStore, STATIC_STAGE_SEC
    from app.config import Config

    store = JobStore(Config())
    fresh = job(status="done")
    fresh.stage, fresh.stage_t0 = "sample", time.time() - 100
    fresh.stage_log = {"sample": 100.0, "render": 5.0}
    store._learn(fresh)
    assert store.stage_sec["sample"] > STATIC_STAGE_SEC["sample"]     # 学到更慢的实况
    assert store.stage_sec["render"] < STATIC_STAGE_SEC["render"]

    cached = job(status="done")
    cached.result = {"cached": True}
    cached.stage, cached.stage_t0 = "sample", time.time() - 0.1
    cached.stage_log = {"sample": 0.1}
    before = dict(store.stage_sec)
    store._learn(cached)
    assert store.stage_sec == before                                   # 缓存单不污染先验
