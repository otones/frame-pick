"""工单调度：串行队列的取活/退出逻辑。

这里只测状态机，不真的抽帧 —— `_run` 换成立刻返回的假实现。
起因：线上出现过一次工单永远挂在 `queued`（`busy:false`）—— 上一单刚跑完、工作线程
还活着但已经决定退出，`submit` 看到 `is_alive()` 为真就不起新线程，新工单没人取。
"""
from __future__ import annotations

import threading
import time

import pytest
from fastapi import HTTPException

from app.config import Config
from app.web import CoverRequest, Job, JobStore


def fake_store() -> JobStore:
    store = JobStore(Config())

    def _run(job: Job):
        job.status, job.finished = "done", time.time()

    store._run = _run            # type: ignore[method-assign]
    return store


def wait_done(store: JobStore, job: Job, timeout: float = 5.0) -> None:
    end = time.time() + timeout
    while job.status != "done" and time.time() < end:
        time.sleep(0.01)
    assert job.status == "done", f"工单没跑完：{job.status}"
    # 收尾：让工作线程把 busy/worker 复位
    end = time.time() + timeout
    while store.busy and time.time() < end:
        time.sleep(0.01)


def test_worker_clears_itself_when_queue_drains():
    """队列空时退出必须把 worker 置空，否则 submit 会误判"有人在岗"。"""
    store = fake_store()
    store.worker = threading.Thread(target=store._loop, daemon=True)
    store.queue.clear()
    store._loop()                                  # 同步跑一轮：空队列 → 立即退出
    assert store.worker is None
    assert store.busy is False


def test_queued_job_runs_after_worker_restart():
    store = fake_store()
    job = Job(id="q1", video="/data/in/q1.MP4", exclude=[], count=9)
    store.jobs["q1"] = job
    store.queue.append("q1")
    store._ensure_worker()
    wait_done(store, job)
    assert store.worker is None and store.busy is False


def test_submit_right_after_previous_job_does_not_stick_in_queue():
    """连点两次生成（第二单在上一单刚结束时提交）不该卡在 queued。"""
    store = fake_store()
    first = store.submit(CoverRequest(video="/data/in/a.MP4"))
    wait_done(store, first)
    second = store.submit(CoverRequest(video="/data/in/b.MP4"))
    wait_done(store, second)
    assert second.status == "done"


def test_submit_rejects_while_busy():
    store = fake_store()
    store.busy = True
    with pytest.raises(HTTPException) as err:
        store.submit(CoverRequest(video="/data/in/a.MP4"))
    assert err.value.status_code == 409
