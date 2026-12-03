"""工单列表接口：跑着的排前面，前端右上角「工单」按钮就靠它。

不测调度（串行、409 那些由 Playwright 实测覆盖），只测这条只读接口的形状与排序。
"""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.config import Config
from app.web import Job, create_app


def make_client():
    app = create_app(Config())
    return TestClient(app), app.state.store


def job(job_id: str, status: str, **kw) -> Job:
    j = Job(id=job_id, video=f"/data/in/{job_id}.MP4", exclude=[], count=9, status=status)
    for k, v in kw.items():
        setattr(j, k, v)
    return j


def test_empty_queue():
    client, _ = make_client()
    body = client.get("/api/jobs").json()
    assert body == {"busy": False, "running": 0, "prefetch": False, "jobs": []}


def test_running_first_then_newest():
    client, store = make_client()
    now = time.time()
    store.jobs["old"] = job("old", "done", created=now - 300, finished=now - 200)
    store.jobs["bad"] = job("bad", "failed", created=now - 120, error="probe_failed: x")
    store.jobs["run"] = job("run", "running", created=now - 20, stage="refine",
                            progress=0.72, message="精修候选帧")
    store.jobs["new"] = job("new", "done", created=now - 60, finished=now - 10)

    body = client.get("/api/jobs").json()
    assert [j["id"] for j in body["jobs"]] == ["run", "new", "old", "bad"]
    assert body["running"] == 1
    run = body["jobs"][0]
    assert run["name"] == "run.MP4"
    assert run["stage"] == "refine" and run["progress"] == 0.72
    assert run["message"] == "精修候选帧"


def test_done_job_reports_covers_and_skipped():
    client, store = make_client()
    j = job("done", "done", started=time.time() - 90, finished=time.time())
    j.result = {
        "covers": [{"ts": 1.0}, {"ts": 2.0}],
        "rejected_zero": 3,
    }
    store.jobs["done"] = j
    body = client.get("/api/jobs").json()["jobs"][0]
    assert body["covers"] == 2
    assert body["kicked"] == 3
    assert 85 <= body["elapsed"] <= 95


def test_list_is_capped_at_20():
    client, store = make_client()
    now = time.time()
    for i in range(30):
        store.jobs[f"j{i}"] = job(f"j{i}", "done", created=now - i, finished=now - i + 5)
    assert len(client.get("/api/jobs").json()["jobs"]) == 20
