"""目录列表要带上「哪支视频挑过几张」。

切目录再回来时，前端靠这个标记把记录接回去（`autoPickInDir`）：
没有它，右栏会一直挂着别的目录的视频，用户看到的就是"记录丢了"。
"""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.config import Config
from app.web import Job, create_app


def make_client(root):
    cfg = Config()
    cfg.app.allow_roots = [str(root)]
    cfg.app.media_root = str(root)
    app = create_app(cfg)
    return TestClient(app), app.state.store


def make_video(root, name: str) -> str:
    p = root / name
    p.write_bytes(b"0" * 4096)
    return str(p)


def seed_job(store, job_id: str, video: str, picks: int = 0,
             status: str = "done", created: float | None = None) -> Job:
    j = Job(id=job_id, video=video, exclude=[], count=9, status=status,
            created=created or time.time())
    j.rounds = [{"n": 1, "covers": [
        {"index": i, "ts": 10.0 + i, "score": 0.9 - i * 0.01,
         "width": 1080, "height": 1920, "cid": f"c{i + 1:02d}", "detail": {}}
        for i in range(3)
    ]}]
    j.picks = [{"round": 1, "index": i} for i in range(picks)]
    j.dir.mkdir(parents=True, exist_ok=True)
    with store.lock:
        store.jobs[j.id] = j
    return j


def by_name(payload, name: str) -> dict:
    return next(v for v in payload["videos"] if v["name"] == name)


def test_browse_reports_pick_count_per_video(tmp_path):
    client, store = make_client(tmp_path)
    a = make_video(tmp_path, "a.mp4")
    make_video(tmp_path, "b.mp4")
    seed_job(store, "j1", a, picks=2)

    data = client.get("/api/browse", params={"dir": str(tmp_path)}).json()
    assert by_name(data, "a.mp4")["picks"] == 2
    assert by_name(data, "a.mp4")["job_at"] > 0
    assert by_name(data, "b.mp4")["picks"] == 0
    assert by_name(data, "b.mp4")["job_at"] == 0


def test_browse_marks_latest_job_of_same_video(tmp_path):
    client, store = make_client(tmp_path)
    a = make_video(tmp_path, "a.mp4")
    seed_job(store, "old", a, picks=1, created=1000.0)
    seed_job(store, "new", a, picks=3, created=2000.0)

    data = client.get("/api/browse", params={"dir": str(tmp_path)}).json()
    item = by_name(data, "a.mp4")
    assert item["picks"] == 3
    assert item["job_at"] == 2000.0


def test_browse_ignores_failed_and_empty_jobs(tmp_path):
    client, store = make_client(tmp_path)
    a = make_video(tmp_path, "a.mp4")
    b = make_video(tmp_path, "b.mp4")
    seed_job(store, "bad", a, picks=4, status="failed")
    empty = Job(id="empty", video=b, exclude=[], count=9, status="done")
    with store.lock:
        store.jobs[empty.id] = empty

    data = client.get("/api/browse", params={"dir": str(tmp_path)}).json()
    assert by_name(data, "a.mp4")["picks"] == 0     # 失败的一单不算数
    assert by_name(data, "b.mp4")["picks"] == 0     # 没有轮次也不算挑过
