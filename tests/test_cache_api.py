"""设置页的缓存清单与清空接口。

清的是"回忆"：轮次、已选、候选图文件。视频本身和已保存到视频目录的封面都不该被碰。
"""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.config import Config
from app.web import Job, create_app


def make_client():
    app = create_app(Config())
    return TestClient(app), app.state.store


def mk(job_id: str, video: str, status: str = "done", rounds: bool = True,
       picks=None, files: int = 3, created: float | None = None) -> Job:
    j = Job(id=job_id, video=video, exclude=[], count=9, status=status,
            created=created or time.time())
    if rounds:
        j.rounds = [{"n": 1, "covers": [
            {"index": i, "ts": 10.0 + i, "score": 0.9 - i * 0.01,
             "width": 1080, "height": 1920, "cid": f"c{i + 1:02d}", "detail": {}}
            for i in range(3)
        ]}]
    j.picks = list(picks or [])
    j.dir.mkdir(parents=True, exist_ok=True)
    for i in range(files):
        (j.dir / f"c{i + 1:02d}.jpg").write_bytes(b"x" * 100)
    return j


def test_settings_page_and_index_link():
    client, _ = make_client()
    page = client.get("/settings")
    assert page.status_code == 200
    for word in ("设置", "缓存记录", "全部清空", "清空本目录"):
        assert word in page.text
    assert "/api/cache" in page.text
    # 主页面不再有下拉设置面板，按钮只是跳到独立页面（带上当前视频，回来还能接上）
    home = client.get("/")
    assert 'id="setpanel"' not in home.text
    assert "new URL('/settings'" in home.text
    assert "u.searchParams.set('video', curVideo)" in home.text
    assert "restoreFromUrl()" in home.text


def test_cache_empty():
    client, _ = make_client()
    d = client.get("/api/cache").json()
    assert d["dirs"] == []
    assert d["total"]["videos"] == 0
    assert d["jobs_dir"]


def test_cache_groups_by_video_dir_with_rounds_and_picks():
    client, store = make_client()
    store.jobs["a"] = mk("a", "/data/in/one/clip.mp4",
                         picks=[{"round": 1, "index": 1}])
    store.jobs["b"] = mk("b", "/data/in/one/other.mp4")
    store.jobs["c"] = mk("c", "/data/in/two/clip.mp4")

    d = client.get("/api/cache").json()
    assert len(d["dirs"]) == 2
    by_dir = {g["dir"]: g for g in d["dirs"]}
    one = by_dir["/data/in/one"]
    assert sorted(v["name"] for v in one["videos"]) == ["clip.mp4", "other.mp4"]
    assert one["rounds"] == 2 and one["picks"] == 1
    assert one["frames"] == 6 and one["bytes"] == 600
    clip = next(v for v in one["videos"] if v["name"] == "clip.mp4")
    assert clip["rounds"][0]["count"] == 3
    assert clip["rounds"][0]["picks"] == [1]
    assert d["total"]["videos"] == 3
    assert d["total"]["rounds"] == 3


def test_cache_clear_one_dir_keeps_others():
    client, store = make_client()
    store.jobs["a"] = mk("a", "/data/in/one/clip.mp4")
    other = mk("b", "/data/in/two/clip.mp4")
    store.jobs["b"] = other

    r = client.post("/api/cache/clear", json={"dir": "/data/in/one"})
    assert r.status_code == 200
    body = r.json()
    assert body["removed"] == 1 and body["frames"] == 3 and body["bytes"] == 300
    assert body["skipped"] == []
    assert "a" not in store.jobs and "b" in store.jobs
    assert other.dir.is_dir()

    d = client.get("/api/cache").json()
    assert [g["dir"] for g in d["dirs"]] == ["/data/in/two"]


def test_cache_clear_all():
    client, store = make_client()
    store.jobs["a"] = mk("a", "/data/in/one/clip.mp4")
    store.jobs["b"] = mk("b", "/data/in/two/clip.mp4")

    body = client.post("/api/cache/clear", json={"all": True}).json()
    assert body["removed"] == 2
    assert store.jobs == {}
    assert client.get("/api/cache").json()["dirs"] == []


def test_cache_clear_skips_running_job():
    """正在跑的不能清：它的候选图还要发给前端。"""
    client, store = make_client()
    store.jobs["run"] = mk("run", "/data/in/one/clip.mp4", status="running")

    body = client.post("/api/cache/clear", json={"all": True}).json()
    assert body["removed"] == 0
    assert [s["name"] for s in body["skipped"]] == ["clip.mp4"]
    assert "run" in store.jobs
    assert store.jobs["run"].dir.is_dir()


def test_cache_clear_requires_target():
    client, _ = make_client()
    r = client.post("/api/cache/clear", json={})
    assert r.status_code == 400


def test_cache_groups_counts_newest_job_per_video():
    """同一支视频多单（每次重新生成一单）：清单只取最新那单的轮次，占用按目录去重。"""
    client, store = make_client()
    old = mk("old", "/data/in/one/clip.mp4", created=time.time() - 100)
    new = mk("new", "/data/in/one/clip.mp4", picks=[{"round": 1, "index": 0}])
    store.jobs["old"] = old
    store.jobs["new"] = new

    d = client.get("/api/cache").json()
    assert len(d["dirs"]) == 1
    v = d["dirs"][0]["videos"][0]
    assert v["id"] == "new" and v["pick_count"] == 1
    assert d["dirs"][0]["frames"] == 6        # 两个目录各自 3 张，不重复也不漏
