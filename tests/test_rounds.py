"""轮次 / 选封面 / 保存 的接口行为。

不跑真解码：`/frame`、`/save` 的完整链路由 `qc-test/rounds.py` 端到端覆盖，
这里只钉住"内存里那点状态"——轮次继承、勾选增删、错误码。
"""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.config import Config
from app.web import Job, create_app


def make_client():
    app = create_app(Config())
    return TestClient(app), app.state.store


def job(job_id: str, video: str = "/data/in/clip.mp4", status: str = "done", **kw) -> Job:
    j = Job(id=job_id, video=video, exclude=[], count=9, status=status)
    j.rounds = [{"n": 1, "covers": [
        {"index": i, "ts": 10.0 + i, "score": 0.9 - i * 0.01,
         "width": 1080, "height": 1920, "cid": f"c{i + 1:02d}", "detail": {}}
        for i in range(3)
    ]}]
    for k, v in kw.items():
        setattr(j, k, v)
    return j


def test_round_no_moves_ahead_while_running():
    """跑着的时候 round 指向"下一轮"，别让前端切到历史轮去看实时增量。"""
    j = job("a", status="running")
    assert j.round_no == 2
    j.status = "done"
    assert j.round_no == 1


def test_new_job_inherits_rounds_and_picks():
    """同一支视频再点一次「重新生成」：轮次接着编号，勾选也带过来。"""
    client, store = make_client()
    first = job("first", created=time.time() - 10)
    first.picks = [{"round": 1, "index": 1}]
    store.jobs["first"] = first

    rounds, picks = store._inherit("/data/in/clip.mp4")
    assert [r["n"] for r in rounds] == [1]
    assert picks == [{"round": 1, "index": 1}]

    # 改的是副本，别把上一条工单的数据也改了
    picks.append({"round": 1, "index": 2})
    assert first.picks == [{"round": 1, "index": 1}]


def test_other_video_starts_from_one():
    client, store = make_client()
    store.jobs["first"] = job("first", video="/data/in/other.mp4", created=time.time() - 10)
    rounds, picks = store._inherit("/data/in/clip.mp4")
    assert rounds == [] and picks == []


def test_pick_toggles_and_spans_rounds():
    client, store = make_client()
    store.jobs["j"] = job("j")
    r1 = client.post("/api/pick", json={"job": "j", "round": 1, "index": 0}).json()
    assert r1["on"] is True and r1["picks"] == [{"round": 1, "index": 0}]

    r2 = client.post("/api/pick", json={"job": "j", "round": 1, "index": 2}).json()
    assert len(r2["picks"]) == 2

    # 再点一次同一张 = 取消
    r3 = client.post("/api/pick", json={"job": "j", "round": 1, "index": 0}).json()
    assert r3["on"] is False and r3["picks"] == [{"round": 1, "index": 2}]

    # 显式 on=false 也认（缩略图上的 ✕）
    r4 = client.post("/api/pick", json={"job": "j", "round": 1, "index": 2, "on": False}).json()
    assert r4["picks"] == []


def test_pick_rejects_unknown_candidate():
    client, store = make_client()
    store.jobs["j"] = job("j")
    assert client.post("/api/pick", json={"job": "j", "round": 9, "index": 0}).status_code == 404
    assert client.post("/api/pick", json={"job": "j", "round": 1, "index": 5}).status_code == 404


def test_save_without_picks_is_400():
    client, store = make_client()
    store.jobs["j"] = job("j")
    r = client.post("/api/save", json={"job": "j"})
    assert r.status_code == 400 and "还没有选封面" in r.json()["detail"]


def test_to_dict_exposes_rounds_without_images():
    """轮次里只有时刻和分数，图片走现解 URL —— 别把 path 之类带出去。"""
    client, store = make_client()
    store.jobs["j"] = job("j")
    body = client.get("/api/job/j").json()
    assert body["round"] == 1
    r = body["rounds"][0]
    assert r["n"] == 1 and r["count"] == 3
    cover = r["covers"][0]
    assert cover["ts"] == 10.0 and cover["id"] == "r1-01"
    assert cover["url"] == "/api/job/j/frame/1/0.jpg"
    assert "path" not in cover


def test_video_job_restores_latest_with_rounds_and_picks():
    """A 挑完图切到 B 再切回 A：要能把这支视频最近一单的轮次和已选整份拿回来。"""
    client, store = make_client()
    store.jobs["b"] = job("b", video="/data/in/other.mp4", created=time.time())
    old = job("a1", created=time.time() - 30)
    old.picks = [{"round": 1, "index": 0}]
    new = job("a2", created=time.time() - 5)
    new.rounds.append({"n": 2, "covers": [
        {"index": 0, "ts": 50.0, "score": 0.8, "width": 1080, "height": 1920,
         "cid": "c01", "detail": {}},
    ]})
    new.picks = [{"round": 2, "index": 0}]
    store.jobs.update({"a1": old, "a2": new})

    body = client.get("/api/video/job", params={"video": "/data/in/clip.mp4"}).json()
    assert body["id"] == "a2" and body["restored"] is True
    assert [r["n"] for r in body["rounds"]] == [1, 2]
    assert body["picks"] == [{"round": 2, "index": 0}]
    assert body["round"] == 2 and body["covers"][0]["ts"] == 50.0


def test_video_job_says_not_restored_for_unseen_or_empty():
    client, store = make_client()
    store.jobs["a"] = job("a", video="/data/in/empty.mp4")
    store.jobs["a"].rounds = []          # 一帧都没出：别把空轮次当成"挑过"
    for video in ("/data/in/none.mp4", "/data/in/empty.mp4"):
        r = client.get("/api/video/job", params={"video": video})
        # 没挑过不是错误，200 + restored:false（前端静默忽略，控制台里不刷红）
        assert r.status_code == 200 and r.json() == {"restored": False}


def test_video_job_ignores_failed_retry():
    """最后一单失败了：它继承来的轮次不算新东西，要回到上一个真正出过图的那单。"""
    client, store = make_client()
    good = job("ok", created=time.time() - 20)
    good.picks = [{"round": 1, "index": 2}]
    bad = job("bad", status="failed", created=time.time())
    bad.error = "skipped: no_valid_frame"
    store.jobs.update({"ok": good, "bad": bad})

    body = client.get("/api/video/job", params={"video": "/data/in/clip.mp4"}).json()
    assert body["restored"] is True and body["id"] == "ok"
    assert body["picks"] == [{"round": 1, "index": 2}]
    assert body["covers"][0]["url"] == "/api/job/ok/frame/1/0.jpg"


def test_inherit_tags_owner_and_keeps_cid():
    """继承轮次时记住这一格属于上一单的哪个目录：既能精确取图，也不会串批。"""
    client, store = make_client()
    store.jobs["first"] = job("first")
    rounds, _ = store._inherit("/data/in/clip.mp4")
    c = rounds[0]["covers"][0]
    assert c["cid"] == "c01" and c["owner"] == "first"
    # 原件不动
    assert "owner" not in store.jobs["first"].rounds[0]["covers"][0]


def test_inherit_keeps_original_owner_across_rounds_of_rounds():
    """第三单继承第二单时，别把 owner 改成第二单——图其实还在第一单目录里。"""
    client, store = make_client()
    first = job("first")
    second = job("second", created=time.time() - 10)
    second.rounds = [{"n": 1, "covers": [{"index": 0, "ts": 10.0, "score": 0.9,
                                          "cid": "c01", "owner": "first"}]}]
    store.jobs.update({"first": first, "second": second})
    rounds, _ = store._inherit("/data/in/clip.mp4")
    assert rounds[0]["covers"][0]["owner"] == "first"


def test_frame_never_serves_foreign_cid(tmp_path, monkeypatch):
    """历史轮次带着别人的 cid：宁可按时刻现解（这里视频不存在 → 500），也不能把别批的图发出去。"""
    import app.web as web
    monkeypatch.setattr(web, "JOBS_DIR", tmp_path)
    client, store = make_client()
    j = job("j2")
    j.result = {"covers": [{"id": "c09", "ts": 99.0, "score": 0.5,
                            "width": 1080, "height": 1920}]}   # 本单只有 c09
    store.jobs["j2"] = j
    j.dir.mkdir(parents=True, exist_ok=True)
    (j.dir / "c01.jpg").write_bytes(b"FOREIGN-BATCH-IMAGE")
    assert j.rounds[0]["covers"][0]["cid"] == "c01"

    r = client.get("/api/job/j2/frame/1/0.jpg")
    assert r.status_code != 200 or r.content != b"FOREIGN-BATCH-IMAGE"


def test_frame_serves_own_batch_file(tmp_path, monkeypatch):
    """本单自己那一轮的 cid 仍然走文件捷径，不必每格都重新解码。"""
    import app.web as web
    monkeypatch.setattr(web, "JOBS_DIR", tmp_path)
    client, store = make_client()
    j = job("j1")
    j.result = {"covers": [{"id": "c01", "ts": 10.0, "score": 0.9,
                            "width": 1080, "height": 1920}]}
    store.jobs["j1"] = j
    j.dir.mkdir(parents=True, exist_ok=True)
    (j.dir / "c01.jpg").write_bytes(b"OWN-BATCH-IMAGE")
    r = client.get("/api/job/j1/frame/1/0.jpg")
    assert r.status_code == 200 and r.content == b"OWN-BATCH-IMAGE"


def test_frame_serves_owner_file_not_the_new_jobs_same_name(tmp_path, monkeypatch):
    """历史轮次带 owner：要读它出图那一单的目录，绝不能读本单目录里的同名文件。"""
    import app.web as web
    monkeypatch.setattr(web, "JOBS_DIR", tmp_path)
    client, store = make_client()
    old_dir = tmp_path / "olddir"
    old_dir.mkdir(parents=True)
    (old_dir / "c01.jpg").write_bytes(b"REAL-ROUND-ONE-IMAGE")

    j = job("j3")                       # 本单复核过的第二批，同名 c01 是别的图
    j.rounds = [{"n": 1, "covers": [{"index": 0, "ts": 10.0, "score": 0.9,
                                     "cid": "c01", "owner": "olddir"}]}]
    j.result = {"covers": [{"id": "c01", "ts": 40.0, "score": 0.7,
                            "width": 1080, "height": 1920}]}
    store.jobs["j3"] = j
    j.dir.mkdir(parents=True, exist_ok=True)
    (j.dir / "c01.jpg").write_bytes(b"WRONG-NEW-BATCH-IMAGE")

    r = client.get("/api/job/j3/frame/1/0.jpg")
    assert r.status_code == 200 and r.content == b"REAL-ROUND-ONE-IMAGE"
