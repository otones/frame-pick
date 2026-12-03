"""粗采样缓存：重新生成能跳过 100 秒解码，全靠这里存得对、失效得准。

重点不是"能存能读"，而是**改了任何影响分数的东西必须 miss**——否则用户调了阈值，
拿到的还是旧分数，那种问题几乎无法从现象反推。
"""
from __future__ import annotations

from pathlib import Path

from app.cache import CACHE_VERSION, CoarseCache, cache_root, make_cluster_key, make_key
from app.config import Config
from app.models import Face, Frame


def cfg(tmp: Path, **kw) -> Config:
    c = Config()
    c.sample.cache_dir = str(tmp / "cache")
    for k, v in kw.items():
        setattr(c.sample, k, v)
    return c


def frames(tmp: Path, n: int = 3) -> list[Frame]:
    src = tmp / "src"
    src.mkdir(exist_ok=True)
    out = []
    for i in range(n):
        p = src / f"{i}.jpg"
        p.write_bytes(b"\xff\xd8\xff" + bytes([i]) * 64)
        out.append(Frame(path=str(p), ts=1.0 + i, width=800, height=600, dhash=i,
                         score=0.7 - i * 0.1, valid=True,
                         faces=[Face(x=10, y=20, w=30, h=40, score=0.9,
                                     landmarks=[(11.0, 21.0), (12.0, 22.0)],
                                     frontal=False, occluded=True)],
                         detail={"occ_p": 0.2, "eyes_open": 0.9}))
    return out


def test_roundtrip_keeps_everything_scoring_needs(tmp_path):
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 20, 64)
    key = make_key(tmp_path / "v.mp4", c, "seek")
    assert store.load(key) is None                       # 第一次必然 miss

    store.save(key, frames(tmp_path))
    got = store.load(key)
    assert got is not None and len(got) == 3
    f = got[1]
    assert (f.ts, f.dhash, round(f.score, 3)) == (2.0, 1, 0.6)
    assert f.detail["eyes_open"] == 0.9
    assert f.faces[0].occluded and not f.faces[0].frontal
    assert f.faces[0].landmarks[0] == (11.0, 21.0)
    assert Path(f.path).is_file()                         # 图跟着搬进缓存目录


def test_key_changes_when_scoring_changes(tmp_path):
    a = cfg(tmp_path)
    b = cfg(tmp_path)
    b.scoring.face_blur_reject = 200.0                    # 阈值一改，分数就不是一回事
    v = tmp_path / "v.mp4"
    assert make_key(v, a, "seek") != make_key(v, b, "seek")

    c = cfg(tmp_path)
    c.scoring.weights["smile"] = 0.5
    assert make_key(v, a, "seek") != make_key(v, c, "seek")


def test_key_changes_when_sampling_or_engine_changes(tmp_path):
    a = cfg(tmp_path)
    v = tmp_path / "v.mp4"
    assert make_key(v, a, "seek") != make_key(v, a, "segment")
    b = cfg(tmp_path, adaptive_max=64)
    assert make_key(v, a, "seek") != make_key(v, b, "seek")


def test_key_ignores_output_settings_and_tracks_mtime(tmp_path):
    a = cfg(tmp_path)
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x" * 32)
    b = cfg(tmp_path)
    b.output.naming = "{clip}-other.jpg"
    b.output.width = 1280
    assert make_key(v, a, "seek") == make_key(v, b, "seek")   # 出图参数不影响采样

    first = make_key(v, a, "seek")
    v.write_bytes(b"x" * 64)                                  # 文件变了（重剪/替换）
    assert make_key(v, a, "seek") != first


def test_missing_image_invalidates_entire_entry(tmp_path):
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 20, 64)
    key = make_key(tmp_path / "v.mp4", c, "seek")
    store.save(key, frames(tmp_path, 4))
    victim = next((cache_root(c) / key[:2] / key).glob("*.jpg"))
    victim.unlink()
    assert store.load(key) is None                        # 缺一张就整体作废


def test_corrupt_meta_is_a_miss(tmp_path):
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 20, 64)
    key = make_key(tmp_path / "v.mp4", c, "seek")
    store.save(key, frames(tmp_path))
    (cache_root(c) / key[:2] / key / "meta.json").write_text("{oops", encoding="utf-8")
    assert store.load(key) is None


def test_version_bump_invalidates(tmp_path, monkeypatch):
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 20, 64)
    key = make_key(tmp_path / "v.mp4", c, "seek")
    store.save(key, frames(tmp_path))
    assert store.load(key) is not None
    monkeypatch.setattr("app.cache.CACHE_VERSION", CACHE_VERSION + 1)
    assert store.load(key) is None                        # 结构变了，老缓存不许再用


def test_lru_keeps_newest_entries(tmp_path):
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 2, 512)
    keys = []
    for i in range(3):
        k = make_key(tmp_path / f"v{i}.mp4", c, "seek")
        keys.append(k)
        store.save(k, frames(tmp_path))
    left = store.stats()["entries"]
    assert left == 2
    assert store.load(keys[-1]) is not None               # 最新的那条一定还在


def test_stats_reports_disk_usage(tmp_path):
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 20, 64)
    store.save(make_key(tmp_path / "v.mp4", c, "seek"), frames(tmp_path, 5))
    s = store.stats()
    assert s["entries"] == 1 and s["bytes"] > 0
    assert s["root"].endswith("cache")


# ------------------------------------------------------- 按时刻存档（簇冠军）
def test_cluster_map_is_keyed_by_seed_not_by_frame(tmp_path):
    """一个时刻只留一张（簇冠军）：161 个时刻全跑过也就 ~24MB/视频。"""
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 20, 64)
    key = make_cluster_key(tmp_path / "v.mp4", c)
    assert store.load_map(key) == {}

    fr = frames(tmp_path, 3)
    for i, f in enumerate(fr):
        f.seed_ts = 10.0 + i * 10.0
    store.save_map(key, {f.seed_ts: f for f in fr})
    got = store.load_map(key)
    assert sorted(got) == [10.0, 20.0, 30.0]
    assert got[20.0].ts == 2.0                      # 帧时间点原样保留
    assert Path(got[20.0].path).is_file()


def test_cluster_map_merges_instead_of_replacing(tmp_path):
    """第二批保存不能把第一批抹掉，否则每次重生成都要重新解码。"""
    c = cfg(tmp_path)
    store = CoarseCache(cache_root(c), 20, 64)
    key = make_cluster_key(tmp_path / "v.mp4", c)
    first = frames(tmp_path, 2)
    for i, f in enumerate(first):
        f.seed_ts = 5.0 + i
    store.save_map(key, {f.seed_ts: f for f in first})

    more = frames(tmp_path, 1)
    more[0].seed_ts = 99.0
    store.save_map(key, {99.0: more[0]})
    assert sorted(store.load_map(key)) == [5.0, 6.0, 99.0]


def test_cluster_key_ignores_coarse_sampling_settings(tmp_path):
    """首轮已经不做粗采样了：改抽稀点数不该让时刻缓存失效。"""
    a = cfg(tmp_path)
    b = cfg(tmp_path, adaptive_max=64, engine="segment")
    v = tmp_path / "v.mp4"
    assert make_cluster_key(v, a) == make_cluster_key(v, b)

    c = cfg(tmp_path, refine_per_pick=5)            # 每簇帧数变了，结果就不一样
    assert make_cluster_key(v, a) != make_cluster_key(v, c)
    d = cfg(tmp_path)
    d.scoring.face_q_reject = 0.2                   # 阈值一改，冠军可能换人
    assert make_cluster_key(v, a) != make_cluster_key(v, d)
