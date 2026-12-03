"""粗采样缓存：同一支视频 + 同一套采样/评分配置，重新生成时直接复用上一轮的打分结果。

为什么值得存：一段 3 分钟的 4K 原片，粗采样要 100~150 秒，全部花在"解码 161 帧"上；
而「重新生成」只是换一批种子，采样的 161 帧和分数一个都不会变。存下来（约 6MB/视频）
就能让第二次点按钮从 160 秒掉到 20 秒级。

缓存键必须覆盖一切会影响"帧 + 分数"的东西，否则改了阈值却拿到旧分数，问题极难查：

    视频真实路径 + size + mtime
    采样参数（间隔/上限/掐头去尾/宽度/LUT/自适应/引擎）
    打分参数全量（阈值 + 权重 + 模型路径）
    CACHE_VERSION（Frame/Face 结构或打分语义变了就 +1）

任何一项不同 → 键不同 → 自然 miss，不用手写失效规则。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path

from .config import Config
from .models import Face, Frame

log = logging.getLogger("stagecover")

CACHE_VERSION = 3          # 3：改成"按时刻存簇冠军"，旧的整批粗采样缓存不能混用
META = "meta.json"


def cache_root(cfg: Config) -> Path:
    if cfg.sample.cache_dir:
        return Path(cfg.sample.cache_dir)
    return Path(cfg.app.default_output) / ".sc-cache"


def _video_stamp(video: Path) -> str:
    try:
        st = video.stat()
        return f"{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return "0|0"


def make_key(video: Path, cfg: Config, engine: str) -> str:
    s = cfg.sample
    payload = {
        "v": CACHE_VERSION,
        "interval": s.interval,
        "max_samples": s.max_samples,
        "min_samples": s.min_samples,
        "trim": [s.head_trim, s.tail_trim],
        "width": s.coarse_width,
        "lut": s.lut,
        "adaptive": [bool(s.adaptive), s.adaptive_budget, s.adaptive_max],
        "engine": engine,
        # 阈值或权重一改，分数就变，必须一起进键
        "scoring": dict(cfg.scoring.__dict__),
    }
    raw = (f"{video.resolve()}|{_video_stamp(video)}|"
           + json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def make_cluster_key(video: Path, cfg: Config) -> str:
    """按"时刻 -> 簇冠军"缓存的键：只跟解码宽度、每簇帧数、窗口和打分参数有关。

    与 make_key 分开，是因为现在的首轮根本不做 161 点粗采样 —— 只有解码过的时刻
    会被记下来，同一个时刻第二次再看就是零解码。
    """
    s = cfg.sample
    payload = {
        "v": CACHE_VERSION, "kind": "cluster",
        "width": s.refine_width, "per": s.refine_per_pick,
        "window": s.refine_window, "lut": s.lut,
        "scoring": dict(cfg.scoring.__dict__),
    }
    raw = (f"{video.resolve()}|{_video_stamp(video)}|"
           + json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()



def _face_to_dict(f: Face) -> dict:
    return {"x": f.x, "y": f.y, "w": f.w, "h": f.h, "score": f.score,
            "front": bool(f.frontal), "occ": bool(f.occluded),
            "lm": [[float(a), float(b)] for a, b in (f.landmarks or [])]}


def _face_from_dict(d: dict) -> Face:
    return Face(x=float(d["x"]), y=float(d["y"]), w=float(d["w"]), h=float(d["h"]),
                score=float(d.get("score", 0.0)), frontal=bool(d.get("front", True)),
                occluded=bool(d.get("occ", False)),
                landmarks=[(float(a), float(b)) for a, b in (d.get("lm") or [])] or None)


def _frame_to_dict(f: Frame, name: str) -> dict:
    return {"file": name, "ts": f.ts, "seed": f.seed_ts,
            "w": f.width, "h": f.height, "stage": f.stage,
            "dhash": int(f.dhash), "score": f.score, "valid": bool(f.valid),
            "reason": f.reason or "", "detail": f.detail or {},
            "faces": [_face_to_dict(x) for x in (f.faces or [])]}


class CoarseCache:
    """LRU 目录缓存：每个视频一个子目录，装 161 张 800px 缩略图 + meta.json。"""

    def __init__(self, root: Path, entries: int = 20, max_mb: float = 512.0):
        self.root = Path(root)
        self.entries = max(1, int(entries))
        self.max_bytes = int(max_mb * 1024 * 1024)
        self._warned = False

    # ------------------------------------------------------------------ api
    def load(self, key: str) -> list[Frame] | None:
        d = self.root / key[:2] / key
        meta_path = d / META
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if meta.get("version") != CACHE_VERSION:
            return None
        frames: list[Frame] = []
        for row in meta.get("frames") or []:
            p = d / str(row.get("file") or "")
            if not p.is_file():
                return None                      # 图缺一张就整体作废，别用半份数据
            frames.append(Frame(
                path=str(p), ts=float(row["ts"]), width=int(row.get("w") or 0),
                height=int(row.get("h") or 0), stage=str(row.get("stage") or "coarse"),
                dhash=int(row.get("dhash") or 0), score=float(row.get("score") or 0.0),
                valid=bool(row.get("valid", True)), reason=str(row.get("reason") or ""),
                faces=[_face_from_dict(x) for x in (row.get("faces") or [])],
                detail=dict(row.get("detail") or {}),
                seed_ts=float(row.get("seed") or 0.0)))
        if not frames:
            return None
        try:
            os.utime(meta_path, None)            # 命中即刷新 LRU
        except OSError:
            pass
        return frames

    def save(self, key: str, frames: list[Frame]) -> None:
        if not frames:
            return
        final = self.root / key[:2] / key
        tmp = self.root / key[:2] / f".tmp-{uuid.uuid4().hex[:8]}"
        try:
            tmp.mkdir(parents=True, exist_ok=True)
            rows = []
            for i, f in enumerate(frames):
                src = Path(f.path)
                if not src.is_file():
                    continue
                name = f"{i:04d}{src.suffix or '.jpg'}"
                shutil.copyfile(src, tmp / name)
                rows.append(_frame_to_dict(f, name))
            if not rows:
                shutil.rmtree(tmp, ignore_errors=True)
                return
            (tmp / META).write_text(json.dumps(
                {"version": CACHE_VERSION, "created": round(time.time(), 3), "frames": rows},
                ensure_ascii=False), encoding="utf-8")
            if final.exists():
                shutil.rmtree(final, ignore_errors=True)
            os.replace(tmp, final)
        except OSError as exc:
            shutil.rmtree(tmp, ignore_errors=True)
            if not self._warned:                 # 输出目录只读之类：说一次就够
                self._warned = True
                log.warning("缓存写入失败（%s），本次不缓存：%r", final, exc)
            return
        self.evict()

    # ------------------------------------------------- 按时刻存档（簇冠军）
    def load_map(self, key: str) -> dict[float, Frame]:
        """{种子时刻: 该簇的最高分帧}。命中就是零解码。"""
        frames = self.load(key) or []
        out: dict[float, Frame] = {}
        for f in frames:
            seed = round(f.seed_ts or f.ts, 3)
            out[seed] = f
        return out

    def save_map(self, key: str, pairs: dict[float, Frame]) -> None:
        """只存簇冠军：一个时刻一张图，161 个时刻全跑过也就 ~24MB/视频。"""
        if not pairs:
            return
        by_seed = dict(self.load_map(key))
        for seed, f in pairs.items():
            by_seed[round(float(seed), 3)] = f
        self.save(key, [by_seed[s] for s in sorted(by_seed)])

    def evict(self) -> None:
        try:
            dirs = [p for p in self.root.glob("*/*") if p.is_dir() and not p.name.startswith(".")]
        except OSError:
            return
        rows = []
        for d in dirs:
            meta = d / META
            try:
                rows.append((meta.stat().st_mtime if meta.exists() else 0.0, _dir_size(d), d))
            except OSError:
                continue
        rows.sort(key=lambda r: r[0])             # 最旧的先删
        total = sum(r[1] for r in rows)
        while rows and (len(rows) > self.entries or total > self.max_bytes):
            _, size, d = rows.pop(0)
            shutil.rmtree(d, ignore_errors=True)
            total -= size

    def clear(self) -> int:
        n = 0
        try:
            for d in list(self.root.glob("*/*")):
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
                    n += 1
        except OSError:
            pass
        return n

    def stats(self) -> dict:
        try:
            dirs = [p for p in self.root.glob("*/*") if p.is_dir() and not p.name.startswith(".")]
        except OSError:
            dirs = []
        size = sum(_dir_size(d) for d in dirs)
        return {"entries": len(dirs), "bytes": size, "root": str(self.root),
                "capacity": self.entries, "max_bytes": self.max_bytes}


def _dir_size(d: Path) -> int:
    total = 0
    try:
        for p in d.iterdir():
            if p.is_file():
                total += p.stat().st_size
    except OSError:
        pass
    return total
