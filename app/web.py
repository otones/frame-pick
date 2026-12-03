"""Web UI + JSON API (FastAPI).

One screen, one decision: pick a video on the left, get nine ranked candidates
on the right, click the one you want — that click is what writes the file.
All the heavy lifting lives in `pipeline.CoverMaker`, so the UI stays disposable.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field, field_validator

from . import ffmpeg_io, render
from .config import Config
from .imgio import imread
from .pipeline import MAX_CANDIDATES, CoverMaker
from .settings import Settings

log = logging.getLogger("stagecover")

MAX_JOBS_KEPT = 8
MAX_ROUNDS = 20          # 一支视频最多往回翻多少轮（每轮约 9 条时刻+分数，几十 KB）
JOBS_DIR = Path(tempfile.gettempdir()) / "stagecover-jobs"

# ETA 用的阶段顺序与耗时先验（跑过一单之后由 JobStore 用真实耗时替换）
STAGE_ORDER = ["sample", "render"]
STATIC_STAGE_SEC = {"sample": 26.0, "render": 6.0}


class CoverRequest(BaseModel):
    video: str = Field(..., description="视频绝对路径（需位于 allow_roots 内）")
    exclude: list[float] = Field(default_factory=list, description="已展示过的候选时间点")
    count: int = Field(0, description="候选张数，0 = 用配置默认值")

    @field_validator("exclude", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return v or []


class SettingsPatch(BaseModel):
    prefetch: bool | None = None
    clusters: int | None = None
    per_pick: int | None = None


class PickRequest(BaseModel):
    """勾选/取消一张封面。一个视频可以选多张，也可以跨轮次选。"""
    job: str
    round: int = Field(..., ge=1)
    index: int = Field(..., ge=0, le=MAX_CANDIDATES - 1)
    on: bool | None = None          # None = 切换；true/false = 明确设置


class SaveRequest(BaseModel):
    """把已勾选的封面写进视频所在目录：`视频名-1.jpg`、`-2.jpg`…"""
    job: str


class ClearCacheRequest(BaseModel):
    """清缓存：`all=true` 整清，或指定一个视频目录。"""
    all: bool = False
    dir: str | None = None


@dataclass
class Job:
    id: str
    video: str
    exclude: list[float]
    count: int
    status: str = "queued"          # queued | running | done | failed
    created: float = field(default_factory=time.time)
    started: float = 0.0
    finished: float = 0.0
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    error: str = ""
    result: dict = field(default_factory=dict)
    live: list[dict] = field(default_factory=list)  # 已出图的候选（到达顺序）
    # ---- 轮次：只记时刻 + 分数，不存图 ----
    # [{n: 1, covers: [{index, ts, score, detail, width, height}]}]
    # 切到某一轮时按 ts 回原视频重新解码渲染（见 job_frame）。
    rounds: list[dict] = field(default_factory=list)
    # 用户勾选的封面（可多张、可跨轮）：[{round, index}]
    picks: list[dict] = field(default_factory=list)
    dirname: str = ""                                       # 复用了后台预跑的目录时指过去
    pace: float = 0.0                                       # 进度速率 EMA，用于算 ETA
    pace_t: float = 0.0
    pace_p: float = 0.0
    stage_t0: float = 0.0                                   # 当前阶段开始时刻
    stage_frac: float = 0.0                                 # 当前阶段完成比例
    stage_log: dict[str, float] = field(default_factory=dict)
    shares: dict[str, float] = field(default_factory=dict)   # 各阶段耗时先验（JobStore 学习）
    eta_hist: list[float] = field(default_factory=list)
    eta_t: float = 0.0
    eta_t: float = 0.0

    @property
    def dir(self) -> Path:
        return JOBS_DIR / (self.dirname or self.id)

    def eta(self) -> float:
        """预计还要多少秒：当前阶段的实测速度 + 后续阶段的耗时先验，取中位数防跳。"""
        if self.status not in {"running"} or self.progress >= 0.995:
            return 0.0
        shares = self.shares or STATIC_STAGE_SEC
        stage = self.stage if self.stage in STAGE_ORDER else ""
        if self.stage_frac > 0.2 and self.stage_t0:
            spent = time.time() - self.stage_t0
            rem = spent * (1.0 - self.stage_frac) / self.stage_frac
        elif stage:
            rem = shares.get(stage, 20.0) * 0.6      # 还没比例可用：按该阶段的历史耗时估
        else:
            rem = (1.0 - self.progress) / max(self.pace or 0.006, 1e-6)
        if stage:
            for later in STAGE_ORDER[STAGE_ORDER.index(stage) + 1:]:
                rem += shares.get(later, 5.0)
        rem = max(1.0, min(900.0, rem))
        now = time.time()
        if now - self.eta_t < 1.5:               # 一秒一次轮询，别每轮都塞历史
            return rem
        self.eta_hist.append(rem)
        del self.eta_hist[:-5]
        self.eta_t = now
        ordered = sorted(self.eta_hist)
        return ordered[(len(ordered) - 1) // 2]

    def ordered(self) -> list[dict]:
        """候选按分数排（名次即 index）。文件名用稳定 id，排序不改名。"""
        covers = list(self.result.get("covers") or [])
        covers.sort(key=lambda c: (-float(c.get("score") or 0.0), float(c.get("ts") or 0.0)))
        return covers

    def round_covers(self, n: int) -> list[dict]:
        """第 `n` 轮（1 起）的候选；不在 rounds 里就返回空。"""
        for r in self.rounds:
            if r.get("n") == n:
                return r.get("covers") or []
        return []

    @property
    def round_no(self) -> int:
        """正在进行（或最新完成）的轮号。跑着的时候是"下一轮"，别让它指到历史轮。"""
        if not self.rounds:
            return 1 if self.status in {"queued", "running"} else 0
        last = self.rounds[-1]["n"]
        return last + 1 if self.status in {"queued", "running"} else last

    def to_dict(self) -> dict:
        covers = self.ordered()
        payload = [_row(self, c, i) for i, c in enumerate(covers)]
        if not payload and self.live:
            # 还在跑：把已经出图的按分数排好先发出去，前端逐张插位 + 过渡动画
            rows = sorted(self.live, key=lambda c: (-c["score"], c["ts"]))
            payload = [_row(self, c, i) for i, c in enumerate(rows)]
        return {
            "id": self.id, "video": self.video, "status": self.status,
            "stage": self.stage, "progress": round(self.progress, 3),
            "message": self.message, "error": self.error,
            "elapsed": round((self.finished or time.time()) - (self.started or self.created), 1),
            "eta": round(self.eta(), 0),
            "info": self.result.get("info") or {},
            "sampled": self.result.get("sampled", 0),
            "seeds": self.result.get("seeds", 0),
            "cached": self.result.get("cached", False),
            "prefetched": bool(self.result.get("prefetched")),
            "remaining": self.result.get("remaining", 0),
            "exhausted": self.result.get("exhausted", False),
            "skipped": self.result.get("rejected_zero", 0),
            "covers": payload,
            "round": self.round_no,
            "rounds": [{"n": r["n"], "count": len(r.get("covers") or []),
                        "covers": [_round_row(self, r["n"], i, c)
                                   for i, c in enumerate(r.get("covers") or [])]}
                       for r in self.rounds],
            "picks": [dict(p) for p in self.picks],
        }


def _row(job: "Job", c: dict, index: int) -> dict:
    cid = str(c.get("id") or f"c{index + 1:02d}")
    return {
        "index": index, "id": cid, "ts": c["ts"], "score": c["score"],
        "width": c["width"], "height": c["height"],
        "reused": bool(c.get("reused")),
        "detail": c.get("detail") or {},
        "url": f"/api/job/{job.id}/img/{cid}",
    }


def _round_row(job: "Job", rnd: int, index: int, c: dict) -> dict:
    """历史轮次的一格：只带时刻和分数，图走 `/frame/{轮}/{名次}` 现解。"""
    return {
        "index": index, "id": f"r{rnd}-{index + 1:02d}",
        "ts": c["ts"], "score": c["score"],
        "width": c.get("width") or 0, "height": c.get("height") or 0,
        "reused": False,
        "detail": c.get("detail") or {}, "round": rnd,
        "url": f"/api/job/{job.id}/frame/{rnd}/{index}.jpg",
    }


def _dir_stat(p: Path) -> tuple[int, int]:
    """一个工单目录里的候选图：张数与字节数（用于设置页的缓存占用）。"""
    n = b = 0
    try:
        for f in p.glob("*.jpg"):
            try:
                b += f.stat().st_size
                n += 1
            except OSError:
                continue
    except OSError:
        pass
    return n, b


def _cover_payload(job: "Job", cand) -> dict:
    cid = cand.id or f"c{len(job.live) + 1:02d}"
    return {"id": cid, "ts": round(float(cand.ts), 3), "score": round(float(cand.score), 4),
            "width": cand.width, "height": cand.height,
            "path": cand.path, "reused": bool(cand.reused),
            "detail": cand.detail or {}, "index": -1}


def _cfg_key(cfg: Config) -> str:
    """预跑结果的适用条件：换设置就得重跑，不能拿旧参数出的图冒充。"""
    raw = json.dumps({"output": cfg.output.__dict__, "sample": cfg.sample.__dict__,
                      "scoring": cfg.scoring.__dict__, "dedup": cfg.dedup.__dict__},
                     sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class Prefetch:
    """后台预跑的那一批：用户点「重新生成」时直接换上来，省掉整轮解码。"""
    video: str
    exclude: tuple[float, ...]
    cfgkey: str
    count: int
    dir: Path
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    result: dict | None = None

    @property
    def ready(self) -> bool:
        return self.result is not None


class JobStore:
    """Serial queue: cover generation is CPU bound, one at a time is plenty."""

    def __init__(self, cfg: Config, settings: Settings | None = None):
        self.cfg = cfg
        self.settings = settings
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.queue: list[str] = []
        self.worker: threading.Thread | None = None
        self.busy = False
        self.stage_sec: dict[str, float] = dict(STATIC_STAGE_SEC)
        self.pre: Prefetch | None = None

    def submit(self, req: CoverRequest) -> Job:
        count = max(1, min(MAX_CANDIDATES, req.count or self.cfg.output.candidates))
        with self.lock:
            if self.busy:
                raise HTTPException(409, "正在生成上一批候选，请稍候")
            job = Job(id=uuid.uuid4().hex[:10], video=req.video,
                      exclude=req.exclude, count=count, shares=self.stage_sec)
            job.rounds, job.picks = self._inherit(req.video)
            self.jobs[job.id] = job
            self.queue.append(job.id)
            self._trim()
        self._ensure_worker()
        return job

    def _inherit(self, video: str) -> tuple[list[dict], list[dict]]:
        """同一支视频之前生成过几轮 → 接着往下编号，用户勾选的封面也带过来。

        轮次里只有时刻和分数（不存图），所以换一批仍然是"这个视频的第 N 轮"，
        不会因为重新生成就断掉历史。
        """
        prev = None
        for j in self.jobs.values():
            if j.video == video and j.rounds and (prev is None or j.created > prev.created):
                prev = j
        if prev is None:
            return [], []
        rounds = copy.deepcopy(prev.rounds[-MAX_ROUNDS:])
        for r in rounds:
            for c in r.get("covers") or []:
                # cid 是**上一单目录**里的文件名，同名文件在这一单早就是另一批图了。
                # 所以把"这一格属于哪个目录"一起记下来：看图时按 owner/cid 精确取回，
                # 既不会串批，也不用重新解码（省掉切回历史轮次那几秒）。
                if c.get("cid") and not c.get("owner"):
                    c["owner"] = prev.dir.name
        return rounds, [dict(p) for p in prev.picks]
    def _trim(self) -> None:
        done = [j for j in self.jobs.values() if j.status in {"done", "failed"}]
        if len(done) <= MAX_JOBS_KEPT:
            return
        for j in sorted(done, key=lambda x: x.created)[: len(done) - MAX_JOBS_KEPT]:
            self.jobs.pop(j.id, None)
            shutil.rmtree(j.dir, ignore_errors=True)

    # --------------------------------------------------------------- 缓存
    @staticmethod
    def _video_dir(job: "Job") -> str:
        # 用 dirname 而不是 Path().parent：路径怎么写就怎么记，别在 Windows 上
        # 把前端传来的 `/data/in/x` 重写成 `\data\in`，前后端对不上就清不掉。
        return os.path.dirname(job.video)

    def cache_groups(self) -> dict:
        """设置页的「缓存记录」：按视频所在目录分组，列出每个视频的轮次与勾选。

        轮次只活在这一个进程里（JOBS_DIR 每次启动清空、JobStore 也不落盘），
        所以这里展示的就是"页面上还能切回去的东西"，清掉即真的断了回忆。
        """
        with self.lock:
            jobs = list(self.jobs.values())
        # 一个视频可能有多单（每次「重新生成」一单），只有最新那单持有完整轮次（继承来的）
        latest: dict[str, Job] = {}
        for j in jobs:
            prev = latest.get(j.video)
            if prev is None or j.created >= prev.created:
                latest[j.video] = j
        groups: dict[str, dict] = {}
        for video, j in latest.items():
            key = self._video_dir(j)
            group = groups.setdefault(key, {
                "dir": key, "videos": [], "rounds": 0, "picks": 0,
                "frames": 0, "bytes": 0, "running": False})
            mine = [x for x in jobs if x.video == video]
            frames = freed_bytes = 0
            seen: set[str] = set()
            for x in mine:
                if x.dir.name in seen:            # 复用了上一单的目录，别重复计
                    continue
                seen.add(x.dir.name)
                n, b = _dir_stat(x.dir)
                frames += n
                freed_bytes += b
            rounds = [{"n": r["n"], "count": len(r.get("covers") or []),
                       "picks": [p["index"] for p in j.picks if p["round"] == r["n"]]}
                      for r in j.rounds]
            running = any(x.status in {"running", "queued"} for x in mine)
            group["videos"].append({
                "id": j.id, "name": Path(video).name, "path": video,
                "status": j.status, "running": running,
                "rounds": rounds, "round_count": len(rounds),
                "pick_count": len(j.picks),
                "frames": frames, "bytes": freed_bytes,
                "created": round(j.created, 3),
                "updated": round(max(x.finished or x.created for x in mine), 3),
            })
            group["rounds"] += len(rounds)
            group["picks"] += len(j.picks)
            group["frames"] += frames
            group["bytes"] += freed_bytes
            group["running"] = group["running"] or running
        out = sorted(groups.values(), key=lambda g: -max(
            [v["updated"] for v in g["videos"]] or [0]))
        for g in out:
            g["videos"].sort(key=lambda v: -v["updated"])
        return {
            "dirs": out,
            "total": {k: sum(g[k] for g in out) for k in
                      ("rounds", "picks", "frames", "bytes")} | {"videos": len(latest)},
            "jobs_dir": str(JOBS_DIR),
        }

    def clear_cache(self, dir_path: str | None = None,
                    everything: bool = False) -> dict:
        """清缓存：整清，或只清一个目录。正在跑/排队的工单不动。

        清掉的是"回忆"——轮次、勾选、以及候选图文件；视频本身、已保存到视频目录的
        封面都不受影响。
        """
        if not everything and not dir_path:
            raise HTTPException(400, "要么指定目录，要么整清")
        want = None if everything else str(dir_path)
        with self.lock:
            jobs = list(self.jobs.values())
            hit = [j for j in jobs if everything or self._video_dir(j) == want]
            gone = [j for j in hit if j.status not in {"running", "queued"}]
            skipped = [{"id": j.id, "name": Path(j.video).name} for j in hit
                       if j.status in {"running", "queued"}]
            gone_ids = {j.id for j in gone}
            for j in gone:
                self.jobs.pop(j.id, None)
            self.queue = [q for q in self.queue if q not in gone_ids]
            # 保留下来的工单仍可能指着同一个目录（换目录时分身过），别把它删了
            keep_dirs = {j.dir.resolve() for j in self.jobs.values()}
        frames = freed = 0
        for j in gone:
            p = j.dir
            try:
                rp = p.resolve()
            except OSError:
                continue
            if rp in keep_dirs or JOBS_DIR.resolve() not in rp.parents:
                continue
            n, b = _dir_stat(rp)
            frames += n
            freed += b
            shutil.rmtree(rp, ignore_errors=True)
        return {"removed": len(gone), "ids": sorted(gone_ids), "skipped": skipped,
                "frames": frames, "bytes": freed}

    def _ensure_worker(self) -> None:
        with self.lock:
            if self.worker and self.worker.is_alive():
                return
            self.worker = threading.Thread(target=self._loop, daemon=True)
            self.worker.start()

    def _loop(self) -> None:
        while True:
            with self.lock:
                if not self.queue:
                    self.busy = False
                    # 必须自己置空：如果只靠 is_alive() 判断，线程"已决定退出但还没结束"
                    # 的那一瞬 submit 会以为工人在岗，新工单就一直挂在 queued 里没人取。
                    self.worker = None
                    return
                job = self.jobs.get(self.queue.pop(0))
                self.busy = True
            if job is None:
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        job.status, job.started = "running", time.time()
        cfg = self.settings.apply(self.cfg) if self.settings else self.cfg
        maker = CoverMaker(cfg)
        pending_pre: tuple[Job, Config] | None = None
        try:
            if self._adopt_prefetch(job, cfg):
                job.message = "复用后台预跑的一批"
            else:
                self._cancel_prefetch()

                def on_cover(cand) -> None:
                    # 出一张登记一张：前端不必等九张齐了才看得到东西
                    with self.lock:
                        job.live.append(_cover_payload(job, cand))

                maker = CoverMaker(cfg, progress=lambda ev: _on_event(job, ev),
                                   on_cover=on_cover)
                res = maker.make(Path(job.video), job.dir,
                                 exclude_ts=job.exclude, count=job.count)
                job.result = res.to_dict()

            covers = job.ordered()
            if covers:
                # 只留"时刻 + 分数"进轮次，图不留（切回这一轮时按 ts 现解）。
                # 以前这里会把第一名直接落盘到 output，现在改成用户勾选后再保存，
                # 免得每点一次重新生成就在输出目录里多一张没人要的图。
                job.rounds.append({
                    "n": (job.rounds[-1]["n"] + 1) if job.rounds else 1,
                    "covers": [{"index": i, "ts": c["ts"], "score": c["score"],
                                "width": c.get("width") or 0, "height": c.get("height") or 0,
                                "cid": c.get("id") or "", "detail": c.get("detail") or {}}
                               for i, c in enumerate(covers)],
                })
                job.status = "done"
                job.progress = 1.0
                short = job.result.get("rejected_zero") and len(covers) < job.count
                job.message = (f"{len(covers)} 张候选"
                               + (f"（{job.result['rejected_zero']} 个时刻判遮挡/脸糊/闭眼，"
                                  f"已跳过）" if short else ""))
                pending_pre = (job, cfg)
            else:
                job.status = "failed"
                status = job.result.get("status") or "skipped"
                job.error = f"{status}: {job.result.get('reason') or 'no_valid_frame'}"
                job.message = "没有可用的候选帧"
        except BaseException as exc:  # pragma: no cover - surfaced to UI
            log.exception("job %s 失败", job.id)
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            if job.status == "running":        # 兜底：任何意外退出都不留僵尸工单
                job.status = "failed"
                job.error = job.error or "worker_aborted"
            job.finished = time.time()
            self._learn(job)
            with self.lock:
                self.busy = False
            if pending_pre and cfg.sample.prefetch:
                try:
                    self._start_prefetch(*pending_pre)
                except Exception:              # 预跑起不来不影响这一单的结果
                    log.warning("预跑启动失败", exc_info=True)

    # ------------------------------------------------------------- prefetch
    def _start_prefetch(self, job: Job, cfg: Config) -> None:
        """第一批出完就悄悄跑下一批：用户看完 9 张再点「重新生成」时立刻就换。

        三条约束：不占串行队列（`busy` 只属于真实工单）、用户一提交就取消、
        换视频/换设置作废。
        """
        covers = job.result.get("covers") or []
        if not covers or len(covers) < job.count:
            return                                  # 这批都不够数，说明快看完了，别白跑
        exclude = tuple(sorted({round(float(t), 3) for t in job.exclude}
                               | {round(float(c["ts"]), 3) for c in covers}))
        self._cancel_prefetch()
        pre = Prefetch(video=job.video, exclude=exclude, cfgkey=_cfg_key(cfg),
                       count=job.count, dir=JOBS_DIR / f"pre-{uuid.uuid4().hex[:8]}")
        self.pre = pre
        pre.thread = threading.Thread(target=self._prefetch, args=(pre, cfg), daemon=True)
        pre.thread.start()

    def _prefetch(self, pre: Prefetch, cfg: Config) -> None:
        try:
            def stop() -> bool:
                # 有真工单进来就让路；两个都在跑只会两边都慢
                return pre.cancel.is_set() or self.busy

            # 预跑是投机工作，压到 2 路并发：用户切历史轮次要同时解 9 帧，
            # 两边都开满只会互相拖慢（实测切轮次 2.5s → 8s）。
            quiet = copy.deepcopy(cfg)
            quiet.runtime.inner = max(1, min(2, int(cfg.runtime.inner)))
            maker = CoverMaker(quiet, stop=stop)
            res = maker.make(Path(pre.video), pre.dir, exclude_ts=list(pre.exclude),
                             count=pre.count)
            if pre.cancel.is_set() or res.status != "ok" or not res.covers:
                return
            pre.result = res.to_dict()
            pre.result["prefetched"] = True
        except Exception:
            log.debug("prefetch failed", exc_info=True)
        finally:
            if pre.result is None:
                shutil.rmtree(pre.dir, ignore_errors=True)

    def _cancel_prefetch(self) -> None:
        pre = self.pre
        self.pre = None
        if pre is None:
            return
        pre.cancel.set()
        if pre.thread is not None and pre.thread.is_alive():
            pre.thread.join(timeout=1.5)
        if pre.ready:                       # 跑完了但没人要：连同目录一起清掉
            shutil.rmtree(pre.dir, ignore_errors=True)

    def _adopt_prefetch(self, job: Job, cfg: Config) -> bool:
        """能接上就用：把预跑目录挪成这一单的候选目录，结果整套搬过来。"""
        pre = self.pre
        if pre is None or not pre.ready:
            return False
        if pre.video != job.video or pre.cfgkey != _cfg_key(cfg) or pre.count != job.count:
            self._cancel_prefetch()
            return False
        if not set(pre.exclude) >= {round(float(t), 3) for t in job.exclude}:
            return False
        if pre.cancel.is_set():
            return False
        self.pre = None
        target = JOBS_DIR / job.id
        shutil.rmtree(target, ignore_errors=True)
        try:
            os.replace(pre.dir, target)
        except OSError:
            shutil.move(str(pre.dir), str(target))
        job.result = pre.result or {}
        for c in job.result.get("covers") or []:
            c["path"] = str(target / Path(c["path"]).name)
        job.dirname = job.id
        if pre.thread is not None:
            pre.thread.join(timeout=1.0)
        return True

    def _learn(self, job: Job) -> None:
        """把这一单各阶段的真实耗时并进 ETA 先验。

        缓存命中的单不学：那种单的 `sample` 只花了 0.1 秒，学进去会让下一单的
        冷启动 ETA 严重低估。
        """
        if job.result.get("cached"):
            return
        if job.stage and job.stage_t0:
            job.stage_log[job.stage] = job.stage_log.get(job.stage, 0.0) + (time.time() - job.stage_t0)
        for name, sec in job.stage_log.items():
            if sec < 0.5:
                continue
            cur = self.stage_sec.get(name, sec)
            self.stage_sec[name] = round(0.6 * cur + 0.4 * sec, 2)


def _on_event(job: Job, ev: dict) -> None:
    kind = ev.get("event")
    if kind == "stage":
        now = time.time()
        if job.stage and job.stage_t0:
            job.stage_log[job.stage] = job.stage_log.get(job.stage, 0.0) + (now - job.stage_t0)
        job.stage = ev.get("name", "")
        job.stage_t0, job.stage_frac = now, 0.0
        job.message = ev.get("text", "")
        job.progress = {"probe": 0.03, "sample": 0.06, "render": 0.97}.get(
            job.stage, job.progress)
    elif kind == "note":
        if ev.get("text"):
            job.message = ev["text"]
        return
    elif kind == "cover":
        total = ev.get("total") or 1
        job.stage_frac = min(1.0, ev.get("done", 0) / total)
        job.progress = 0.06 + 0.90 * job.stage_frac
        if ev.get("text"):
            job.message = ev["text"]
    elif kind == "sample":
        # 旧版粗采样的进度事件，留个兜底，别再让进度条突然归零
        total = ev.get("total") or 1
        job.stage_frac = min(1.0, ev.get("done", 0) / total)
        job.progress = max(job.progress, 0.06 + 0.60 * job.stage_frac)
    elif kind == "render":
        total = ev.get("total") or 1
        job.stage_frac = min(1.0, ev.get("done", 0) / total)
        job.progress = max(job.progress, 0.90 + 0.09 * job.stage_frac)
    else:
        return
    _touch_pace(job)


def _touch_pace(job: Job) -> None:
    """滚动估计"每秒推进多少进度"，供 ETA 外推（渲染阶段比采样快，只取近期样本）。"""
    now = time.time()
    if job.pace_t <= 0:
        job.pace_t, job.pace_p = job.created, 0.0
        return
    dt, dp = now - job.pace_t, job.progress - job.pace_p
    if dt < 0.4 or dp <= 0:
        return
    inst = dp / dt
    job.pace = inst if job.pace <= 0 else 0.7 * job.pace + 0.3 * inst
    job.pace_t, job.pace_p = now, job.progress


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config.load()
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    for stale in JOBS_DIR.iterdir():          # 进程重启后旧候选文件没人认领
        shutil.rmtree(stale, ignore_errors=True)
    store = JobStore(cfg, Settings(cfg))
    app = FastAPI(title="帧选 · Frame Pick", version="3.8.1", docs_url="/api/docs")
    app.state.store = store                 # 便于自测直接塞假工单，不用真跑一次抽帧

    def _guard(path: str) -> Path:
        p = Path(path).expanduser()
        try:
            rp = p.resolve()
        except OSError:
            raise HTTPException(400, f"非法路径: {path}")
        roots = [Path(r).resolve() for r in cfg.app.allow_roots]
        if not any(rp == r or r in rp.parents for r in roots):
            raise HTTPException(403, f"路径不在允许范围内: {rp}（allow_roots={cfg.app.allow_roots}）")
        return p

    def _job(job_id: str) -> Job:
        job = store.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在或已过期")
        return job

    @app.get("/healthz")
    def healthz():
        b = _backends(cfg)
        return {"ok": True, "busy": store.busy, "detector": b["detector"],
                "occlusion": b["occlusion"], "attrs": b["attrs"]}

    @app.get("/api/config")
    def get_config():
        return {
            "media_root": cfg.app.media_root,
            "output": cfg.app.default_output,
            "width": cfg.output.width,
            "height": cfg.output.height,
            "naming": cfg.output.naming,
            "candidates": cfg.output.candidates,
            "source": cfg.source,
        }

    @app.get("/api/browse")
    def browse(dir: str | None = Query(None, description="目录绝对路径，默认 media_root")):
        root = _guard(dir or cfg.app.media_root)
        if not root.is_dir():
            raise HTTPException(404, f"目录不存在: {root}")
        maker = CoverMaker(cfg)
        videos, dirs = maker.list_videos(root)
        # 哪支挑过几张、最近一单是什么时候：列表上标出来，切目录回来也靠它把记录接回去
        marked: dict[str, tuple[float, int]] = {}
        with store.lock:
            for j in store.jobs.values():
                if not j.rounds or j.status == "failed":
                    continue
                prev = marked.get(j.video)
                if prev is None or j.created > prev[0]:
                    marked[j.video] = (j.created, len(j.picks))
        items = []
        for v in videos:
            try:
                size = v.stat().st_size
            except OSError:
                size = 0
            at, npick = marked.get(str(v), (0.0, 0))
            items.append({"name": v.name, "path": str(v), "size": size,
                          "picks": npick, "job_at": at})
        roots = [Path(r).resolve() for r in cfg.app.allow_roots]
        crumbs, cur = [], root.resolve()
        for _ in range(32):
            is_root = any(cur == r for r in roots)
            crumbs.append({"name": (str(cur) if is_root else (cur.name or str(cur))),
                           "path": str(cur)})
            if any(cur == r for r in roots) or cur.parent == cur:
                break
            cur = cur.parent
        crumbs.reverse()
        return {
            "dir": str(root),
            "crumbs": crumbs,
            "dirs": [{"name": d.name, "path": str(d)} for d in dirs],
            "videos": items,
            "output": cfg.app.default_output,
        }

    @app.post("/api/cover")
    def create_cover(req: CoverRequest):
        _guard(req.video)
        job = store.submit(req)
        return job.to_dict()

    @app.get("/api/job/{job_id}")
    def get_job(job_id: str):
        return _job(job_id).to_dict()

    @app.get("/api/jobs")
    def list_jobs():
        """工单列表：跑着的排前面，剩下的按提交时间倒序。

        只读接口，不改调度行为（仍然是串行、一次一个），只是让用户能看到
        现在在跑哪支、跑到哪一步、用了多久，以及最近几次的结果。
        """
        with store.lock:
            jobs = list(store.jobs.values())
        items = []
        for j in jobs:
            items.append({
                "id": j.id,
                "video": j.video,
                "name": Path(j.video).name,
                "status": j.status,
                "stage": j.stage,
                "progress": round(j.progress, 3),
                "message": j.message,
                "error": j.error,
                "count": j.count,
                "created": round(j.created, 3),
                "elapsed": round((j.finished or time.time())
                                 - (j.started or j.created), 1),
                "covers": len(j.result.get("covers") or []),
                "kicked": j.result.get("rejected_zero", 0),
            })
        order = {"running": 0, "queued": 1, "done": 2, "failed": 3}
        items.sort(key=lambda x: (order.get(x["status"], 9), -x["created"]))
        pre = store.pre
        return {"busy": store.busy, "running": sum(
            1 for x in items if x["status"] in {"running", "queued"}),
            "prefetch": bool(pre is not None and pre.ready),
            "jobs": items[:20]}

    @app.get("/api/video/job")
    def job_of_video(video: str = Query(..., description="视频绝对路径")):
        """这支视频最近一单：在 A / B 之间来回切时，把轮次和已选封面接回来。

        失败的一单不算数（它的轮次是从上一单继承来的，没多出任何东西）；
        没有挑过的视频返回 `restored: false`，这不是错误。
        轮次里只有时刻和分数，所以切回来不必重新跑一遍抽帧。
        """
        best = None
        with store.lock:
            for j in store.jobs.values():
                if (j.video == video and j.rounds and j.status != "failed"
                        and (best is None or j.created > best.created)):
                    best = j
        if best is None:
            # 不用 404：这不是错误，只是"没挑过"，别在控制台里刷红
            return {"restored": False}
        # 候选一律从轮次里取（图走 /frame/{轮}/{名次} 现解）：
        # 哪怕这一单的成品目录被清过，切回来照样看得到、也点得动。
        last = best.rounds[-1]
        return {**best.to_dict(), "restored": True, "round": last["n"],
                "covers": [_round_row(best, last["n"], i, c)
                           for i, c in enumerate(last.get("covers") or [])]}

    @app.get("/api/settings")
    def get_settings():
        """设置页：当前生效值 + 默认值 + 可选枚举。"""
        return store.settings.describe() if store.settings else {}

    @app.post("/api/settings")
    def post_settings(patch: SettingsPatch):
        """只改"会在意、且下一个工单就生效"的几个开关；正在跑的那一单用旧快照。"""
        if store.settings is None:
            raise HTTPException(503, "设置不可用")
        values = {k: v for k, v in patch.model_dump().items() if v is not None}
        store.settings.update(values)
        return store.settings.describe()

    @app.get("/api/job/{job_id}/img/{cid}")
    def job_image(job_id: str, cid: str):
        job = _job(job_id)
        covers = job.ordered()
        cand = None
        for i, c in enumerate(covers):
            if str(c.get("id") or "") == cid or (cid.isdigit() and int(cid) == i):
                cand = c
                break
        if cand is None:
            for c in job.live:
                if c["id"] == cid:
                    cand = c
                    break
        if cand is None:
            raise HTTPException(404, "候选不存在")
        target = Path(cand["path"])
        if not target.is_file():
            raise HTTPException(404, "候选文件已被清理")
        return FileResponse(target, media_type="image/jpeg",
                            headers={"Cache-Control": "max-age=600"})

    # ------------------------------------------------ 轮次 / 选封面 / 保存
    frame_cache: dict[tuple[str, int, int], bytes] = {}
    cache_lock = threading.Lock()
    frame_sem = threading.Semaphore(6)      # 切一轮要 9 张并发；3 个的话光排队就要两轮
    FRAME_CACHE_MAX = 90                    # 90 张 ≈ 25MB，够来回翻三四轮

    def _round_cover(job: Job, rnd: int, idx: int) -> dict:
        covers = job.round_covers(rnd)
        if not 0 <= idx < len(covers):
            raise HTTPException(404, "这一轮没有这张候选")
        return covers[idx]

    def _render_now(job: Job, rnd: int, idx: int, cover: dict) -> bytes:
        """按时刻回原视频解一帧、重新渲染 —— 这就是「不存图，看的时候再解」。"""
        now_cfg = store.settings.apply(cfg) if store.settings else cfg
        work = job.dir / "_frames"
        work.mkdir(parents=True, exist_ok=True)
        src = work / f"r{rnd}-{idx}.src.jpg"
        out = work / f"r{rnd}-{idx}.out.jpg"
        try:
            ok, err = ffmpeg_io.grab_frame(
                Path(job.video), float(cover["ts"]), src,
                width=now_cfg.sample.refine_width,
                timeout=now_cfg.runtime.frame_timeout,
                threads=now_cfg.runtime.ffmpeg_threads, lut=now_cfg.sample.lut)
            if not ok or not src.is_file():
                raise HTTPException(500, f"重新解码失败：{err or '没取到帧'}")
            img = imread(src)
            if img is None:
                raise HTTPException(500, "重新解码失败：读不出这一帧")
            h, w = img.shape[:2]
            faces = CoverMaker(now_cfg).detector.detect(img)
            dom = max(faces, key=lambda f: f.area * (1.0 - 0.4 * abs(f.cx - w / 2) / max(w, 1)),
                      default=None)
            render.render_cover(
                img, out, int(cover.get("width") or now_cfg.output.width),
                int(cover.get("height") or now_cfg.output.height),
                fit=now_cfg.output.fit, focus=now_cfg.output.focus, face=dom,
                quality=now_cfg.output.jpeg_quality, sharpen=now_cfg.output.sharpen,
                zoom=now_cfg.output.zoom)
            return out.read_bytes()
        finally:
            src.unlink(missing_ok=True)
            out.unlink(missing_ok=True)

    def _frame_bytes(job: Job, rnd: int, idx: int, cover: dict) -> bytes:
        key = (job.id, rnd, idx)
        with cache_lock:
            hit = frame_cache.get(key)
        if hit is not None:
            return hit
        with frame_sem:
            with cache_lock:                # 等信号位这段时间，可能已经被别人做好
                hit = frame_cache.get(key)
            if hit is not None:
                return hit
            try:
                data = _render_now(job, rnd, idx, cover)
            except HTTPException:
                time.sleep(0.5)             # 共享盘上并发抢 IO，偶发超时；给一次重试
                data = _render_now(job, rnd, idx, cover)
        with cache_lock:
            frame_cache[key] = data
            while len(frame_cache) > FRAME_CACHE_MAX:
                frame_cache.pop(next(iter(frame_cache)))
        return data

    @app.get("/api/job/{job_id}/frame/{rnd}/{idx}.jpg")
    def job_frame(job_id: str, rnd: int, idx: int):
        job = _job(job_id)
        cover = _round_cover(job, rnd, idx)
        cid = cover.get("cid")
        # cid 捷径只对本单自己出的那一轮有效：继承来的历史轮次里同名文件是别批的图，
        # 直接读会把第 2 轮的画面当成第 1 轮发出去（用户看到的"切回去图变了"）。
        owner = cover.get("owner")
        own = {str(c.get("id") or "") for c in (job.result.get("covers") or [])}
        p = None
        if cid and owner:
            p = JOBS_DIR / str(owner) / f"{cid}.jpg"      # 历史轮次：回它出图那一单的目录取
        elif cid and cid in own:
            p = job.dir / f"{cid}.jpg"                    # 本单自己那一轮
        if p is not None and p.is_file():
            return FileResponse(p, media_type="image/jpeg",
                                headers={"Cache-Control": "max-age=300"})
        return Response(content=_frame_bytes(job, rnd, idx, cover),
                        media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=300"})

    @app.get("/api/cache")
    def get_cache():
        """设置页的缓存清单：按视频目录分组，带每轮的张数与已选名次。"""
        return store.cache_groups()

    @app.post("/api/cache/clear")
    def clear_cache(req: ClearCacheRequest):
        """清缓存：`{all:true}` 或 `{dir:"/path"}`。正在跑的那一单跳过。"""
        res = store.clear_cache(req.dir, bool(req.all))
        gone = set(res["ids"])
        with cache_lock:                    # 内存里那份解码缓存也一起丢，免得清完还看得到旧图
            for k in [k for k in frame_cache if k[0] in gone]:
                frame_cache.pop(k, None)
        return res

    @app.post("/api/pick")
    def toggle_pick(req: PickRequest):
        job = _job(req.job)
        _round_cover(job, req.round, req.index)         # 只允许真实存在的候选
        key = {"round": req.round, "index": req.index}
        with store.lock:
            on = key not in job.picks if req.on is None else bool(req.on)
            job.picks = [p for p in job.picks if p != key]
            if on:
                job.picks.append(key)
        return {"picks": [dict(p) for p in job.picks], "on": on}

    @app.post("/api/save")
    def save_picks(req: SaveRequest):
        job = _job(req.job)
        if not job.picks:
            raise HTTPException(400, "还没有选封面")
        video = Path(job.video)
        target_dir = video.parent
        written = []
        for k, p in enumerate(job.picks, 1):
            cover = _round_cover(job, p["round"], p["index"])
            data = _frame_bytes(job, p["round"], p["index"], cover)
            name = f"{video.stem}-{k}.jpg"
            dst = target_dir / name
            try:
                dst.write_bytes(data)
            except OSError as exc:
                raise HTTPException(
                    500, f"写不进视频目录 {target_dir}：{exc.strerror or exc}")
            written.append({"path": str(dst), "name": name, "bytes": len(data),
                            "round": p["round"], "index": p["index"]})
        return {"saved": written, "dir": str(target_dir)}

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(INDEX_HTML)

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page():
        return HTMLResponse(SETTINGS_HTML)

    return app


_BACKENDS: dict[str, str] | None = None


def _backends(cfg) -> dict[str, str]:
    """实际加载到的后端，/healthz 直接暴露 —— 部署后一眼能看出模型有没有跟上。"""
    global _BACKENDS
    if _BACKENDS is None:
        from .attrs import get_scorer as attr_scorer
        from .detector import FaceDetector
        from .occlusion import get_scorer as occ_scorer
        _BACKENDS = {
            "detector": FaceDetector(conf=cfg.scoring.face_conf).backend,
            "occlusion": occ_scorer(cfg.scoring.occlusion_model).backend,
            "attrs": attr_scorer(cfg.scoring.attrs_model).backend,
        }
    return _BACKENDS


BASE_CSS = r"""
:root{
  --bg:#fafafd;--rail:#f3f4fa;--pane:#ffffff;
  --line:rgba(55,64,92,.11);--line-2:rgba(55,64,92,.22);
  --fg:#2c3140;--fg-2:#5b6275;--fg-3:#858ca0;
  --rose:#d64c78;--rose-d:#b03a62;--wash:rgba(214,76,120,.10);--hover:rgba(55,64,92,.06);
  --bad:#c8464f;--ok:#4f9b7a;
  --sans:"Microsoft YaHei UI","Microsoft YaHei","PingFang SC","Hiragino Sans GB","Noto Sans SC",system-ui,sans-serif;
  --num:Bahnschrift,"Segoe UI Variable Display","Segoe UI",system-ui,sans-serif;
  --ease:cubic-bezier(.16,1,.3,1);
  --railw:288px;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 var(--sans);
     overflow:hidden;color-scheme:light;-webkit-font-smoothing:antialiased}
button{font:inherit;color:inherit;background:none;border:0;cursor:pointer}
::selection{background:var(--rose);color:#fff}

/* ---------- 顶栏：只剩 目录开关 / 品牌 / 当前片 / 工单 / 设置 ---------- */
.top{height:48px;display:flex;align-items:center;gap:12px;padding:0 14px;flex:none;
     border-bottom:1px solid var(--line);background:var(--pane)}
.ib{width:28px;height:28px;display:grid;place-items:center;border-radius:3px;flex:none;
    color:var(--fg-2);font:15px/1 var(--num);transition:background .16s var(--ease),color .16s}
.ib:hover{background:var(--hover);color:var(--fg)}
.ib.on{background:var(--wash);color:var(--rose)}
.brand{display:flex;align-items:center;gap:8px;flex:none}
.brand i{width:6px;height:6px;background:var(--rose);transform:rotate(45deg)}
.brand b{font-size:13.5px;font-weight:600;letter-spacing:.1em}
.now{flex:1;min-width:0;text-align:center;font:11px/1 var(--num);letter-spacing:.05em;
     color:var(--fg-3);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tb{height:26px;padding:0 9px;flex:none;display:inline-flex;align-items:center;gap:6px;
    border:1px solid var(--line-2);border-radius:2px;
    font:10px/1 var(--num);letter-spacing:.14em;color:var(--fg-2);text-transform:uppercase;
    transition:background .16s var(--ease),border-color .16s,color .16s}
.tb:hover{background:var(--hover);color:var(--fg)}
.tb.on{background:var(--wash);border-color:rgba(214,76,120,.45);color:var(--fg)}
.tb .n{min-width:15px;height:15px;padding:0 4px;display:grid;place-items:center;border-radius:8px;
       background:var(--rose);color:#fff;font-weight:600;letter-spacing:0}
.tb .n[hidden]{display:none}
.tb .spin{width:5px;height:5px;border-radius:50%;background:var(--rose);animation:pulse 1.4s infinite}
.tb .spin[hidden]{display:none}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}

/* ---------- 顶栏下拉面板 ---------- */
.panel{position:fixed;top:53px;right:12px;width:400px;max-width:calc(100vw - 24px);
       max-height:min(62vh,560px);overflow:auto;z-index:60;
       background:#fff;border:1px solid var(--line-2);border-radius:3px;
       box-shadow:0 16px 40px rgba(55,64,92,.15);scrollbar-width:thin}
.panel[hidden]{display:none}
.panel .phd{display:flex;align-items:baseline;gap:9px;padding:10px 13px 8px;
           border-bottom:1px solid var(--line-2);
           font:9.5px/1 var(--num);letter-spacing:.2em;color:var(--fg-3);text-transform:uppercase}
.panel .phd b{font-weight:500;color:var(--fg-2)}
.panel .phd span{margin-left:auto;letter-spacing:.08em}
.trow{display:grid;grid-template-columns:6px minmax(0,1fr) auto;gap:4px 8px;align-items:baseline;
      padding:9px 13px;border-bottom:1px solid var(--line)}
.trow:last-child{border-bottom:0}
.trow .dot{width:6px;height:6px;border-radius:50%;background:#bcc1d0;align-self:center}
.trow.running .dot{background:var(--rose);animation:pulse 1.4s infinite}
.trow.done .dot{background:var(--ok)}
.trow.failed .dot{background:var(--bad)}
.trow .nm{font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.trow.queued .nm{color:var(--fg-2)}
.trow .tm{font:10px/1 var(--num);color:var(--fg-3)}
.trow .meta{grid-column:2/-1;font:10px/1.5 var(--num);color:var(--fg-3)}
.trow.failed .meta{color:var(--bad)}
.trow .bar{grid-column:2/-1;height:2px;margin:3px 0 1px;background:rgba(55,64,92,.14);position:relative}
.trow .bar i{position:absolute;inset:0 auto 0 0;background:var(--rose);transition:width .4s var(--ease)}
.tempty{padding:20px 13px 24px;text-align:center;color:var(--fg-3);font-size:12px}

.srow{display:flex;align-items:flex-start;gap:12px;padding:12px 13px;border-bottom:1px solid var(--line)}
.srow:last-of-type{border-bottom:0}
.srow .lbl{flex:1;min-width:0}
.srow .lbl b{display:block;font-size:12px;font-weight:500;margin-bottom:3px}
.srow .lbl span{display:block;font:10px/1.6 var(--num);color:var(--fg-3)}
.sw{position:relative;flex:none;width:32px;height:18px;margin-top:2px;cursor:pointer}
.sw input{position:absolute;opacity:0;width:0;height:0}
.sw i{position:absolute;inset:0;border:1px solid var(--line-2);border-radius:10px;background:#e7e9f2;
      transition:background .16s var(--ease),border-color .16s}
.sw i::after{content:"";position:absolute;top:2px;left:2px;width:12px;height:12px;border-radius:50%;
             background:#a9afc0;transition:transform .16s var(--ease),background .16s}
.sw input:checked + i{border-color:rgba(214,76,120,.5);background:rgba(214,76,120,.18)}
.sw input:checked + i::after{transform:translateX(14px);background:var(--rose)}
.seg{display:inline-flex;flex:none;border:1px solid var(--line-2);border-radius:2px;overflow:hidden}
.seg button{padding:5px 9px;font:10px/1 var(--num);color:var(--fg-3);border-right:1px solid var(--line-2)}
.seg button:last-child{border-right:0}
.seg button:hover{color:var(--fg-2);background:var(--hover)}
.seg button.on{background:var(--rose);color:#fff}
.sfoot{padding:8px 13px 10px;font:9.5px/1.5 var(--num);color:var(--fg-3);border-top:1px solid var(--line-2)}

/* ---------- 主体：可收起的目录 + 工作区 ---------- */
.app{display:flex;height:calc(100% - 48px);min-height:0}
.rail{width:var(--railw);flex:none;display:flex;flex-direction:column;min-height:0;
      border-right:1px solid var(--line);background:var(--rail);
      transition:width .24s var(--ease);overflow:hidden}
.app.off .rail{width:56px}
.railhead{padding:12px 14px 10px;border-bottom:1px solid var(--line);flex:none}
.app.off .railhead,.app.off .rlist{display:none}
.crumb{display:flex;flex-wrap:wrap;align-items:center;gap:0 5px;font-size:11.5px;color:var(--fg-3);
       line-height:1.5;max-height:60px;overflow:auto;margin-bottom:9px}
.crumb a{color:var(--fg-2);text-decoration:none;cursor:pointer}
.crumb a:hover{color:var(--rose)}
.crumb a.on{color:var(--fg)}
.crumb .sep{color:#ccd0dc}
.search{width:100%;border:0;border-bottom:1px solid var(--line-2);background:none;
        padding:5px 0;color:var(--fg);font:12.5px/1.4 var(--sans);outline:none}
.search::placeholder{color:var(--fg-3)}
.search:focus{border-bottom-color:var(--rose)}
.rlist{flex:1;overflow:auto;padding:6px 0 20px;scrollbar-width:thin}
.rlist::-webkit-scrollbar{width:8px}
.rlist::-webkit-scrollbar-thumb{background:#e2e5ee;border-radius:4px}
.sect{font:9px/1 var(--num);letter-spacing:.2em;color:#8d94a6;text-transform:uppercase;padding:12px 14px 6px}
.row{display:flex;align-items:center;gap:8px;padding:6px 14px;border-left:2px solid transparent;cursor:pointer}
.row:hover{background:var(--hover)}
.row .nm{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
         font-size:12px;color:#3c4250}
.row .sz{font:10px/1 var(--num);color:var(--fg-3);flex:none}
.row .pk{font:9px/1 var(--num);color:var(--rose-d);background:var(--wash);padding:3px 5px;
         border-radius:2px;flex:none;letter-spacing:.02em}
.row.dir .nm{color:var(--fg-2)}
.row.dir::before{content:"";width:5px;height:5px;flex:none;border:1px solid var(--fg-3)}
.row.vid::before{content:"";width:5px;height:5px;flex:none;background:#bcc1d0}
.row:hover::before{background:var(--rose);border-color:var(--rose)}
.row.on{background:var(--wash);border-left-color:var(--rose)}
.row.on .nm,.row.on .sz{color:var(--fg)}
.row.on::before{background:var(--rose);border-color:var(--rose)}
.rempty{padding:18px 14px;color:var(--fg-3);font-size:12px}
/* 收起后的窄条 */
.railbare{display:none;flex-direction:column;align-items:center;gap:10px;padding:8px 0;flex:1}
.app.off .railbare{display:flex}
.railbare .ib{width:30px;height:30px}
.railbare .vlabel{writing-mode:vertical-rl;font:9px/1 var(--num);letter-spacing:.3em;color:var(--fg-3)}
.railbare .mark{width:28px;height:28px;display:grid;place-items:center;border-radius:3px;
                background:#fff;border:1px solid var(--line-2);font:10px/1 var(--sans);color:var(--rose-d);
                writing-mode:vertical-rl;text-orientation:upright;letter-spacing:.06em;
                padding:3px 0;cursor:pointer;overflow:hidden}
.railbare .mark:hover{border-color:var(--rose)}

/* ---------- 工作区 ---------- */
.sheet{flex:1;min-width:0;display:flex;flex-direction:column;min-height:0}
.head{flex:none;padding:16px 26px 12px;border-bottom:1px solid var(--line);background:var(--pane)}
.head .l1{display:flex;align-items:flex-end;gap:16px;flex-wrap:wrap}
.title{font-size:19px;font-weight:300;letter-spacing:.015em;line-height:1.3;margin:0;
       color:var(--fg);word-break:break-word;flex:1;min-width:200px}
.title b{font-weight:600}
.facts{display:flex;gap:12px;flex-wrap:wrap;margin-top:5px;
       font:10.5px/1 var(--num);letter-spacing:.08em;color:var(--fg-3);text-transform:uppercase}
.facts span{display:flex;align-items:center;gap:5px}
.facts span+span::before{content:"";width:1px;height:8px;background:var(--line-2)}
.head .acts{display:flex;align-items:center;gap:8px;flex:none}
.btn{display:inline-flex;align-items:center;gap:6px;padding:8px 14px;border:1px solid var(--line-2);
     border-radius:2px;font-size:12px;color:var(--fg);white-space:nowrap;
     transition:background .16s var(--ease),border-color .16s,color .16s}
.btn:hover{background:var(--hover);border-color:rgba(55,64,92,.32)}
.btn.primary{background:var(--rose);border-color:var(--rose);color:#fff;font-weight:600}
.btn.primary:hover{background:#e0628b;border-color:#e0628b}
.btn.primary[disabled]{background:#e9ebf3;border-color:#e9ebf3;color:#a8adbd;cursor:not-allowed}
.btn[disabled]{opacity:.45;cursor:not-allowed}
.btn.ghost{border-color:transparent;color:var(--fg-2)}
.btn kbd{font:9px/1 var(--num);border:1px solid currentColor;border-radius:2px;padding:2px 4px;opacity:.5}

/* 轮次胶囊 */
.rounds{display:flex;align-items:center;gap:5px;flex-wrap:wrap;margin-top:11px}
.rounds[hidden]{display:none}
.rounds .rl{font:9px/1 var(--num);letter-spacing:.18em;color:#8d94a6;text-transform:uppercase;margin-right:2px}
.rounds button{padding:4px 9px;font:10px/1 var(--num);letter-spacing:.05em;color:var(--fg-3);
               border:1px solid var(--line-2);border-radius:11px;
               transition:color .16s var(--ease),border-color .16s,background .16s}
.rounds button:hover{color:var(--fg-2);border-color:#c2c7d6}
.rounds button.on{background:var(--rose);border-color:transparent;color:#fff}
.rounds button.now{border-style:dashed}

/* 状态：一条细进度 + 一行小字 */
.status{flex:none;padding:0 26px;height:34px;overflow:hidden;opacity:0;
        pointer-events:none;transition:opacity .2s var(--ease)}
.status.on{opacity:1}
.status .line{height:2px;background:rgba(55,64,92,.13);margin-top:14px;position:relative;overflow:hidden}
.status .line i{position:absolute;inset:0 auto 0 0;width:0;background:var(--rose);
                transition:width .4s var(--ease)}
.status .txt{display:flex;align-items:baseline;gap:8px;padding-top:5px;
             font:10px/1 var(--num);letter-spacing:.08em;color:var(--fg-3);text-transform:uppercase}
.status .txt b{color:var(--fg-2);font-weight:400;text-transform:none;letter-spacing:0;font-size:11px}
.status.err .line i{background:var(--bad)}
.status.err .txt{color:var(--bad);text-transform:none}

/* ---------- 九宫格 ---------- */
.scroll{flex:1;overflow:auto;min-height:0;scrollbar-width:thin}
.scroll::-webkit-scrollbar{width:10px}
.scroll::-webkit-scrollbar-thumb{background:#e2e5ee;border-radius:5px}
.grid{display:grid;gap:20px 16px;padding:18px 26px 40px;
      grid-template-columns:repeat(4,minmax(0,1fr))}
@media(max-width:1320px){.grid{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:980px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:680px){.grid{grid-template-columns:minmax(0,1fr)}}
@media(min-width:1900px){.grid{grid-template-columns:repeat(5,minmax(0,1fr))}}

.card{position:relative;cursor:pointer;outline:none;transition:opacity .17s var(--ease),transform .17s var(--ease)}
.ph{position:relative;overflow:hidden;background:#f2f3f8;border:1px solid var(--line);
    aspect-ratio:var(--ar,9/16);transition:border-color .18s var(--ease),box-shadow .18s var(--ease)}
.ph img{display:block;width:100%;height:100%;object-fit:cover;opacity:0;
        transition:opacity .16s var(--ease),transform .5s var(--ease),filter .3s var(--ease);
        filter:saturate(.97)}
.ph img.ready{opacity:1}
.card:hover .ph{border-color:var(--line-2)}
.card:hover .ph img{transform:scale(1.015);filter:saturate(1.04)}
.card.on .ph{border-color:var(--rose);box-shadow:0 0 0 1px var(--rose)}
.card.on:hover .ph{box-shadow:0 0 0 1px var(--rose)}

/* 左上角：未选显示名次，选中显示选中序号 */
.rank{position:absolute;top:9px;left:9px;z-index:2;min-width:23px;height:23px;padding:0 5px;
      display:grid;place-items:center;font:11px/1 var(--num);font-weight:600;letter-spacing:.02em;
      color:var(--fg-2);background:rgba(255,255,255,.9);border:1px solid transparent;
      backdrop-filter:blur(6px);box-shadow:0 1px 5px rgba(55,64,92,.14);
      transition:background .16s var(--ease),color .16s}
.card:hover .rank{color:var(--fg)}
.card.on .rank{background:var(--rose);color:#fff;box-shadow:0 1px 6px rgba(214,76,120,.35)}
.card.rank1:not(.on) .rank{color:var(--rose);border-color:rgba(214,76,120,.35)}

.expand{position:absolute;top:9px;right:9px;z-index:2;width:26px;height:26px;display:grid;
        place-items:center;font:12px/1 var(--num);color:var(--fg-2);
        background:rgba(255,255,255,.9);border:1px solid var(--line-2);
        backdrop-filter:blur(6px);opacity:0;transition:opacity .16s var(--ease),color .16s,border-color .16s}
.card:hover .expand,.card:focus-visible .expand{opacity:1}
.expand:hover{color:var(--rose);border-color:rgba(214,76,120,.5)}

.cap{display:flex;align-items:center;gap:8px;margin-top:7px}
.cap .t{font:10px/1 var(--num);color:var(--fg-3);letter-spacing:.05em;font-variant-numeric:tabular-nums}
.cap .bar{flex:1;height:2px;background:rgba(55,64,92,.12);position:relative;overflow:hidden}
.cap .bar i{position:absolute;inset:0 auto 0 0;width:calc(var(--s,0)*100%);background:var(--rose);
            opacity:.55;transition:width .5s var(--ease)}
.card.on .cap .bar i{opacity:1}
.cap .sc{font:10.5px/1 var(--num);color:var(--fg-2);letter-spacing:.03em;font-variant-numeric:tabular-nums}
.card.on .cap .sc{color:var(--fg)}

.card.enter{animation:cardin .38s var(--ease) both}
@keyframes cardin{from{opacity:0;transform:translateY(8px) scale(.97)}to{opacity:1;transform:none}}
.card.locked{cursor:default}
.card.locked .expand{display:none}

/* 占位 */
.slot{aspect-ratio:var(--ar,9/16);border:1px dashed rgba(55,64,92,.16);position:relative;
      display:grid;place-items:center;background:rgba(255,255,255,.35)}
.slot span{font:9.5px/1 var(--num);letter-spacing:.2em;color:#bfc4d2}
.slot.load{border-style:solid;overflow:hidden;background:rgba(255,255,255,.55)}
.slot.load span{color:#adb3c4;animation:dim 1.6s ease-in-out infinite}
.slot.load::after{content:"";position:absolute;inset:0;
  background:linear-gradient(100deg,transparent 25%,rgba(214,76,120,.09) 50%,transparent 75%);
  animation:shine 1.5s linear infinite}
@keyframes shine{from{transform:translateX(-100%)}to{transform:translateX(100%)}}
@keyframes dim{0%,100%{opacity:.3}50%{opacity:.9}}

/* 空态 */
.prompt{grid-column:1/-1;padding:0;max-width:46ch;margin:13vh auto 0}
.prompt h2{margin:0 0 14px;font-size:19px;font-weight:300;letter-spacing:.015em;color:var(--fg)}
.prompt h2 b{font-weight:600;color:var(--rose-d)}
.prompt ol{margin:0;padding:0;list-style:none;counter-reset:s}
.prompt li{counter-increment:s;color:var(--fg-2);font-size:12.5px;line-height:1.95;
           padding-left:28px;position:relative}
.prompt li::before{content:counter(s,decimal-leading-zero);position:absolute;left:0;top:0;
                   font:10px/1.95 var(--num);letter-spacing:.1em;color:var(--rose-d);opacity:.75}

/* ---------- 已选条：只在有选中时出现 ---------- */
.pickbar{position:fixed;left:0;right:0;bottom:0;z-index:30;display:flex;align-items:center;gap:14px;
         padding:8px 20px;background:rgba(255,250,252,.97);border-top:1px solid var(--line-2);
         backdrop-filter:blur(10px);box-shadow:0 -4px 20px rgba(55,64,92,.07);
         transition:transform .24s var(--ease)}
.pickbar[hidden]{display:none}
.pickbar .pl{font:10px/1 var(--num);letter-spacing:.12em;color:var(--fg-3);
             text-transform:uppercase;white-space:nowrap}
.pickbar .pl b{color:var(--rose);font-size:13px}
.thumbs{display:flex;gap:7px;overflow-x:auto;flex:1;padding:1px 0;scrollbar-width:thin}
.thumbs::-webkit-scrollbar{height:5px}
.thumbs::-webkit-scrollbar-thumb{background:#e2e5ee;border-radius:3px}
.thumb{position:relative;flex:none;width:46px;height:46px;border:1px solid var(--line-2);
       background:#f2f3f8;cursor:pointer;overflow:hidden}
.thumb:hover{border-color:var(--rose)}
.thumb img{width:100%;height:100%;object-fit:cover;display:block}
.thumb .x{position:absolute;top:0;right:0;width:15px;height:15px;display:grid;place-items:center;
          font:9px/1 var(--num);color:#fff;background:rgba(214,76,120,.92)}
.thumb .n{position:absolute;bottom:0;left:0;padding:0 3px;font:8px/1.3 var(--num);color:#fff;
          background:var(--rose)}

/* ---------- 全屏查看 ---------- */
.lb{position:fixed;inset:0;z-index:80;background:rgba(250,250,253,.985);backdrop-filter:blur(8px);
    display:grid;grid-template-rows:auto 1fr auto;padding:0}
.lb[hidden]{display:none}
.lbtop{display:flex;align-items:center;gap:12px;padding:12px 18px;
       font:10px/1 var(--num);letter-spacing:.1em;color:var(--fg-2);text-transform:uppercase}
.lbtop .nm{color:var(--fg-2);text-transform:none;letter-spacing:0;font-size:12px;
           overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:46vw}
.lbtop .sp{flex:1}
.lbstage{position:relative;min-height:0;display:grid;place-items:center;padding:0 68px}
.lbstage img{max-width:100%;max-height:100%;display:block;background:#f2f3f8;
             border:1px solid var(--line-2);box-shadow:0 10px 40px rgba(55,64,92,.16)}
.lbnav{position:absolute;top:50%;transform:translateY(-50%);width:44px;height:64px;
       display:grid;place-items:center;font:24px/1 var(--num);color:var(--fg-2);
       background:rgba(255,255,255,.7);border:1px solid var(--line);border-radius:2px;
       transition:background .16s var(--ease),color .16s}
.lbnav:hover{background:#fff;color:var(--rose)}
.lbnav.prev{left:16px}
.lbnav.next{right:16px}
.lbnav[disabled]{opacity:.3;cursor:default}
.lbbar{display:flex;align-items:center;gap:12px;padding:14px 20px 18px;
       font:11px/1 var(--num);color:var(--fg-2);letter-spacing:.05em}
.lbbar .sp{flex:1}
.lbbar b{color:var(--fg);font-weight:500}
.lbbar .hint{font-size:10px;color:var(--fg-3);letter-spacing:.06em;text-transform:uppercase}
.lbtop .hint{font-size:10px;color:var(--fg-3);letter-spacing:.06em}
@media(prefers-reduced-motion:reduce){
  .card.enter{animation:none}
  .slot.load::after{animation:none}
}
@media(max-width:820px){
  .app.off .rail{width:0}
  .grid{padding:14px}
  .head{padding:12px 14px 10px}
  .lbstage{padding:0 12px}
}
"""

INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>帧选 · 舞台封面</title>
<style>""" + BASE_CSS + r"""</style></head><body>

<div class="top">
  <button class="ib" id="railtoggle" title="收起 / 展开目录（\）">≡</button>
  <div class="brand"><i></i><b>帧选</b></div>
  <div class="now" id="now"></div>
  <button class="tb" id="tixbtn" title="正在处理 / 最近完成的工单">
    <i class="spin" id="tixspin" hidden></i><span>工单</span><b class="n" id="tixn" hidden>0</b>
  </button>
  <button class="tb" id="setbtn" title="设置 / 缓存记录">设置</button>
</div>

<div class="panel" id="tixpanel" hidden>
  <div class="phd"><b>工单</b><span id="tixsum"></span></div>
  <div id="tixlist"></div>
</div>

<div class="app" id="app">
  <aside class="rail" id="rail">
    <div class="railhead">
      <nav class="crumb" id="crumb"></nav>
      <input class="search" id="q" placeholder="筛选…" autocomplete="off">
    </div>
    <div class="rlist" id="list"><div class="rempty">加载中…</div></div>
    <div class="railbare">
      <button class="ib" id="railopen" title="展开目录（\）">›</button>
      <span class="vlabel">目录</span>
      <div class="mark" id="railmark" title="展开目录"></div>
    </div>
  </aside>

  <main class="sheet">
    <div class="head">
      <div class="l1">
        <div style="flex:1;min-width:200px">
          <h1 class="title" id="title">尚未选择视频</h1>
          <div class="facts" id="facts"><span>从左侧目录挑一支</span></div>
        </div>
        <div class="acts">
          <button class="btn primary" id="go" disabled>生成 9 张 <kbd>R</kbd></button>
        </div>
      </div>
      <div class="rounds" id="rounds" hidden></div>
    </div>
    <div class="status" id="status">
      <div class="line"><i id="bar"></i></div>
      <div class="txt"><span id="stagetext"></span></div>
    </div>
    <div class="scroll" id="scroll">
      <div class="grid" id="grid"></div>
    </div>
  </main>
</div>

<div class="pickbar" id="pickbar" hidden>
  <span class="pl">已选 <b id="pcount">0</b> 张</span>
  <div class="thumbs" id="thumbs"></div>
  <button class="btn primary" id="savebtn" disabled>保存到视频目录</button>
</div>

<div class="lb" id="lb" hidden>
  <div class="lbtop">
    <span class="nm" id="lbname"></span>
    <span id="lbcount"></span>
    <span class="sp"></span>
    <span class="hint">← → 切换 · 空格 选为封面 · Esc 关闭</span>
    <button class="ib" id="lbclose" title="关闭（Esc）">✕</button>
  </div>
  <div class="lbstage">
    <button class="lbnav prev" id="lbprev" title="上一张（←）">‹</button>
    <img id="lbimg" alt="">
    <button class="lbnav next" id="lbnext" title="下一张（→）">›</button>
  </div>
  <div class="lbbar">
    <span id="lbmeta"></span>
    <span class="sp"></span>
    <button class="btn" id="lbpick">选为封面</button>
    <button class="btn primary" id="lbsave" disabled>保存到视频目录</button>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const grid = $('grid'), list = $('list'), crumb = $('crumb'), q = $('q'), app = $('app');
let CFG = {candidates: 9};
let curDir = '', curVideo = null, curName = '';
let allVideos = [], allDirs = [];
let job = null, covers = [], shownTs = [], pollTimer = null;
let picks = [];              // 已勾选的封面 [{round, index}]，可跨轮
let curRound = 0;
let tixOpen = false, tixCache = [];
let lastInfo = null, busy = false;

const esc = (s) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pad2 = (n) => String(n).padStart(2, '0');
const mmss = (s) => { s = Math.max(0, Math.round(s || 0)); return pad2(Math.floor(s/60)) + ':' + pad2(s%60); };
const mmssd = (s) => { s = Math.max(0, s || 0); const m = Math.floor(s/60), x = s - m*60;
  return pad2(m) + ':' + (x < 10 ? '0' : '') + x.toFixed(1); };
const fmtSize = (n) => !n ? '' : n > 1073741824 ? (n/1073741824).toFixed(1)+' GB'
                  : n > 1048576 ? Math.round(n/1048576)+' MB' : Math.max(1,Math.round(n/1024))+' KB';

/* ---------------- 启动 ---------------- */
async function boot(){
  try { const r = await fetch('/api/config'); if (r.ok) CFG = await r.json(); } catch(e){}
  $('go').innerHTML = '生成 ' + CFG.candidates + ' 张 <kbd>R</kbd>';
  if (localStorage.getItem('sc-rail') === 'off') app.classList.add('off');
  $('railtoggle').classList.toggle('on', !app.classList.contains('off'));
  idlePrompt('no-video');
  await load(CFG.media_root || '');
  restoreFromUrl();                 // 从设置页回来：把刚才那支视频和它的轮次接回去
  refreshTickets();
  setInterval(() => { if (!document.hidden) refreshTickets(); }, 2500);
}

/** 设置页会带着 ?dir=&video= 返回来，别让用户回来还得重新找一遍视频。 */
async function restoreFromUrl(){
  const sp = new URLSearchParams(location.search);
  const dir = sp.get('dir'), video = sp.get('video');
  if (!video) return;
  if (dir && dir !== curDir) await load(dir, {auto: false});
  const el = [...document.querySelectorAll('.row.vid')].find(e => e.dataset.path === video);
  if (!el) return;
  el.scrollIntoView({block: 'center'});
  pickVideo(el);
}

async function load(dir, opts){
  clearInterval(pollTimer); pollTimer = null;
  list.innerHTML = '<div class="rempty">读取中…</div>';
  let r;
  try { r = await (await fetch('/api/browse?dir=' + encodeURIComponent(dir))).json(); }
  catch(e){ list.innerHTML = '<div class="rempty">无法读取目录</div>'; return; }
  if (r.detail){ list.innerHTML = '<div class="rempty">' + esc(r.detail) + '</div>'; return; }
  curDir = r.dir; allVideos = r.videos || []; allDirs = r.dirs || [];
  renderCrumb(r); renderList();
  if (!opts || opts.auto !== false) autoPickInDir();
}

/** 切目录之后：本目录还留着刚才那支就继续；否则接回本目录最近挑过的一支；都没有就清空右栏。
 *  以前切走再切回来，右侧还挂着别的目录的视频，看起来就像"记录丢了"。 */
function autoPickInDir(){
  if (curVideo && allVideos.some(v => v.path === curVideo)) return;
  const hit = allVideos.filter(v => (v.picks || 0) > 0)
                       .sort((a, b) => (b.job_at || 0) - (a.job_at || 0))[0];
  if (!hit) { clearWork(); return; }
  let el = [...document.querySelectorAll('.row.vid')].find(e => e.dataset.path === hit.path);
  if (!el){                       // 被搜索词筛掉了：清掉筛选再来一次
    q.value = ''; renderList();
    el = [...document.querySelectorAll('.row.vid')].find(e => e.dataset.path === hit.path);
  }
  if (!el) return;
  el.scrollIntoView({block: 'center'});
  pickVideo(el);
}

/** 右栏回到"还没选视频"的样子（切到没有任何记录的目录时用） */
function clearWork(){
  job = null; covers = []; shownTs = []; picks = []; curRound = 0; lastInfo = null;
  curVideo = null; curName = '';
  $('title').textContent = '尚未选择视频';
  $('now').textContent = '';
  $('facts').innerHTML = '<span>从左侧目录挑一支</span>';
  $('pickbar').hidden = true;
  $('thumbs').innerHTML = ''; $('pcount').textContent = '0'; thumbPool.clear();
  $('rounds').hidden = true; $('rounds').innerHTML = '';
  $('lb').hidden = true;
  setStatus('');
  idlePrompt('no-video');
  $('go').innerHTML = '生成 ' + CFG.candidates + ' 张 <kbd>R</kbd>';
  setBusy(false);
}

function renderCrumb(r){
  const items = r.crumbs || [];
  crumb.innerHTML = items.map((c, i) =>
    (i ? '<span class="sep">/</span>' : '') +
    `<a data-dir="${esc(c.path)}" title="${esc(c.path)}" class="${i === items.length-1 ? 'on' : ''}">${esc(c.name)}</a>`
  ).join('') || '<span>根目录</span>';
  crumb.querySelectorAll('a').forEach(a => a.onclick = () => load(a.dataset.dir));
  crumb.scrollLeft = crumb.scrollWidth;
  const last = items[items.length - 1];
  $('railmark').textContent = last ? (last.name || '根').replace(/^[A-Za-z]:$/, '盘').slice(0, 2) : '根';
}

function renderList(){
  const kw = q.value.trim().toLowerCase();
  const dirs = allDirs.filter(d => !kw || d.name.toLowerCase().includes(kw));
  const vids = allVideos.filter(v => !kw || v.name.toLowerCase().includes(kw));
  let html = '';
  if (dirs.length){
    html += '<div class="sect">目录 ' + allDirs.length + '</div>';
    html += dirs.map(d => `<div class="row dir" data-dir="${esc(d.path)}"><span class="nm">${esc(d.name)}</span></div>`).join('');
  }
  html += '<div class="sect">视频 ' + allVideos.length + '</div>';
  html += vids.length
    ? vids.map(v => `<div class="row vid${v.path === curVideo ? ' on' : ''}" data-path="${esc(v.path)}" data-name="${esc(v.name)}"><span class="nm">${esc(v.name)}</span>${v.picks ? `<span class="pk" title="已挑 ${v.picks} 张封面">挑 ${v.picks}</span>` : ''}<span class="sz">${fmtSize(v.size)}</span></div>`).join('')
    : '<div class="rempty">没有匹配的视频</div>';
  list.innerHTML = html;
  list.querySelectorAll('.row.dir').forEach(el => el.onclick = () => load(el.dataset.dir));
  list.querySelectorAll('.row.vid').forEach(el => el.onclick = () => pickVideo(el));
}

/* ---------------- 侧栏收起 ---------------- */
function setRail(off){
  app.classList.toggle('off', off);
  localStorage.setItem('sc-rail', off ? 'off' : 'on');
  $('railtoggle').classList.toggle('on', !off);
}
$('railtoggle').onclick = () => setRail(!app.classList.contains('off'));
$('railopen').onclick = () => setRail(false);
$('railmark').onclick = () => setRail(false);
$('railtoggle').classList.toggle('on', !app.classList.contains('off'));

/* ---------------- 状态行 ---------------- */
function setStatus(text, pct, err){
  const box = $('status');
  if (!text){ box.classList.remove('on'); return; }
  box.classList.add('on');
  box.classList.toggle('err', !!err);
  $('stagetext').innerHTML = text;
  $('bar').style.width = (pct === undefined ? 0 : Math.round(pct * 100)) + '%';
}
function setBusy(v){
  busy = v;
  $('go').disabled = v || !curVideo;
}

/* ---------------- 逐张出图 ---------------- */
const cards = new Map();
let slotPool = [];
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

function slots(n, loading){
  let html = '';
  for (let i = 0; i < n; i++)
    html += `<div class="slot${loading ? ' load' : ''}"><span>${loading ? '···' : pad2(i+1)}</span></div>`;
  return html;
}
function syncSlots(n){
  while (slotPool.length > n){ slotPool.pop().remove(); }
  while (slotPool.length < n){
    const s = document.createElement('div');
    s.className = 'slot load';
    s.innerHTML = '<span>···</span>';
    slotPool.push(s);
    grid.appendChild(s);
  }
}
function resetGrid(){
  cards.forEach(e => e.el.remove());
  cards.clear();
  slotPool.forEach(s => s.remove());
  slotPool = [];
  grid.innerHTML = '';
}

function buildCard(c, locked, animate){
  const el = document.createElement('article');
  el.className = 'card' + (animate === false ? '' : ' enter') + (locked ? ' locked' : '');
  el.tabIndex = 0;
  el.innerHTML = `<div class="ph">
      <img alt="" loading="eager">
      <span class="rank"></span>
      <span class="expand" data-zoom title="全屏看这张">⤢</span>
    </div>
    <div class="cap"><span class="t"></span><span class="bar"><i></i></span><span class="sc"></span></div>`;
  const im = el.querySelector('img');
  im.onload = () => im.classList.add('ready');
  im.onerror = () => {                     // 共享盘偶发解码超时：悄悄再要一次
    if (im.dataset.retry) return;
    im.dataset.retry = '1';
    setTimeout(() => { im.src = c.url + (c.url.includes('?') ? '&' : '?') + 'retry=1'; }, 400);
  };
  im.src = c.url;
  if (im.complete && im.naturalWidth) im.classList.add('ready');   // 命中缓存：立刻亮
  el.addEventListener('animationend', () => el.classList.remove('enter'), { once: true });
  el.onclick = (ev) => {
    const i = Number(el.dataset.i);
    if (ev.target.dataset.zoom !== undefined){ openLb(i); return; }
    if (!job || job.status !== 'done' || el.classList.contains('locked')) return;
    togglePick(i);
  };
  el.onkeydown = (ev) => {
    if (ev.key === 'Enter'){ openLb(Number(el.dataset.i)); return; }
    if (ev.key === ' '){ ev.preventDefault(); if (job && job.status === 'done') togglePick(Number(el.dataset.i)); }
  };
  return el;
}

function syncCard(el, c, rank){
  el.dataset.i = c.index;
  el.dataset.id = c.id;
  const k = picks.findIndex(p => p.round === curRound && p.index === c.index);
  const done = job && job.status === 'done';
  el.classList.toggle('locked', !done);      // 生成中建的卡片，跑完要解锁
  el.classList.toggle('on', k >= 0 && done);
  el.classList.toggle('rank1', rank === 0 && !c.reused);
  el.querySelector('.rank').textContent = k >= 0 ? String(k + 1) : pad2(rank + 1);
  el.querySelector('.t').textContent = mmssd(c.ts);
  el.querySelector('.sc').textContent = Math.round(c.score * 100);
  el.querySelector('.bar').style.setProperty('--s', c.score.toFixed(3));
  el.querySelector('.cap').title = scoreTip(c);
}

/* FLIP：新的一张插进来时，已有卡片平移让位 */
function paintCovers(j, animate){
  const list_ = j.covers || [];
  if (!list_.length) return;
  const first = list_[0];
  grid.style.setProperty('--ar', first.width + '/' + first.height);

  const before = new Map();
  cards.forEach((ent, id) => { before.set(id, ent.el.getBoundingClientRect()); });

  // 建好缺的卡片，再按分数顺序把它们插到占位前面（其余卡片会自动让位）
  list_.forEach((c, rank) => {
    if (!cards.has(c.id)){
      cards.set(c.id, { el: buildCard(c, j.status !== 'done', animate) });
    }
  });
  // 位置对了就别动它。以前无条件 insertBefore，等于每 600ms 把所有卡片
  // 从 DOM 上摘下来再插回去，CSS 动画跟着重放——这就是生成过程中"一闪一闪"的来源。
  list_.forEach((c, rank) => {
    const ent = cards.get(c.id);
    const at = grid.children[rank];
    if (at !== ent.el) grid.insertBefore(ent.el, at || null);
    syncCard(ent.el, c, rank);
  });

  if (!reduceMotion){
    cards.forEach((ent, id) => {
      const b = before.get(id);
      if (!b) return;
      const a = ent.el.getBoundingClientRect();
      const dx = b.left - a.left, dy = b.top - a.top;
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1) return;
      ent.el.style.transition = 'none';
      ent.el.style.transform = `translate(${dx}px,${dy}px)`;
      requestAnimationFrame(() => {
        ent.el.style.transition = 'transform .38s var(--ease)';
        ent.el.style.transform = '';
      });
    });
  }

  const left = Math.max(0, (j.count || CFG.candidates) - list_.length);
  syncSlots(left);
  slotPool.forEach((s, i) => { s.querySelector('span').textContent = pad2(list_.length + i + 1); });
}

function idlePrompt(kind){
  resetGrid();
  const text = kind === 'no-video'
    ? `<h2>选一支视频，<b>出 ${CFG.candidates} 张候选</b>。</h2><ol>
         <li>左侧进入场次目录，点一个视频文件。</li>
         <li>「生成」会逐个看几个时刻，出一张摆一张，按分数排。</li>
         <li>点卡片选为封面，可以多选；右下角 ⤢ 全屏细看。</li>
         <li>选好一次性存到视频目录，命名 <b>片名-1.jpg</b>。</li></ol>`
    : `<h2>准备好了。</h2><ol>
         <li>一次出 ${CFG.candidates} 张，按打分排序，出到一张显示一张。</li>
         <li>点卡片选为封面（可多选、可跨轮），下方会出现已选条。</li>
         <li>都不满意点「重新生成」，会避开已看过的时刻。</li></ol>`;
  grid.innerHTML = '<div class="prompt">' + text + '</div>';
}

/* ---------------- 选视频 ---------------- */
function pickVideo(el){
  if (pollTimer) return;
  document.querySelectorAll('.row.vid.on').forEach(e => e.classList.remove('on'));
  el.classList.add('on');
  curVideo = el.dataset.path;
  curName = el.dataset.name.replace(/\.[^.]+$/, '');
  job = null; covers = []; shownTs = []; lastInfo = null; picks = []; curRound = 0;
  $('title').innerHTML = '<b>' + esc(curName) + '</b>';
  $('now').textContent = el.dataset.name;
  $('facts').innerHTML = '<span>' + (el.querySelector('.sz')?.textContent || '') + '</span>';
  $('pickbar').hidden = true;
  $('thumbs').innerHTML = ''; $('pcount').textContent = '0'; thumbPool.clear();
  $('rounds').hidden = true; $('rounds').innerHTML = '';
  $('lb').hidden = true;
  setStatus('');
  idlePrompt('ready');
  $('go').innerHTML = '生成 ' + CFG.candidates + ' 张 <kbd>R</kbd>';
  setBusy(false);
  $('go').disabled = false;
  restoreVideo(curVideo);          // 这支之前挑过 → 把轮次、候选、已选都接回来
}

/* ---------------- 切回挑过的视频 ---------------- */
let restoreSeq = 0;
async function restoreVideo(path){
  const seq = ++restoreSeq;
  let j;
  try {
    const r = await fetch('/api/video/job?video=' + encodeURIComponent(path));
    if (!r.ok) return;
    j = await r.json();
    if (!j.restored) return;
  } catch(e){ return; }
  // 等接口回来的这一小会儿，用户可能又点了别的视频
  if (seq !== restoreSeq || curVideo !== path || pollTimer) return;
  job = j;
  covers = j.covers || [];
  curRound = j.round || 1;
  picks = j.picks || [];
  lastInfo = j.info || {};
  // 历史轮次看过的时刻也算"看过"，重新生成时别再撞同样的画面
  shownTs = (j.rounds || []).reduce((acc, r) => acc.concat((r.covers || []).map(c => c.ts)), []);
  renderFacts(); renderRounds();
  setStatus('正在取回这支视频的候选图 · 0/' + covers.length);
  await preload(covers, (d, t) => setStatus('正在取回这支视频的候选图 · ' + d + '/' + t));
  if (seq !== restoreSeq || curVideo !== path || pollTimer) return;
  setStatus('');
  renderCards(false); renderThumbs(); syncPickMarks();
  if (j.exhausted){
    $('go').textContent = '已全部看过';
    $('go').disabled = true;
  } else {
    $('go').innerHTML = '重新生成 ' + CFG.candidates + ' 张 <kbd>R</kbd>';
  }
  if (j.status === 'running' || j.status === 'queued'){ setBusy(true); poll(j.id); }
}

/* ---------------- 生成 ---------------- */
async function generate(){
  if (!curVideo || pollTimer || $('go').disabled) return;
  setBusy(true);
  setStatus('<b>排队中</b> · 等待上一次结束', 0.02);
  resetGrid();
  syncSlots(CFG.candidates);
  $('pickbar').hidden = true;
  let r, j;
  try {
    r = await fetch('/api/cover', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({video: curVideo, exclude: shownTs, count: CFG.candidates})});
    j = await r.json();
  } catch(e){
    setStatus('提交失败：' + esc(e.message), 0, true); setBusy(false); return;
  }
  if (!r.ok){
    setStatus(esc(j.detail || '提交失败'), 0, true);
    setBusy(false);
    if (covers.length) renderCards(); else idlePrompt('ready');
    if (r.status === 409){ openTickets(); }
    return;
  }
  poll(j.id);
  refreshTickets();
}

function poll(id){
  clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    let j;
    try { j = await (await fetch('/api/job/' + id)).json(); } catch(e){ return; }
    if (j.detail){ clearInterval(pollTimer); pollTimer = null; setBusy(false); return; }
    const eta = j.eta > 0.5 ? ' · 还需 ' + mmss(j.eta) : '';
    setStatus('<b>' + esc(j.message || j.status) + '</b> · ' + Math.round(j.progress * 100) + '%' + eta, j.progress);

    if (j.status === 'running' || j.status === 'queued'){
      job = j; covers = j.covers || []; curRound = j.round || curRound;
      paintCovers(j);
    }
    if (j.status === 'done'){
      clearInterval(pollTimer); pollTimer = null;
      job = j; covers = j.covers;
      curRound = j.round || 1;
      picks = j.picks || [];
      lastInfo = j.info || {};
      shownTs = shownTs.concat(covers.map(c => c.ts));
      renderCards(); renderFacts(); renderRounds(); renderThumbs();
      setBusy(false);
      const bits = [j.prefetched ? '预跑批次直接换上' : (j.cached ? '复用缓存 ' + j.sampled + ' 帧' : '抽看 ' + j.sampled + ' 帧'),
                    '用时 ' + j.elapsed + 's'];
      if (covers.length < CFG.candidates) bits.push('素材只够 ' + covers.length + ' 张');
      if (j.exhausted) bits.push('没有更多没看过的画面了');
      setStatus(bits.join(' · '), 1);
      if (j.exhausted){
        $('go').textContent = '已全部看过';
        $('go').disabled = true;
      } else {
        $('go').innerHTML = '重新生成 ' + CFG.candidates + ' 张 <kbd>R</kbd>';
      }
      setTimeout(() => { if (!pollTimer) setStatus(''); }, 4000);
    } else if (j.status === 'failed'){
      clearInterval(pollTimer); pollTimer = null;
      setStatus('失败 · ' + esc(j.error || '未知错误'), 0, true);
      resetGrid();
      grid.innerHTML = '<div class="prompt"><h2>没找到可用的画面。</h2><ol><li>' +
        esc((j.error || '').replace(/^skipped:\s*/, '')) + '</li><li>换一支视频，或检查素材是否过暗、过短。</li></ol></div>';
      setBusy(false);
    }
  }, 600);
}

/* ---------------- 卡片 / 轮次 / 勾选 ---------------- */
/* 历史轮次的图是按时刻现解的，可能要好几秒。
   先把这一批在后台取完（失败的也算数，别让一张坏图卡住整批），再一次性换上去。 */
function preload(list, onTick){
  const all = list || [];
  let done = 0;
  return Promise.all(all.map(c => new Promise(res => {
    const fin = () => { done += 1; if (onTick) onTick(done, all.length); res(); };
    if (!c || !c.url){ fin(); return; }
    const im = new Image();
    let tried = 0;
    im.onload = fin;
    im.onerror = () => {
      if (tried++ === 0){ setTimeout(() => { im.src = c.url + (c.url.includes('?') ? '&' : '?') + 'retry=1'; }, 400); return; }
      fin();
    };
    im.src = c.url;
  })));
}

function renderCards(animate){
  if (!covers.length){ resetGrid(); idlePrompt('ready'); return; }
  // 增量更新：同 id 的卡片原地复用，只补缺的、撤多的。
  // 以前这里整屏 resetGrid + 重建，生成收尾/取回状态时会看到九张一起"闪"一下。
  const ids = new Set(covers.map(c => c.id));
  cards.forEach((ent, id) => { if (!ids.has(id)){ ent.el.remove(); cards.delete(id); } });
  grid.querySelectorAll('.prompt').forEach(e => e.remove());
  // 占位格不再整体重建：syncSlots 会按缺口补，多出来的才撤
  paintCovers(job ? {...job, status:'done', covers: covers} : {covers: covers, count: CFG.candidates},
              animate === false ? false : undefined);
}

function scoreTip(c){
  const d = c.detail || {};
  const p = (k, mul) => (d[k] === undefined || d[k] < 0) ? '—' : (mul ? (d[k] * mul).toFixed(0) : d[k]);
  const bits = [];
  if (d.reject){
    bits.push({face_blur:'脸模糊', occluded:'判定遮挡', eyes_closed:'判定闭眼'}[d.reject] || d.reject);
    if (d.graded !== undefined) bits.push('同组 ' + Math.round(d.graded * 100));
  }
  bits.push('遮挡 p=' + p('occ_p'));
  bits.push('睁眼 ' + p('eyes_open', 100) + '%');
  bits.push('笑容 ' + p('smile', 100) + '%');
  bits.push('正对 ' + p('frontal', 100) + '%');
  bits.push('脸清晰度 ' + (d.face_q === undefined ? p('face_lapvar') : (d.face_q * 100).toFixed(0)));
  return bits.join(' · ');
}

function renderFacts(){
  const i = lastInfo || {};
  const c = covers[0] || {};
  const f = [];
  if (i.duration) f.push(mmss(i.duration));
  if (c.width) f.push(c.width + ' × ' + c.height);
  if (i.size_bytes) f.push(fmtSize(i.size_bytes));
  if (i.codec) f.push(esc(i.codec));
  if (covers.length) f.push(covers.length + ' 张候选');
  if (job && job.skipped) f.push('跳过 ' + job.skipped + ' 帧');
  $('facts').innerHTML = f.map(x => '<span>' + x + '</span>').join('');
}

function roundCovers(n){
  if (!job) return [];
  if (n === job.round) return job.covers || [];
  const r = (job.rounds || []).find(x => x.n === n);
  return r ? (r.covers || []) : [];
}

function renderRounds(){
  const box = $('rounds');
  const rs = (job && job.rounds) || [];
  if (!job || rs.length < 2){ box.hidden = true; box.innerHTML = ''; return; }
  box.hidden = false;
  box.innerHTML = '<span class="rl">轮次</span>' + rs.map(r =>
    `<button data-n="${r.n}" class="${r.n === curRound ? 'on' : ''}${r.n === job.round ? ' now' : ''}"
      >第 ${r.n} 轮<span style="opacity:.6;margin-left:5px">${r.count}</span></button>`).join('');
  box.querySelectorAll('button').forEach(b => b.onclick = () => switchRound(+b.dataset.n));
}

let roundSeq = 0;
async function switchRound(n){
  if (!job || n === curRound) return;
  const target = job, seq = ++roundSeq;
  const next = roundCovers(n);
  if (!next.length) return;
  const msg = '正在取第 ' + n + ' 轮 · ';
  setStatus(msg + '0/' + next.length);
  // 这期间屏幕上是原来那一轮，不闪白；有进度可看，不会像卡住
  await preload(next, (d, t) => setStatus(msg + d + '/' + t + ' 张'));
  if (seq !== roundSeq || job !== target) return;   // 等待时又点了别的轮次/视频
  curRound = n;
  covers = next;
  renderCards(false);                  // 旧卡片原地让位，图已在缓存里，不再闪白
  renderRounds(); renderThumbs(); syncPickMarks();
  setStatus('');
}

async function togglePickKey(round, index, on){
  if (!job || job.status !== 'done') return;
  const key = {round, index};
  const had = picks.some(p => p.round === round && p.index === index);
  const want = on === undefined ? !had : !!on;
  if (want === had) return;
  if (want) picks.push(key); else picks = picks.filter(p => !(p.round === round && p.index === index));
  syncPickMarks(); renderThumbs();
  try {
    const r = await fetch('/api/pick', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({job: job.id, round, index, on: want})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || '勾选失败');
    picks = j.picks || picks;
  } catch(e){
    setStatus('勾选失败：' + esc(e.message), 0, true);
    if (want) picks = picks.filter(p => !(p.round === round && p.index === index));
    else if (!picks.some(p => p.round === round && p.index === index)) picks.push(key);
  }
  syncPickMarks(); renderThumbs();
}

function togglePick(i){
  const c = covers[i];
  if (!c) return Promise.resolve();
  return togglePickKey(curRound, c.index);
}

function syncPickMarks(){
  document.querySelectorAll('.card').forEach(el => {
    const c = covers[Number(el.dataset.i)];
    if (!c) return;
    const k = picks.findIndex(p => p.round === curRound && p.index === c.index);
    el.classList.toggle('on', k >= 0);
    el.querySelector('.rank').textContent = k >= 0 ? String(k + 1) : pad2(Number(el.dataset.i) + 1);
  });
}

const thumbPool = new Map();      // 缩略图节点复用：勾选一次重建一次 innerHTML 会闪
function thumbNode(p){
  const key = p.round + ':' + p.index;
  let node = thumbPool.get(key);
  if (node) return node;
  const cs = roundCovers(p.round);
  const c = cs.find(x => x.index === p.index) || cs[p.index];
  if (!c) return null;
  node = document.createElement('div');
  node.className = 'thumb';
  node.dataset.round = p.round;
  node.dataset.index = p.index;
  node.title = '第 ' + p.round + ' 轮 · ' + mmssd(c.ts);
  node.innerHTML = `<img src="${c.url}" alt=""><span class="n"></span>
    <span class="x" data-unpick="${p.round}:${p.index}">✕</span>`;
  node.onclick = (ev) => {
    if (ev.target.dataset.unpick !== undefined){ togglePickKey(p.round, p.index, false); return; }
    goToRound(p.round, p.index);
  };
  thumbPool.set(key, node);
  return node;
}

function renderThumbs(){
  const box = $('thumbs');
  $('pickbar').hidden = picks.length === 0;
  $('pcount').textContent = picks.length;
  $('savebtn').disabled = picks.length === 0;
  $('lbsave').disabled = picks.length === 0;
  if (!picks.length){ box.innerHTML = ''; thumbPool.clear(); return; }
  const keep = new Set();
  picks.forEach((p, i) => {
    const node = thumbNode(p);
    if (!node) return;
    keep.add(p.round + ':' + p.index);
    node.querySelector('.n').textContent = i + 1;
    box.appendChild(node);            // 已有节点只是挪位置，不重建 → 图不重新加载
  });
  thumbPool.forEach((node, key) => {
    if (!keep.has(key)){ node.remove(); thumbPool.delete(key); }
  });
}

async function savePicks(){
  if (!job || !picks.length) return;
  $('savebtn').disabled = true;
  setStatus('正在保存 ' + picks.length + ' 张封面…', 1);
  try {
    const r = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({job: job.id})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || '保存失败');
    const names = (j.saved || []).map(x => x.name).join('、');
    setStatus('已保存 <b class="fn">' + esc(names) + '</b> 到视频目录', 1);
  } catch(e){
    setStatus('保存失败：' + esc(e.message), 0, true);
  } finally {
    $('savebtn').disabled = picks.length === 0;
  }
}

/* ---------------- 全屏查看 ---------------- */
let lbIndex = 0;
function openLb(i){
  if (!covers.length) return;
  lbIndex = Math.max(0, Math.min(covers.length - 1, i));
  const c = covers[lbIndex];
  $('lbimg').src = c.url;
  $('lbname').textContent = curName;
  $('lbcount').textContent = pad2(lbIndex + 1) + ' / ' + pad2(covers.length);
  $('lbmeta').innerHTML = '时刻 <b>' + mmssd(c.ts) + '</b> · 得分 <b>' + Math.round(c.score * 100) + '</b> · ' + c.width + '×' + c.height;
  const picked = picks.some(p => p.round === curRound && p.index === c.index);
  $('lbpick').textContent = picked ? '取消选中' : '选为封面';
  $('lbpick').classList.toggle('primary', !picked);
  $('lbprev').disabled = lbIndex <= 0;
  $('lbnext').disabled = lbIndex >= covers.length - 1;
  $('lb').hidden = false;
}
function closeLb(){ $('lb').hidden = true; }
function lbStep(d){
  const n = lbIndex + d;
  if (n < 0 || n >= covers.length) return;
  openLb(n);
}
async function goToRound(round, index){
  if (job && round !== curRound){
    curRound = round;
    covers = roundCovers(round);
    resetGrid();
    paintCovers({covers, status:'done', count: job.count});
    renderRounds();
  }
  const i = covers.findIndex(c => c.index === index);
  if (i >= 0) openLb(i);
}

/* ---------------- 工单 ---------------- */
function tixClock(t){
  const s = Math.max(0, Math.round(t || 0));
  return pad2(Math.floor(s/60)) + ':' + pad2(s%60);
}
function tixRow(j){
  const pct = Math.round((j.progress || 0) * 100);
  const meta = j.status === 'failed' ? (j.error || '失败')
    : j.status === 'done' ? `${j.covers} 张 · 用时 ${j.elapsed}s`
    : `${j.message || j.status} · ${pct}%`;
  return `<div class="trow ${j.status}">
    <span class="dot"></span>
    <span class="nm">${esc(j.name)}</span>
    <span class="tm">${tixClock(j.elapsed)}</span>
    <span class="meta">${esc(meta)}</span>
    ${j.status === 'running' ? `<span class="bar"><i style="width:${pct}%"></i></span>` : ''}
  </div>`;
}
function renderTickets(){
  const js = tixCache.slice(0, 12);
  const run = tixCache.filter(j => j.status === 'running' || j.status === 'queued').length;
  $('tixn').hidden = run === 0;
  $('tixn').textContent = run;
  $('tixspin').hidden = run === 0;
  $('tixsum').textContent = run ? run + ' 个在跑' : (tixCache.length ? '最近完成' : '');
  $('tixlist').innerHTML = js.length ? js.map(tixRow).join('') : '<div class="tempty">还没有工单</div>';
}
async function refreshTickets(){
  let d;
  try { d = await (await fetch('/api/jobs')).json(); } catch(e){ return; }
  tixCache = d.jobs || [];
  renderTickets();
}
function openTickets(){ tixOpen = true; $('tixpanel').hidden = false; $('tixbtn').classList.add('on'); refreshTickets(); }
function closeTickets(){ tixOpen = false; $('tixpanel').hidden = true; $('tixbtn').classList.remove('on'); }
$('tixbtn').onclick = (ev) => { ev.stopPropagation(); tixOpen ? closeTickets() : openTickets(); };

/* ---------------- 设置：独立页面 ---------------- */
$('setbtn').onclick = () => {
  const u = new URL('/settings', location.origin);
  if (curDir) u.searchParams.set('dir', curDir);
  if (curVideo) u.searchParams.set('video', curVideo);
  location.href = u.pathname + u.search;
};

document.addEventListener('click', (ev) => {
  if (tixOpen && !$('tixpanel').contains(ev.target)) closeTickets();
});

/* ---------------- 绑定 ---------------- */
$('go').onclick = generate;
$('savebtn').onclick = savePicks;
$('lbsave').onclick = async () => { await savePicks(); };
$('lbpick').onclick = async () => { await togglePick(lbIndex); openLb(lbIndex); };
$('lbclose').onclick = closeLb;
$('lbprev').onclick = () => lbStep(-1);
$('lbnext').onclick = () => lbStep(1);
$('lb').onclick = (ev) => { if (ev.target === $('lb') || ev.target.classList.contains('lbstage')) closeLb(); };
q.oninput = renderList;

document.addEventListener('keydown', (ev) => {
  if (!$('lb').hidden){
    if (ev.key === 'Escape'){ closeLb(); return; }
    if (ev.key === 'ArrowLeft'){ lbStep(-1); return; }
    if (ev.key === 'ArrowRight'){ lbStep(1); return; }
    if (ev.key === ' ' || ev.key === 'Enter'){
      ev.preventDefault();
      if (job && job.status === 'done') togglePick(lbIndex).then(() => openLb(lbIndex));
      return;
    }
    if (ev.key === 's' || ev.key === 'S'){ savePicks(); return; }
    return;
  }
  if (ev.key === 'Escape'){ if (tixOpen) closeTickets(); return; }
  if (ev.target.tagName === 'INPUT') return;
  if (ev.key === 'r' || ev.key === 'R'){ generate(); return; }
  if (ev.key === '\\'){ setRail(!app.classList.contains('off')); return; }
});

boot();
</script></body></html>
"""


# --------------------------------------------------------------- 设置页
# 独立一页：左边原来那个下拉面板放不下"缓存记录"，而且清缓存是要动手的事，
# 混在选片界面里容易误点。样式复用 BASE_CSS，只有列表部分追加了几条。
SETTINGS_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>帧选 · 设置</title>
<style>""" + BASE_CSS + r"""
.setbody{overflow:auto}
.setwrap{max-width:940px;margin:0 auto;padding:24px 22px 90px;display:flex;flex-direction:column;gap:16px}
a.ib{text-decoration:none}
.scard{background:var(--pane);border:1px solid var(--line);border-radius:3px;overflow:hidden}
.scard .hd{display:flex;align-items:center;gap:10px;padding:11px 15px;
           border-bottom:1px solid var(--line-2);background:#fdfdff}
.scard .hd>b{font-size:12.5px;font-weight:600;letter-spacing:.06em}
.scard .hd .sub{font:9.5px/1 var(--num);letter-spacing:.16em;color:var(--fg-3);text-transform:uppercase}
.scard .hd .sp{flex:1}
.hint{padding:11px 15px;font-size:11.5px;line-height:1.8;color:var(--fg-3);
      border-bottom:1px solid var(--line)}
.hint b{color:var(--fg-2);font-weight:500}
.cgrp{border-bottom:1px solid var(--line)}
.cgrp:last-child{border-bottom:0}
.cghd{display:flex;align-items:center;gap:10px;padding:9px 15px;background:rgba(55,64,92,.025)}
.cp{flex:1;min-width:0;font:11px/1.5 var(--num);color:var(--fg-2);
    overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cs{font:9.5px/1 var(--num);color:var(--fg-3);letter-spacing:.04em;flex:none}
.cbtn{padding:4px 9px;border:1px solid rgba(200,70,79,.35);border-radius:2px;
      font-size:11px;color:var(--bad);flex:none;
      transition:background .16s var(--ease),color .16s,border-color .16s}
.cbtn:hover{background:rgba(200,70,79,.07)}
.cbtn[disabled]{opacity:.4;cursor:not-allowed}
.cbtn.armed{background:var(--bad);border-color:var(--bad);color:#fff}
.cvid{padding:8px 15px 9px;border-top:1px solid var(--line)}
.cv1{display:flex;align-items:baseline;gap:8px}
.cv1 .nm{font-size:12px;color:var(--fg);flex:1;min-width:0;
         overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cv1 .meta{font:9.5px/1 var(--num);color:var(--fg-3);flex:none}
.tag.run{font:9px/1 var(--num);letter-spacing:.08em;color:var(--rose);flex:none;
         border:1px solid rgba(214,76,120,.4);border-radius:2px;padding:2px 4px}
.crounds{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.cr{font:9.5px/1 var(--num);letter-spacing:.03em;color:var(--fg-3);
    border:1px solid var(--line-2);border-radius:2px;padding:3px 6px;background:#fbfbfe}
.cr b{color:var(--fg-2);font-weight:500;margin:0 2px}
.cr i{font-style:normal;color:var(--rose-d)}
.cr.none{opacity:.6}
.cempty{padding:34px 16px;text-align:center;color:var(--fg-3);font-size:12px;line-height:2}
.cfoot{padding:10px 15px;font:9.5px/1.6 var(--num);color:var(--fg-3);
       border-top:1px solid var(--line-2);background:#fcfcff}
.toast{position:fixed;left:50%;bottom:24px;transform:translate(-50%,14px);z-index:90;
       padding:9px 16px;border-radius:3px;background:#2c3140;color:#fff;font-size:12px;
       opacity:0;pointer-events:none;box-shadow:0 8px 24px rgba(55,64,92,.22);
       transition:opacity .2s var(--ease),transform .2s var(--ease)}
.toast.on{opacity:1;transform:translate(-50%,0)}
.toast.err{background:var(--bad)}
@media(max-width:760px){
  .setwrap{padding:14px 10px 70px}
  .cghd{flex-wrap:wrap}
  .cp{flex-basis:100%}
  .cv1{flex-wrap:wrap}
  .cv1 .meta{flex-basis:100%;order:3}
  .scard .hd{flex-wrap:wrap}
  .scard .hd .sub{flex-basis:100%;order:3;padding-top:3px}
  .hint{font-size:11px}
}
</style></head><body class="setbody">

<div class="top">
  <a class="ib" href="/" title="返回选片（Esc）">←</a>
  <div class="brand"><i></i><b>帧选</b></div>
  <div class="now">设置 · 缓存</div>
  <a class="tb" href="/">返回选片</a>
</div>

<main class="setwrap">
  <section class="scard">
    <div class="hd"><b>生成</b><span class="sub">下一个工单生效</span><span class="sp"></span></div>
    <div class="srow">
      <div class="lbl"><b>后台预跑下一批</b>
        <span>第一批出满后接着把下一批时刻解好。点「重新生成」直接换上；切视频或改设置自动作废。</span></div>
      <label class="sw"><input type="checkbox" id="set-prefetch"><i></i></label>
    </div>
    <div class="srow">
      <div class="lbl"><b>首批最多看多少个时刻</b>
        <span>时刻均匀铺满整支片子，凑满张数就停，没看到的留给下一批。</span></div>
      <div class="seg" id="set-clusters">
        <button data-v="9">9</button><button data-v="15">15</button><button data-v="24">24</button>
      </div>
    </div>
    <div class="srow">
      <div class="lbl"><b>每个时刻取几帧</b>
        <span>3 = 前后各 0.6s 各看一眼取最好的；1 最快，但可能撞上眨眼。</span></div>
      <div class="seg" id="set-per">
        <button data-v="1">1</button><button data-v="3">3</button><button data-v="5">5</button>
      </div>
    </div>
    <div class="sfoot" id="setfoot"></div>
  </section>

  <section class="scard">
    <div class="hd">
      <b>缓存记录</b><span class="sub" id="csum"></span><span class="sp"></span>
      <button class="cbtn" id="call" disabled>全部清空</button>
    </div>
    <div class="hint">每支视频生成过的<b>轮次</b>（哪些时刻、多少分）和<b>已选封面</b>都记在这里，
      切回这支视频就能接着翻。<b>清空只丢这些记录和候选图</b>——视频文件、已经保存到视频目录的封面都不动。
      记录只活在当前服务进程里，重启后自然消失。</div>
    <div id="clist"><div class="cempty">读取中…</div></div>
    <div class="cfoot" id="cfoot"></div>
  </section>
</main>

<div class="toast" id="toast"></div>

<script>
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pad2 = (n) => String(n).padStart(2, '0');
const fmtB = (n) => !n ? '0 B' : n > 1073741824 ? (n/1073741824).toFixed(1)+' GB'
                  : n > 1048576 ? (n/1048576).toFixed(1)+' MB'
                  : n > 1024 ? Math.round(n/1024)+' KB' : n+' B';
const fmtT = (t) => { const d = new Date((t || 0) * 1000);
  return pad2(d.getMonth()+1) + '-' + pad2(d.getDate()) + ' '
       + pad2(d.getHours()) + ':' + pad2(d.getMinutes()); };

let setState = null, cache = null;

/* 从主页面过来时带着 dir/video，返回时原样带回去，省得重新找视频。 */
const QP = new URLSearchParams(location.search);
const BACK = (() => {
  const u = new URLSearchParams();
  ['dir', 'video'].forEach(k => { const v = QP.get(k); if (v) u.set(k, v); });
  const s = u.toString();
  return s ? '/?' + s : '/';
})();
document.querySelectorAll('a[href="/"]').forEach(a => { a.href = BACK; });

let toastT = null;
function toast(msg, err){
  const el = $('toast');
  el.textContent = msg;
  el.className = 'toast on' + (err ? ' err' : '');
  clearTimeout(toastT);
  toastT = setTimeout(() => { el.className = 'toast'; }, 3600);
}

/* ---------------- 生成设置 ---------------- */
async function loadSettings(){
  try { setState = await (await fetch('/api/settings')).json(); } catch(e){ return; }
  paintSettings();
}
function paintSettings(){
  if (!setState || !setState.values) return;
  $('set-prefetch').checked = !!setState.values.prefetch;
  document.querySelectorAll('#set-clusters button').forEach(b =>
    b.classList.toggle('on', +b.dataset.v === setState.values.clusters));
  document.querySelectorAll('#set-per button').forEach(b =>
    b.classList.toggle('on', +b.dataset.v === setState.values.per_pick));
  $('setfoot').textContent = '配置落盘于 ' + (setState.file || '—');
}
async function patchSettings(patch){
  try {
    const r = await fetch('/api/settings', {method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify(patch)});
    if (!r.ok){ const j = await r.json().catch(() => ({})); throw new Error(j.detail || ('HTTP ' + r.status)); }
    setState = await r.json();
    paintSettings();
    $('setfoot').textContent = '已保存 · 下一个工单生效';
  } catch(e){
    $('setfoot').textContent = '保存失败：' + e.message;
    paintSettings();
  }
}
$('set-prefetch').onchange = (e) => patchSettings({prefetch: e.target.checked});
document.querySelectorAll('#set-clusters button').forEach(b => b.onclick = () => patchSettings({clusters: +b.dataset.v}));
document.querySelectorAll('#set-per button').forEach(b => b.onclick = () => patchSettings({per_pick: +b.dataset.v}));

/* ---------------- 缓存记录 ---------------- */
async function loadCache(){
  try {
    cache = await (await fetch('/api/cache')).json();
  } catch(e){
    $('clist').innerHTML = '<div class="cempty">读不到缓存列表</div>';
    return;
  }
  renderCache();
}

function renderCache(){
  const box = $('clist'), allBtn = $('call');
  const d = cache || {dirs: [], total: {}};
  const t = d.total || {};
  const has = (t.videos || 0) > 0;
  allBtn.disabled = !has;
  if (!has){ allBtn.dataset.armed = ''; allBtn.classList.remove('armed'); allBtn.textContent = '全部清空'; }
  $('csum').textContent = has
    ? `${t.videos} 支视频 · ${t.rounds} 轮 · ${t.picks} 张已选 · ${t.frames} 帧 · ${fmtB(t.bytes)}`
    : '没有缓存';
  $('cfoot').textContent = d.jobs_dir ? '候选图目录 ' + d.jobs_dir : '';

  if (!d.dirs || !d.dirs.length){
    box.innerHTML = '<div class="cempty">还没有选帧记录。<br>'
      + '在主页面挑一支视频、生成一轮候选，这里就会出现它的轮次和已选。</div>';
    return;
  }
  box.innerHTML = d.dirs.map(g => {
    const stat = `${g.videos.length} 支 · ${g.rounds} 轮 · ${g.picks} 张已选 · ${fmtB(g.bytes)}`;
    const vids = g.videos.map(v => {
      const rounds = v.rounds.length
        ? v.rounds.map(r => `<span class="cr">R${r.n}<b>${r.count}</b>张`
            + (r.picks.length ? ' · <i>选 ' + r.picks.map(i => '#' + (i + 1)).join(' ') + '</i>' : '')
            + '</span>').join('')
        : '<span class="cr none">没有可翻的轮次</span>';
      return `<div class="cvid">
        <div class="cv1">
          <span class="nm" title="${esc(v.path)}">${esc(v.name)}</span>
          ${v.running ? '<span class="tag run">进行中</span>' : ''}
          <span class="meta">${v.round_count} 轮 · 已选 ${v.pick_count} · ${v.frames} 帧 · ${fmtT(v.updated)}</span>
        </div>
        <div class="crounds">${rounds}</div>
      </div>`;
    }).join('');
    return `<div class="cgrp">
      <div class="cghd">
        <span class="cp" title="${esc(g.dir)}">${esc(g.dir)}</span>
        <span class="cs">${stat}</span>
        <button class="cbtn" data-dir="${esc(g.dir)}">清空本目录</button>
      </div>
      <div class="cvids">${vids}</div>
    </div>`;
  }).join('');

  box.querySelectorAll('.cbtn').forEach(b =>
    b.onclick = () => clearCache({dir: b.dataset.dir}, b, '清空本目录'));
}

/** 两步确认：先点一下变红（4 分钟内不点就复原），再点才真的清。 */
async function clearCache(body, btn, label){
  if (btn.dataset.armed !== '1'){
    btn.dataset.armed = '1';
    btn.classList.add('armed');
    btn.textContent = '确认清空？';
    clearTimeout(btn._t);
    btn._t = setTimeout(() => {
      if (!btn.isConnected) return;
      btn.dataset.armed = ''; btn.classList.remove('armed'); btn.textContent = label;
    }, 4000);
    return;
  }
  btn.dataset.armed = '';
  btn.classList.remove('armed');
  btn.textContent = label;
  btn.disabled = true;
  try {
    const r = await fetch('/api/cache/clear', {method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || ('HTTP ' + r.status));
    toast(`已清空 ${j.removed} 条缓存 · ${j.frames} 帧 / ${fmtB(j.bytes)}`
      + (j.skipped && j.skipped.length ? `（${j.skipped.length} 个正在跑，跳过）` : ''));
    await loadCache();
  } catch(e){
    toast('清空失败：' + e.message, true);
    btn.disabled = false;
  }
}
$('call').onclick = () => {
  if (!cache || !(cache.total || {}).videos) return;
  clearCache({all: true}, $('call'), '全部清空');
};

document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape') location.href = BACK;
});

loadSettings();
loadCache();
</script></body></html>
"""
