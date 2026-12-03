"""One video -> N ranked candidates, one committed cover.

Flow
  1. ffprobe   -> duration/size/rotation, hard guards (too short, corrupt, no stream)
  2. grid      -> 161 个等距时间点（纯算术，不解码）
  3. seeds     -> 从网格上均匀挑 N 个时刻，加随机偏移（每次打开都不同）
  4. cluster   -> 每个时刻解 3 帧（±0.6s），打分，取簇内最高的一张
  5. emit      -> 簇一算完就出图：第 1 张和第 9 张之间不用等整批跑完
  6. top-up    -> 合格簇凑不满 count 时，从还没看过的时刻里继续补
  7. commit    -> 用户点中的那张落盘，输出目录只放成品

为什么不再"全采全评 161 帧再选 15 颗种子"：那要先把整支片子扫一遍（4K 原片 86 秒）
才有第一张图，用户在前两分钟里什么都看不到。现在把"评估"推迟到真正要用某个时刻时
才做，命中几簇就够交几张，剩下的时刻留给「重新生成」——总工作量不变，感知快了 20 倍。
"""
from __future__ import annotations

import logging
import os
import random
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator

from . import cache as cache_mod
from . import ffmpeg_io, naming, render
from .attrs import get_scorer as get_attr_scorer
from .config import Config
from .dedup import _rank_key, dhash, hamming
from .detector import FaceDetector
from .imgio import imread
from .models import CoverOutput, CoverResult, Frame, MediaInfo
from .occlusion import get_scorer as get_occ_scorer
from .scoring import score_frame

log = logging.getLogger("stagecover")

ProgressCb = Callable[[dict], None]
CoverCb = Callable[[CoverOutput], None]
MAX_CANDIDATES = 16


@dataclass
class CoverMaker:
    cfg: Config
    progress: ProgressCb | None = None
    on_cover: CoverCb | None = None
    # 后台预跑要在用户提交新工单时立刻让路：返回 True 就停在两个波次之间
    stop: Callable[[], bool] | None = None
    _detector: FaceDetector | None = field(default=None, repr=False)
    _local: threading.local = field(default_factory=threading.local, repr=False)
    _pool: ThreadPoolExecutor | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.progress is None:
            self.progress = lambda _e: None

    @property
    def detector(self) -> FaceDetector:
        # 懒加载 + 每线程一份：YuNet 的 setInputSize/detect 是有状态的，
        # inner=6 时多线程共用同一实例会互相踩（表现为偶发检不到脸）。
        # 模型只有 345KB，每线程一份的代价可以忽略。
        det = getattr(self._local, "det", None)
        if det is not None:
            return det
        det = FaceDetector(conf=self.cfg.scoring.face_conf)
        self._local.det = det
        if self._detector is None:
            self._detector = det          # 只用于后端探测/打一次日志
            if not det.available:
                log.warning("YuNet model unavailable - falling back to frame-only scoring")
            occ = get_occ_scorer(self.cfg.scoring.occlusion_model)
            att = get_attr_scorer(self.cfg.scoring.attrs_model)
            log.info("scoring backends: detector=%s occlusion=%s(%s) attrs=%s(%s)",
                     det.backend, occ.backend, occ.path, att.backend, att.path)
            if occ.backend == "none":
                log.warning("遮挡分类器没加载上 —— 遮挡项按不惩罚处理，请看 models/ 里有没有 "
                            "occlusion_cls_v16.onnx 和 onnxruntime")
            if att.backend == "none":
                log.warning("FaceLandmarker 没加载上 —— 睁眼/笑容退回关键点几何估计")
        return det

    # ---------------------------------------------------------------- browse
    def list_videos(self, root: Path) -> tuple[list[Path], list[Path]]:
        """Videos and sub-directories directly under `root` (flat, no recursion)."""
        s = self.cfg.scan
        videos: list[Path] = []
        dirs: list[Path] = []
        if not root.is_dir():
            return [], []
        for p in sorted(root.iterdir(), key=lambda x: x.name):
            if p.is_dir():
                if not p.name.startswith("."):
                    dirs.append(p)
                continue
            if not p.is_file() or p.suffix.lower() not in s.extensions:
                continue
            low = p.name.lower()
            if any(low.endswith(suf) for suf in s.skip_suffixes):
                continue
            if any(low.startswith(stem) for stem in s.skip_stems):
                continue
            videos.append(p)
        return videos, dirs

    # ------------------------------------------------------------------ make
    def make(self, video: Path, cand_dir: Path,
             exclude_ts: list[float] | None = None,
             count: int = 9,
             rng: random.Random | None = None) -> CoverResult:
        """Render `count` candidates into `cand_dir`.

        `exclude_ts` 是用户已经看过的时刻；早于 ±1.2s 的网格点直接不取，所以「重新
        生成」拿到的一定是别的画面。凑满 `count` 就停 —— 后面的时刻留着给下一批。
        """
        cfg = self.cfg
        s = cfg.sample
        rng = rng or random.Random()
        count = max(1, min(MAX_CANDIDATES, int(count)))
        seen = [float(t) for t in (exclude_ts or [])]
        t0 = time.time()
        res = CoverResult(video=str(video), clip=video.stem, status="ok", requested=count)
        self.progress({"event": "stage", "name": "probe", "text": "读取视频信息"})

        if not video.is_file():
            res.status, res.reason = "skipped", "file_not_found"
            return res

        info = ffmpeg_io.probe(video, timeout=cfg.scan.probe_timeout)
        res.info = info.to_dict()
        if not info.ok:
            res.status, res.reason = "skipped", info.error or "probe_failed"
            return res
        if info.duration < cfg.scan.min_duration:
            res.status, res.reason = "skipped", f"too_short:{info.duration:.1f}s"
            return res
        if cfg.scan.max_duration and info.duration > cfg.scan.max_duration:
            res.status, res.reason = "skipped", f"too_long:{info.duration:.0f}s"
            return res

        cand_dir.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="stagecover_"))
        store: cache_mod.CoarseCache | None = None
        key = ""
        fresh: dict[float, Frame] = {}
        try:
            res.engine = "seek"                    # 稀疏逐点解码，分段反而不划算
            grid = ffmpeg_io.sample_timestamps(
                info.duration, s.interval, s.max_samples, s.min_samples,
                s.head_trim, s.tail_trim)
            # 相邻两批不重叠：簇覆盖 seed±refine_window，所以要额外让出这个宽度，
            # 否则「重新生成」可能在某张封面前 0.5 秒再截一张几乎一样的
            window = round(s.refine_window + 1.2, 3)
            seeds = plan_seeds(grid, s.seed_top, seen, window, s.seed_jitter, rng)
            res.seeds = len(seeds)
            if not seeds:
                res.status, res.reason = "skipped", "no_unseen_moment"
                res.exhausted = True
                return res

            if s.cache:
                store = cache_mod.CoarseCache(
                    cache_mod.cache_root(cfg), s.cache_entries, s.cache_mb)
                key = cache_mod.make_cluster_key(video, cfg)
                cached = store.load_map(key)
            else:
                cached = {}
            if cached:
                res.cached = True

            upto = cfg.runtime.video_timeout
            gap = _gap_for(info.duration, cfg, count)
            kept: list[Frame] = []
            spare: list[Frame] = []
            wave = max(1, int(s.wave_clusters))
            self.progress({"event": "stage", "name": "sample",
                           "text": f"逐个看 {len(seeds)} 个时刻（每处 {s.refine_per_pick} 帧）"})

            def drain(batch: list[float]) -> None:
                gen = self._clusters(video, batch, work, res, cached, fresh)
                try:
                    for seed, frames in gen:
                        if self._stopped() or time.time() - t0 > upto:
                            return
                        best = _best(frames)
                        if best is None:
                            continue
                        if best.score <= 0 or not best.valid:
                            res.rejected_zero += 1
                            continue
                        best.seed_ts = seed
                        if _dupe(best, kept, cfg, True, gap):
                            spare.append(best)      # 看着太像：先记着，凑不满再放出来
                            continue
                        if self._emit(video, best, cand_dir, info, res, kept, work):
                            if len(kept) >= count:
                                return
                finally:
                    gen.close()                     # 提前收工：把没跑的任务取消掉

            used: list[float] = list(seen)
            idx = 0
            while idx < len(seeds) and len(kept) < count and not self._stopped():
                batch = seeds[idx:idx + wave]
                idx += wave
                used.extend(batch)                   # 计划了但没轮到的时刻留给下一批
                drain(batch)
                if time.time() - t0 > upto:
                    break

            # 补足：网格上还没碰过的时刻，按"均匀铺开"继续看，别逮着一处挖
            rest = [t for t in grid if _far_from(t, used, window)]
            while len(kept) < count and rest and not self._stopped() \
                    and time.time() - t0 <= upto:
                need = count - len(kept)
                take = min(len(rest), max(wave, min(need * 2, s.seed_top)))
                batch = spread_pick(rest, take, window, rng)
                used.extend(batch)
                rest = [t for t in rest if _far_from(t, batch, window)]
                drain(batch)

            # 还是不够：把"太像"的放回来，宁可略像也别少交
            for f in spare:
                if len(kept) >= count:
                    break
                if _dupe(f, kept, cfg, False, gap):
                    continue
                self._emit(video, f, cand_dir, info, res, kept, work)

            res.remaining = len(rest)
            res.exhausted = not rest
            res.covers.sort(key=lambda c: (-c.score, c.ts))
            if not res.covers:
                res.status = "skipped"
                res.reason = "no_valid_frame:face_blur/occluded/eyes_closed"
        except Exception as exc:
            log.exception("cover failed: %s", video)
            res.status, res.reason = "error", f"exception:{type(exc).__name__}:{exc}"
        finally:
            self._close_pool()
            if store is not None and fresh:
                try:
                    store.save_map(key, fresh)
                except Exception:               # 缓存坏了不该让整单失败
                    log.warning("缓存写入失败：%s", video.name, exc_info=True)
            res.elapsed = round(time.time() - t0, 1)
            if not cfg.runtime.keep_temp:
                shutil.rmtree(work, ignore_errors=True)
        return res

    # ---------------------------------------------------------------- commit
    def commit(self, video: Path, cand: CoverOutput, target_dir: Path,
               index: int = 1) -> CoverOutput:
        """Copy one candidate into the output dir under the naming template."""
        cfg = self.cfg
        ctx = naming.build_context(video, cand.width, cand.height)
        name = naming.render(cfg.output.naming, ctx, index, cand.score)
        target = naming.resolve_path(target_dir, cfg.output.subdir, ctx, name,
                                     cfg.output.on_conflict)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cand.path, target)
        return replace(cand, path=str(target), bytes=target.stat().st_size)

    # ------------------------------------------------------------- internals
    def _stopped(self) -> bool:
        return bool(self.stop and self.stop())

    def _executor(self, inner: int) -> ThreadPoolExecutor:
        """整单共用一个线程池。

        每波新建一个池会带来两个坑：① 线程局部的检测器跟着重建，YuNet/ONNX 每波
        重新加载一次（实测首图因此晚了 5 秒）；② 线程创建开销。池子在 make() 结束
        时才关，波次之间复用同一批线程。
        """
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=max(1, int(inner)))
        return self._pool

    def _close_pool(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _frame_at(self, path: Path, ts: float, work: Path, width: int) -> Frame | None:
        """一个时间点解一帧 + 打分。线程安全（检测器走 thread-local）。"""
        cfg = self.cfg
        img_path = work / f"c_{int(round(ts * 1000)):08d}.jpg"
        ok, _err = ffmpeg_io.grab_frame(
            path, ts, img_path, width=width, timeout=cfg.runtime.frame_timeout,
            threads=cfg.runtime.ffmpeg_threads, lut=cfg.sample.lut)
        if not ok:
            return None
        return self._score_image(img_path, ts, "cluster", "refine")

    def _score_image(self, img_path: Path, ts: float, tag: str,
                     stage: str = "coarse") -> Frame | None:
        """一张已落盘的图 -> Frame（读图 + 人脸 + 五条标准 + dHash）。线程安全。"""
        img = imread(img_path)
        if img is None:
            return None
        faces = self.detector.detect(img)
        sc = score_frame(img, faces, self.cfg.scoring)
        return Frame(path=str(img_path), ts=round(ts, 3),
                     width=img.shape[1], height=img.shape[0], stage=stage,
                     dhash=dhash(img), score=sc["score"], valid=sc["valid"],
                     reason=sc["reason"], faces=faces, detail=sc["detail"])

    def _clusters(self, path: Path, seeds: list[float], work: Path, res: CoverResult,
                  cached: dict[float, Frame],
                  fresh: dict[float, Frame]) -> Iterator[tuple[float, list[Frame]]]:
        """一批种子的 ±0.6s 三帧：谁先凑齐三帧谁先吐（出图的最小单位是簇）。

        以簇为单位出图，卡片就不会"变脸"——一张图摆上去就是它了，后面只可能被更
        高分的新卡片挤到后面去。缓存命中的簇直接吐，完全不碰 ffmpeg。
        """
        cfg = self.cfg
        s = cfg.sample
        per = max(1, int(s.refine_per_pick))
        duration = float(res.info.get("duration") or 0)
        inner = max(1, int(cfg.runtime.inner))

        pending: dict[float, int] = {}
        groups: dict[float, list[Frame]] = {}
        todo: list[tuple[float, float]] = []
        for seed in seeds:
            hit = cached.get(round(seed, 3))
            if hit is not None:
                yield seed, [hit]
                continue
            stamps = cluster_timestamps(seed, per, s.refine_window, duration)
            if not stamps:
                continue
            pending[seed] = len(stamps)
            groups[seed] = []
            todo.extend((seed, ts) for ts in stamps)
        if not todo:
            return

        pool = self._executor(min(inner, len(todo)))
        futs = {pool.submit(self._frame_at, path, ts, work, s.refine_width): (seed, ts)
                for seed, ts in todo}
        try:
            for fut in as_completed(futs):
                seed, _ts = futs[fut]
                try:
                    fr = fut.result()
                except Exception:               # 单帧失败不影响整簇
                    fr = None
                if fr is not None:
                    groups[seed].append(fr)
                    res.sampled += 1
                    if fr.valid:
                        res.scored += 1
                pending[seed] -= 1
                if pending[seed] <= 0 and groups[seed]:
                    best = _best(groups[seed])
                    if best is not None:
                        fresh[round(seed, 3)] = best      # 只留簇冠军进缓存
                    yield seed, groups[seed]
        finally:
            # 提前收工（凑满张数/用户取消）：把没跑的直接取消，跑着的由调用方结束
            for f in futs:
                f.cancel()

    def _emit(self, video: Path, frame: Frame, cand_dir: Path, info: MediaInfo,
              res: CoverResult, kept: list[Frame], work: Path) -> bool:
        """一张出图 + 立刻回调。文件名用稳定序号，重排只发生在前端。"""
        cid = f"c{len(kept) + 1:02d}"
        cand = self._render_candidate(video, frame, cand_dir, cid, info)
        if cand is None:
            return False
        kept.append(frame)
        res.covers.append(cand)
        self.progress({"event": "cover", "done": len(kept), "total": res.requested,
                       "text": f"已出 {len(kept)}/{res.requested} 张 · {_mmss(frame.ts)}"})
        if self.on_cover is not None:
            self.on_cover(cand)
        return True

    def _render_candidate(self, path: Path, frame: Frame, cand_dir: Path,
                          cid: str, info) -> CoverOutput | None:
        img = imread(frame.path)
        if img is None:
            return None
        faces = frame.faces or self.detector.detect(img)
        dom = None
        if faces:
            h, w = img.shape[:2]
            dom = max(faces, key=lambda f: f.area * (1.0 - 0.4 * abs(f.cx - w / 2) / max(w, 1)))
        # 尺寸基准取原片的显示尺寸（含旋转），解码帧只当兜底：
        # 精修失败退回粗采样帧时，仍然按原片比例出图，而不是出一张 640 宽的封面。
        sw = info.display_width or img.shape[1]
        sh = info.display_height or img.shape[0]
        tw, th = _target_size(sw, sh, self.cfg)
        target = cand_dir / f"{cid}.jpg"
        tmp = cand_dir / f"{cid}.jpg.tmp"
        try:
            w, h = render.render_cover(img, tmp, tw, th,
                                       fit=self.cfg.output.fit, focus=self.cfg.output.focus,
                                       face=dom, quality=self.cfg.output.jpeg_quality,
                                       sharpen=self.cfg.output.sharpen,
                                       zoom=self.cfg.output.zoom)
            os.replace(tmp, target)                   # 先写临时名再改名：UI 不会读到半张图
        except Exception as exc:
            log.warning("render failed %s: %s", target, exc)
            tmp.unlink(missing_ok=True)
            return None
        return CoverOutput(id=cid, video=str(path), ts=frame.ts, score=round(frame.score, 4),
                           path=str(target), width=w, height=h, detail=frame.detail,
                           bytes=target.stat().st_size)


def _mmss(ts: float) -> str:
    m, s = divmod(max(0, int(ts)), 60)
    return f"{m}'{s:02d}\""


def _best(frames: list[Frame]) -> Frame | None:
    return min(frames, key=_rank_key) if frames else None


def _far_from(t: float, points: list[float], window: float) -> bool:
    return all(abs(t - p) >= window for p in points)


def _dupe(f: Frame, kept: list[Frame], cfg: Config, strict: bool, gap: float = 0.0) -> bool:
    """和已出图的那几张是不是"同一张"：时间挨着 + 画面也像。

    严格档（phash_distance=8）拿来挡重复；凑不满时用宽松档（4）放行。`gap` 由素材
    长度算（短片按 10 秒塞 9 张会挤成 1 秒一张，得允许挨得更近）。
    """
    guard = cfg.dedup.phash_distance if strict else cfg.dedup.relax_distance
    gap = max(0.3, gap or cfg.dedup.min_gap)
    for k in kept:
        if abs(f.ts - k.ts) >= gap:
            continue
        if hamming(f.dhash, k.dhash) < guard:
            return True
    return False


def _gap_for(duration: float, cfg: Config, count: int) -> float:
    """两张候选之间至少要隔几秒：长片 1 秒，短片按"整片摊给 count 张"压紧。"""
    usable = max(1.0, duration - cfg.sample.head_trim - cfg.sample.tail_trim)
    return round(min(cfg.dedup.min_gap, max(0.3, usable / max(1, count))), 3)


def plan_seeds(grid: list[float], n: int, exclude: list[float], window: float,
               jitter: float = 0.35, rng: random.Random | None = None) -> list[float]:
    """在 161 点网格上均匀挑 n 个时刻，每个加一点随机偏移。

    均匀是为了"9 张必然散在整支片子上"，偏移是为了同一支视频每次打开看到的不是
    同一秒（`jitter` 以格宽为单位，0.35 ≈ ±17%）。已看过的时刻（±window）先剔掉，
    所以「重新生成」不会退回上一批。

    注意：**必须从 `usable` 里取基准点，不能在对 `lo..hi` 做线性插值**。插值只看
    首尾两端，会理所当然地落进中间被剔掉的那些空隙里 —— 之前就是这样：
    exclude=[30, 50, 58] 时 30 附近整段都被剔了，插值还是给出 30.33（距 30 只有
    0.33s），「重新生成」于是经常命中上一批的同一秒。抖动只允许在相邻可用点之间
    荡，荡出窗口就退回基准点。
    """
    rng = rng or random.Random()
    usable = [t for t in grid if _far_from(t, exclude, window)]
    if not usable:
        return []
    n = max(1, min(int(n), len(usable)))
    if n == 1:
        return [round(usable[0], 3)]
    # 在可用点上按序号等分取 n 个（usable 已经去掉了被排除的区段，所以是"跳过
    # 已看过的部分后仍然均匀铺满整片"）
    span = (usable[-1] - usable[0]) / max(1, len(usable) - 1)
    idxs = [int(round(i * (len(usable) - 1) / (n - 1))) for i in range(n)]
    raw: list[float] = []
    for i in idxs:
        base = usable[i]
        wobble = rng.uniform(-0.5, 0.5) * span * float(jitter)
        t = round(min(usable[-1], max(usable[0], base + wobble)), 3)
        raw.append(t if _far_from(t, exclude, window) else round(base, 3))
    # 偏移后可能贴到一起：短片上尤其明显，按"间隔 = 0.8 格"去重
    sep = max(0.4, min(window, span * 0.8))
    out: list[float] = []
    for t in sorted(raw):
        if not out or t - out[-1] >= sep:
            out.append(t)
    return out


def spread_pick(points: list[float], n: int, window: float,
                rng: random.Random | None = None) -> list[float]:
    """从剩余时刻里按"均匀铺开"挑 n 个（补足用）。

    纯随机会让补出来的几张扎堆在同一段，所以先等分再轻微抖一下。
    """
    rng = rng or random.Random()
    pts = sorted(points)
    if len(pts) <= n:
        return pts
    idx = [int(round(i * (len(pts) - 1) / max(1, n - 1))) for i in range(n)]
    picked = [pts[max(0, min(len(pts) - 1, i))] for i in idx]
    out: list[float] = []
    for t in picked:
        if not out or t - out[-1] >= window * 0.5:
            out.append(t)
    return out


def cluster_timestamps(seed: float, per: int, window: float, duration: float) -> list[float]:
    """一颗种子 -> 簇内各帧的时间点（前 0.6s / 种子 / 后 0.6s）。"""
    if per <= 1:
        return [round(max(0.0, seed), 3)]
    step = window * 2 / (per - 1)
    out: list[float] = []
    for k in range(per):
        ts = seed - window + k * step
        if -0.5 <= ts <= max(0.0, duration) + 0.5:
            out.append(round(max(0.0, ts), 3))
    return out


def _target_size(sw: int, sh: int, cfg: Config) -> tuple[int, int]:
    """封面尺寸跟原片同比例：横屏出横版、竖屏出竖版、4:3 出 4:3。

    长边对齐 `output.width/height` 里较大的那个（默认 1920），短边按原比例换算；
    原片长边本来就比它小就保持原始像素，不放大（放大只会糊，且不增加信息）。
    """
    ow, oh = cfg.output.width, cfg.output.height
    if not cfg.output.match_source or sw <= 0 or sh <= 0:
        return ow, oh
    long_limit = max(ow, oh)
    long_side = max(sw, sh)
    scale = 1.0 if long_side <= long_limit else long_limit / long_side
    tw = max(2, int(round(sw * scale)))
    th = max(2, int(round(sh * scale)))
    return tw, th


def _worst(frames: list[Frame], n: int = 8) -> list[dict]:
    bad = [f for f in frames if not f.valid]
    bad.sort(key=lambda f: f.ts)
    return [{"ts": f.ts, "reason": f.reason, "lapvar": f.detail.get("lapvar"),
             "luma": f.detail.get("luma")} for f in bad[:n]]
