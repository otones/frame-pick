"""Configuration loading: YAML file -> env overrides -> validated dataclasses.

Precedence (low -> high): built-in defaults in default.yaml, user config file
(SC_CONFIG), individual env vars (SC_*).
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PKG_ROOT / "config" / "default.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class ScanCfg:
    extensions: list[str] = field(default_factory=lambda: [".mp4", ".mov", ".mkv", ".m4v", ".avi", ".ts", ".flv"])
    skip_suffixes: list[str] = field(default_factory=lambda: ["~part", ".part", ".tmp", ".crdownload"])
    skip_stems: list[str] = field(default_factory=lambda: ["thumbs", "desktop"])
    min_size_mb: float = 1.0
    min_duration: float = 3.0
    max_duration: float = 0.0          # 0 = no cap
    probe_timeout: float = 30.0


@dataclass
class SampleCfg:
    coarse_width: int = 640
    interval: float = 0.25           # 0.25s 一帧：短素材能抽到 ~100 个时间点，
                                     # 密集采样是为了"在每秒里挑最好的那一瞬"，
                                     # 去重时仍按 dedup.min_gap 保 1 秒一张
    max_samples: int = 160
    min_samples: int = 60
    head_trim: float = 2.0
    tail_trim: float = 2.0
    refine_per_pick: int = 3         # 每颗种子抓几帧：3 = 前 0.6s / 种子 / 后 0.6s
    refine_window: float = 0.6
    refine_width: int = 1600
    seed_top: int = 15               # 一轮最多看多少个时刻（不是一个时刻看多少帧）
    wave_clusters: int = 3           # 每波发几簇：凑满张数就停，剩下的时刻留给下一批
    seed_jitter: float = 0.35        # 均匀网格上的随机偏移（以格宽为单位，0.35 = ±17%）
    prefetch: bool = True            # 第一批出完后台接着跑下一批，点「重新生成」立刻出
    time_budget: float = 120.0        # 单视频解码预算（秒）
    lut: str = ""                      # 可选 .cube LUT，用于 D-Log 等 log 素材
    # ---- 2026-12-02 起不再走"全采全评"，下面几项只留给旧的粗采样路径/CLI 兼容 ----
    adaptive: bool = True
    adaptive_budget: float = 45.0
    adaptive_max: int = 96
    engine: str = "auto"              # seek | segment | auto
    segment_max_mbps: float = 80.0
    segment_points: int = 40
    segment_threads: int = 2
    # ---- 粗采样缓存 ----
    cache: bool = True
    cache_dir: str = ""               # 空 = {app.default_output}/.sc-cache
    cache_entries: int = 20           # 最多缓存多少个视频
    cache_mb: float = 512.0           # 缓存总容量上限


@dataclass
class OutputCfg:
    width: int = 1920
    height: int = 1080
    fit: str = "cover"                 # cover | contain
    focus: str = "face"                # face | center
    match_source: bool = True          # 封面按原片比例出：横屏出横版、竖屏出竖版、
                                       # 4:3 出 4:3；width/height 的大者当长边基准
    zoom: float = 1.0                  # >1 围绕人脸收紧裁切
    jpeg_quality: int = 92
    sharpen: bool = True
    candidates: int = 9               # 一次生成多少张候选
    naming: str = "{clip}.jpg"         # {clip} {event} {date} {score} {width} {height} {ext}
    subdir: str = ""                   # "" = flat, "{date}/{clip}" = grouped
    on_conflict: str = "overwrite"     # overwrite | suffix


@dataclass
class ScoringCfg:
    blur_reject: float = 14.0            # 整帧 Laplacian 方差下限（640px 归一化）
    dark_reject: float = 18.0
    bright_reject: float = 246.0
    # ---- 人脸级的硬阈值（2026-12-01 按"封面可用"五条标准定的）----
    face_blur_reject: float = 120.0      # 人脸框内(128px) lapvar 下限，低于即 0 分（小脸兜底）
    # 2026-12-02：大脸改按"原尺寸锐度"判 —— q = lapvar/灰度方差，不缩放
    face_q_reject: float = 0.13          # 原尺寸锐度下限，低于即 0 分（实测糊脸 ≤0.11、清楚 ≥0.15）
    face_q_min_px: int = 64              # 脸宽小于这个像素数时 q 噪声太大，走 lapvar@128 老判据
    occlusion_model: str = "models/occlusion_cls_v16.onnx"
    occlusion_reject: float = 0.85       # 遮挡概率 ≥ 直接 0 分
    attrs_model: str = "models/face_landmarker.task"
    eyes_closed_reject: float = 0.45     # eyeBlink blendshape ≥ 视为闭眼，0 分
    smile_full: float = 0.55             # mouthSmile 到多少算满分笑容
    continuous_frontal: bool = True      # False 退回旧的二值 frontal（1.0/0.42）
    weights: dict[str, float] = field(default_factory=lambda: {
        "occlusion": 0.24, "eyes": 0.18, "face_frontal": 0.15, "face_sharpness": 0.14,
        "smile": 0.13, "face_size": 0.10, "composition": 0.04, "exposure": 0.02,
    })
    min_face_ratio: float = 0.004
    max_face_ratio: float = 0.55
    prefer_single_face: bool = True
    face_conf: float = 0.6


@dataclass
class DedupCfg:
    phash_distance: int = 8
    min_gap: float = 1.0               # 两次"换一张"之间至少间隔的秒数
    relax_distance: int = 4


@dataclass
class RuntimeCfg:
    inner: int = 6                     # 单视频内部并发抽帧数
    frame_timeout: float = 40.0
    video_timeout: float = 900.0
    keep_temp: bool = False
    ffmpeg_threads: int = 1


@dataclass
class AppCfg:
    host: str = "0.0.0.0"
    port: int = 8080
    allow_roots: list[str] = field(default_factory=lambda: ["/data"])
    auth_token: str = ""
    media_root: str = "/data/in"       # 视频浏览的起点
    default_output: str = "/data/out"
    settings_file: str = ""            # 空 = {default_output}/.sc-settings.json（设置页持久化）


@dataclass
class Config:
    app: AppCfg = field(default_factory=AppCfg)
    scan: ScanCfg = field(default_factory=ScanCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    scoring: ScoringCfg = field(default_factory=ScoringCfg)
    dedup: DedupCfg = field(default_factory=DedupCfg)
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)
    source: str = "default"

    # ---- construction -------------------------------------------------
    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        raw: dict[str, Any] = {}
        if DEFAULT_CONFIG.exists():
            raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
        cfg_path = path or os.environ.get("SC_CONFIG")
        if cfg_path and Path(cfg_path).exists():
            raw = _merge(raw, yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) or {})
        raw = _merge(raw, _env_overrides())
        return cls.from_dict(raw, source=str(cfg_path or DEFAULT_CONFIG))

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source: str = "dict") -> "Config":
        cfg = cls(source=source)
        for section, value in (raw or {}).items():
            target = getattr(cfg, section, None)
            if target is None or not isinstance(value, dict):
                continue
            valid = {f.name for f in fields(target)}
            for k, v in value.items():
                key = k.replace("-", "_")
                if key in valid:
                    setattr(target, key, v)
        cfg.output.width = max(64, int(cfg.output.width))
        cfg.output.height = max(64, int(cfg.output.height))
        cfg.runtime.inner = max(1, min(16, int(cfg.runtime.inner)))
        cfg.output.candidates = max(1, min(16, int(cfg.output.candidates)))
        cfg.scan.extensions = [e.lower() if str(e).startswith(".") else "." + str(e).lower()
                               for e in cfg.scan.extensions]
        if cfg.output.fit not in {"cover", "contain"}:
            raise ValueError(f"output.fit must be cover|contain, got {cfg.output.fit!r}")
        if cfg.output.on_conflict not in {"overwrite", "suffix"}:
            raise ValueError("output.on_conflict must be overwrite|suffix")
        if cfg.sample.engine not in {"seek", "segment", "auto"}:
            cfg.sample.engine = "auto"
        cfg.sample.adaptive_max = max(24, int(cfg.sample.adaptive_max))
        cfg.sample.segment_points = max(4, int(cfg.sample.segment_points))
        total = sum(cfg.scoring.weights.values())
        if abs(total - 1.0) > 0.05:
            cfg.scoring.weights = {k: v / total for k, v in cfg.scoring.weights.items()}
        return cfg

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for section in ("app", "scan", "sample", "output", "scoring", "dedup", "runtime"):
            out[section] = {f.name: getattr(getattr(self, section), f.name) for f in fields(getattr(self, section))}
        out["source"] = self.source
        return out

    def overrides(self, **kwargs: Any) -> "Config":
        """Return a copy with output/runtime knobs replaced (CLI and web request)."""
        new = copy.deepcopy(self)
        for dotted, value in kwargs.items():
            if value is None:
                continue
            section, _, key = dotted.partition("__")
            if not key:
                continue
            target = getattr(new, section, None)
            if target is None or not hasattr(target, key):
                continue
            current = getattr(target, key)
            try:
                if isinstance(current, bool):
                    value = bool(value) if not isinstance(value, str) else value.lower() in {"1", "true", "yes", "on"}
                elif isinstance(current, int):
                    value = int(value)
                elif isinstance(current, float):
                    value = float(value)
            except (TypeError, ValueError):
                continue
            setattr(target, key, value)
        return new


def _env_overrides() -> dict[str, Any]:
    """SC__OUTPUT__WIDTH=1280  ->  {"output": {"width": 1280}}"""
    out: dict[str, Any] = {}
    for key, val in os.environ.items():
        if not key.startswith("SC__"):
            continue
        parts = key[4:].lower().split("__")
        if len(parts) != 2:
            continue
        out.setdefault(parts[0], {})[parts[1]] = val
    return out
