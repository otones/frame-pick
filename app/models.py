"""Data contracts shared by every stage of the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class MediaInfo:
    path: str
    ok: bool
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    codec: str = ""
    rotation: int = 0
    bitrate: int = 0
    size_bytes: int = 0
    error: str = ""

    @property
    def rotated(self) -> bool:
        """手机竖拍常见存成 3840×2160 + rotation=90，解码后才是竖的。"""
        return abs(int(self.rotation)) % 180 == 90

    @property
    def display_width(self) -> int:
        return self.height if self.rotated else self.width

    @property
    def display_height(self) -> int:
        return self.width if self.rotated else self.height

    @property
    def short_side(self) -> int:
        return min(self.display_width, self.display_height)

    @property
    def portrait(self) -> bool:
        return self.display_height > self.display_width

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: list[tuple[float, float]] | None = None
    frontal: bool = True
    occluded: bool = False

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)


@dataclass
class Frame:
    """A decoded candidate frame plus everything we learned about it."""
    path: str
    ts: float
    width: int
    height: int
    stage: str = "coarse"          # coarse | refine | hires
    dhash: int = 0
    score: float = 0.0
    valid: bool = True
    reason: str = ""
    faces: list[Face] = field(default_factory=list)
    detail: dict[str, float] = field(default_factory=dict)
    seed_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("faces", None)
        d["face_count"] = len(self.faces)
        return d


@dataclass
class CoverOutput:
    """One rendered candidate (also the shape of the final committed cover)."""
    video: str
    ts: float
    score: float
    path: str
    width: int
    height: int
    detail: dict[str, float] = field(default_factory=dict)
    bytes: int = 0
    reused: bool = False           # 素材看尽后补位的老画面
    id: str = ""                   # 稳定标识：文件就叫 cNN.jpg，名次只在前端算

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CoverResult:
    """Outcome of one video -> N candidates."""
    video: str
    clip: str
    status: str                   # ok | skipped | error
    reason: str = ""
    info: dict[str, Any] = field(default_factory=dict)
    sampled: int = 0
    scored: int = 0
    elapsed: float = 0.0
    covers: list[CoverOutput] = field(default_factory=list)
    requested: int = 0
    seeds: int = 0                # 这一轮计划看多少个时刻（每处 refine_per_pick 帧）
    remaining: int = 0            # 网格上还没看过的时刻还剩几个
    exhausted: bool = False       # 没有更多没看过的时刻：重新生成按钮置灰
    rejected_zero: int = 0        # 判 0 分（糊/遮挡/闭眼）被跳过的时刻数
    cached: bool = False          # 命中了"时刻 -> 簇冠军"缓存
    engine: str = ""              # 解码方式，现在恒为 seek（稀疏逐点）
    top_rejected: list[dict[str, Any]] = field(default_factory=list)

    @property
    def cover(self) -> CoverOutput | None:
        return self.covers[0] if self.covers else None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["covers"] = [c.to_dict() for c in self.covers]
        return d
