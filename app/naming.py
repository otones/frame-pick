"""Output naming: template rendering, path safety, conflict policy."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DATE8 = re.compile(r"(20\d{6})")


def sanitize(text: str, maxlen: int = 120) -> str:
    s = _ILLEGAL.sub("_", str(text)).strip().strip(".")
    s = re.sub(r"\s{2,}", " ", s)
    return s[:maxlen].strip() or "untitled"


@dataclass
class NameContext:
    clip: str
    event: str
    date: str
    width: int
    height: int
    ext: str = ".jpg"


def build_context(video: Path, width: int, height: int, ext: str = ".jpg") -> NameContext:
    clip = sanitize(video.stem)
    event = sanitize(video.parent.name)
    m = _DATE8.search(clip) or _DATE8.search(event)
    date = m.group(1) if m else ""
    return NameContext(clip=clip, event=event, date=date, width=width, height=height, ext=ext)


def render(template: str, ctx: NameContext, index: int = 0, score: float = 0.0) -> str:
    """Render `template` with {clip} {event} {date} {index} {score} {width} {height} {ext}.

    单视频只出一张，模板里不写 {index} 就不追加序号；写了就按序号渲染。
    """
    tpl = template or "{clip}{ext}"
    values = {
        "clip": ctx.clip, "event": ctx.event, "date": ctx.date,
        "index": index, "score": round(score * 100), "width": ctx.width,
        "height": ctx.height, "ext": ctx.ext,
    }
    # 变量值先清洗，避免片段名里的 "/" 变成意外子目录
    safe = {k: (sanitize(v) if isinstance(v, str) and k != "ext" and k != "date" else v)
            for k, v in values.items()}
    safe["ext"] = ctx.ext if str(ctx.ext).startswith(".") else "." + str(ctx.ext)
    try:
        out = tpl.format_map(safe)
    except (KeyError, IndexError, ValueError):
        out = f"{ctx.clip}-{index}{ctx.ext}"
    # 模板里可能带子目录；逐段清洗，拒绝 .. 逃逸
    parts = [sanitize(p) for p in out.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    return "/".join(parts) if parts else f"{ctx.clip}-{index}{ctx.ext}"


def resolve_path(root: Path, subdir_tpl: str, ctx: NameContext, filename: str,
                 on_conflict: str = "suffix") -> Path:
    folder = root
    if subdir_tpl:
        sub = render(subdir_tpl + "/x", ctx, 0, 0.0).rsplit("/", 1)[0]
        if sub:
            folder = root / sub
    target = folder / filename
    if not target.exists() or on_conflict == "overwrite":
        return target
    if on_conflict == "skip":
        return target  # caller checks existence
    stem, suffix = target.stem, target.suffix
    for i in range(1, 1000):
        cand = target.with_name(f"{stem}_{i}{suffix}")
        if not cand.exists():
            return cand
    return target
