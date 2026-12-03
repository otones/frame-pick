"""ffmpeg/ffprobe wrapper. All subprocess calls are list-based (no shell)."""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

from .models import MediaInfo

FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE_BIN", "ffprobe")

_print_lock = threading.Lock()


class ProbeError(RuntimeError):
    pass


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=timeout, check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )


def probe(path: str | Path, timeout: float = 30.0) -> MediaInfo:
    p = str(path)
    size = 0
    try:
        size = Path(p).stat().st_size
    except OSError:
        pass
    cmd = [FFPROBE, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", p]
    try:
        cp = _run(cmd, timeout)
    except subprocess.TimeoutExpired:
        return MediaInfo(path=p, ok=False, size_bytes=size, error="probe_timeout")
    except OSError as exc:
        return MediaInfo(path=p, ok=False, size_bytes=size, error=f"ffprobe_missing:{exc}")
    if cp.returncode != 0:
        msg = cp.stderr.decode("utf-8", "ignore").strip().splitlines()
        return MediaInfo(path=p, ok=False, size_bytes=size,
                         error="probe_failed: " + (msg[-1] if msg else f"rc={cp.returncode}"))
    try:
        meta = json.loads(cp.stdout.decode("utf-8", "ignore") or "{}")
    except json.JSONDecodeError:
        return MediaInfo(path=p, ok=False, size_bytes=size, error="probe_bad_json")

    streams = meta.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    fmt = meta.get("format") or {}
    if video is None:
        return MediaInfo(path=p, ok=False, size_bytes=size, error="no_video_stream")

    def _f(v, default=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    duration = _f(video.get("duration")) or _f(fmt.get("duration"))
    fps = 0.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        num, _, den = str(video.get(key, "0/0")).partition("/")
        try:
            fps = float(num) / float(den) if float(den) else 0.0
        except (ValueError, ZeroDivisionError):
            fps = 0.0
        if fps > 0:
            break
    rotation = 0
    for sd in video.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rotation = int(float(sd["rotation"]))
            except (TypeError, ValueError):
                pass
    if not rotation:
        try:
            rotation = int(float((video.get("tags") or {}).get("rotate", 0)))
        except (TypeError, ValueError):
            rotation = 0
    return MediaInfo(
        path=p, ok=True,
        duration=duration,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        fps=fps,
        codec=str(video.get("codec_name") or ""),
        rotation=rotation,
        bitrate=int(_f(fmt.get("bit_rate"))),
        size_bytes=size or int(_f(fmt.get("size"))),
    )


def grab_frame(src: str | Path, ts: float, out_path: str | Path,
               width: int = 640, timeout: float = 40.0,
               threads: int = 2, quality: int = 2, lut: str = "") -> tuple[bool, str]:
    """Decode exactly one frame at `ts` (fast seek + accurate trim) into out_path."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    ts = max(0.0, float(ts))
    vf = f"scale='min({int(width)},iw)':-2"
    if lut:
        vf += ",lut3d=file='" + str(lut).replace("\\", "/").replace("'", r"'\''") + "'"
    cmd = [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{ts:.3f}", "-i", str(src),
        "-map", "0:v:0", "-frames:v", "1", "-an", "-sn", "-dn",
        "-vf", vf, "-q:v", str(quality), "-threads", str(threads),
        "-y", str(out),
    ]
    try:
        cp = _run(cmd, timeout)
    except subprocess.TimeoutExpired:
        return False, "frame_timeout"
    except OSError as exc:
        return False, f"ffmpeg_missing:{exc}"
    if cp.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        err = cp.stderr.decode("utf-8", "ignore").strip().splitlines()
        return False, (err[-1] if err else f"ffmpeg_rc={cp.returncode}")
    return True, ""


def sample_timestamps(duration: float, interval: float, max_samples: int,
                      min_samples: int, head_trim: float, tail_trim: float) -> list[float]:
    start = min(head_trim, max(0.0, duration * 0.1))
    end = duration - min(tail_trim, max(0.0, duration * 0.1))
    if end - start < 1.0:
        start, end = 0.0, max(0.1, duration)
    span = end - start
    step = max(interval, span / max(1, max_samples))
    n = int(span / step) + 1
    if n < min_samples:
        step = span / max(1, min_samples - 1)
        n = min_samples
    return [round(start + i * step, 3) for i in range(n) if start + i * step <= end]
