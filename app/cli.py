"""CLI entry: serve | one | list | doctor."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

from .config import Config
from .pipeline import CoverMaker


def _setup_log(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")


def _apply_args(cfg: Config, a: argparse.Namespace) -> Config:
    return cfg.overrides(
        output__width=getattr(a, "width", None),
        output__height=getattr(a, "height", None),
        output__fit=getattr(a, "fit", None),
        output__jpeg_quality=getattr(a, "quality", None),
        output__subdir=getattr(a, "subdir", None),
        runtime__inner=getattr(a, "inner", None),
        runtime__keep_temp=getattr(a, "keep_temp", None),
        sample__interval=getattr(a, "interval", None),
        sample__max_samples=getattr(a, "max_samples", None),
    )


def cmd_list(a: argparse.Namespace) -> int:
    cfg = _apply_args(Config.load(a.config), a)
    maker = CoverMaker(cfg)
    root = Path(a.dir)
    videos, dirs = maker.list_videos(root)
    if a.json:
        print(json.dumps({"dir": str(root), "dirs": [d.name for d in dirs],
                          "videos": [{"name": v.name, "path": str(v),
                                      "size": v.stat().st_size if v.exists() else 0}
                                     for v in videos]}, ensure_ascii=False, indent=1))
        return 0
    print(f"{root}: {len(videos)} 个视频，{len(dirs)} 个子目录")
    for d in dirs:
        print(f"  [dir] {d.name}")
    for v in videos:
        try:
            size = v.stat().st_size / 1024 / 1024
        except OSError:
            size = 0
        print(f"  + {v.name}  ({size:.0f} MB)")
    return 0


def cmd_one(a: argparse.Namespace) -> int:
    cfg = _apply_args(Config.load(a.config), a)
    out_dir = Path(a.output)
    video = Path(a.video)
    maker = CoverMaker(cfg, progress=lambda e: _print_event(e, a.quiet))
    exclude = [float(x) for x in a.exclude.split(",") if x.strip()] if a.exclude else []
    count = max(1, min(16, a.count or cfg.output.candidates))
    cand_dir = Path(tempfile.mkdtemp(prefix="stagecover_cand_"))
    try:
        res = maker.make(video, cand_dir, exclude_ts=exclude, count=count)
        ranked = [{"rank": i + 1, "ts": c.ts, "score": c.score} for i, c in enumerate(res.covers)]
        saved = None
        if res.status == "ok" and res.covers:
            pick = max(1, min(len(res.covers), a.pick or 1))
            saved = maker.commit(video, res.covers[pick - 1], out_dir, pick)
            res.covers[pick - 1] = saved
            res.reason = ""
    finally:
        shutil.rmtree(cand_dir, ignore_errors=True)

    if a.json:
        print(json.dumps({**res.to_dict(), "ranked": ranked}, ensure_ascii=False, indent=1))
    elif saved:
        if not a.quiet:
            print("\n  候选")
            for r in ranked:
                print(f"    {r['rank']:>2}. {r['ts']:>7.1f}s   {r['score']:.3f}")
        print(f"\n封面  {saved.path}")
        print(f"      时间点 {saved.ts:.1f}s · 得分 {saved.score:.3f} · {saved.width}x{saved.height}")
        print(f"      候选 {len(res.covers)} 张 · 抽样 {res.sampled} 帧 · 耗时 {res.elapsed}s")
    else:
        print(f"\n失败  {res.status}: {res.reason}", file=sys.stderr)
    return 0 if saved else 2


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from .web import create_app
    cfg = _apply_args(Config.load(a.config), a)
    host = a.host or cfg.app.host
    port = a.port or cfg.app.port
    print(f"Stage Cover 启动: http://{host}:{port}  (config={cfg.source}, media={cfg.app.media_root})")
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info")
    return 0


def cmd_doctor(a: argparse.Namespace) -> int:
    import cv2

    from . import ffmpeg_io
    from .detector import FaceDetector
    det = FaceDetector()
    ff = shutil.which(ffmpeg_io.FFMPEG)
    fp = shutil.which(ffmpeg_io.FFPROBE)
    print(f"python      {sys.version.split()[0]}")
    print(f"opencv      {cv2.__version__}")
    print(f"ffmpeg      {ff or 'MISSING'}")
    print(f"ffprobe     {fp or 'MISSING'}")
    print(f"face model  {det.backend}")
    ok = bool(ff and fp and det.available)
    return 0 if ok else 1


def _print_event(e: dict, quiet: bool) -> None:
    if quiet:
        return
    kind = e.get("event")
    if kind == "stage":
        print(f"  · {e.get('text', e.get('name'))}", flush=True)
    elif kind == "sample":
        total = e.get("total") or 1
        done = e.get("done", 0)
        if done == 1 or done % 10 == 0 or done >= total:
            print(f"    抽帧 {done}/{total}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("frame-pick", description="舞台视频封面生成（一个视频一张封面）")
    p.add_argument("--config", help="配置文件路径（默认 config/default.yaml）")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="启动 Web 界面（选视频 → 生成封面）")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--width", type=int)
    s.add_argument("--height", type=int)
    s.add_argument("--fit", choices=["cover", "contain"])
    s.set_defaults(func=cmd_serve)

    o = sub.add_parser("one", help="命令行给单个视频生成一张封面")
    o.add_argument("--video", required=True, help="视频文件路径")
    o.add_argument("--output", required=True, help="封面输出目录")
    o.add_argument("--exclude", help="逗号分隔的时间点，跳过这些帧（相当于重新生成）")
    o.add_argument("--count", type=int, help="候选张数（默认用配置 output.candidates）")
    o.add_argument("--pick", type=int, help="把第几张候选落盘（默认 1 = 最高分）")
    o.add_argument("--width", type=int)
    o.add_argument("--height", type=int)
    o.add_argument("--fit", choices=["cover", "contain"])
    o.add_argument("--quality", type=int)
    o.add_argument("--subdir")
    o.add_argument("--inner", type=int, help="并发抽帧数")
    o.add_argument("--interval", type=float)
    o.add_argument("--max-samples", type=int)
    o.add_argument("--keep-temp", action="store_true")
    o.add_argument("--json", action="store_true")
    o.add_argument("--quiet", action="store_true")
    o.set_defaults(func=cmd_one)

    l = sub.add_parser("list", help="列出目录下的视频")
    l.add_argument("--dir", required=True)
    l.add_argument("--json", action="store_true")
    l.set_defaults(func=cmd_list)

    d = sub.add_parser("doctor", help="自检依赖")
    d.set_defaults(func=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    _setup_log(a.verbose)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
