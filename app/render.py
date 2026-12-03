"""Rendering: face-aware crop, resize, sharpen, JPEG encode."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .models import Face


def _crop_box(w: int, h: int, tw: int, th: int, face: Face | None, focus: str,
              zoom: float = 1.0) -> tuple[int, int, int, int]:
    aspect = tw / th
    if w / h > aspect:          # 源更宽 → 裁左右
        ch = h
        cw = max(1, int(round(h * aspect)))
    else:                       # 源更高 → 裁上下
        cw = w
        ch = max(1, int(round(w / aspect)))
    if zoom and zoom > 1.0:
        cw = max(2, int(round(cw / zoom)))
        ch = max(2, int(round(ch / zoom)))
    if focus == "face" and face is not None:
        # 人脸中心落在裁切框 42% 高度处（上方留头顶空间），水平居中
        x = int(round(min(max(0, face.cx - cw / 2), w - cw)))
        y = int(round(min(max(0, face.cy - 0.42 * ch), h - ch)))
    else:
        x, y = (w - cw) // 2, (h - ch) // 2
    return x, y, x + cw, y + ch


def render_cover(bgr: np.ndarray, out_path: str | Path, width: int, height: int,
                 fit: str = "cover", focus: str = "face", face: Face | None = None,
                 quality: int = 92, sharpen: bool = True, zoom: float = 1.0) -> tuple[int, int]:
    """Write one cover. Returns the actual (width, height) written."""
    img = Image.fromarray(bgr[:, :, ::-1])
    sw, sh = img.size
    tw, th = width, height

    if fit == "contain":
        scale = min(tw / sw, th / sh)
        nw, nh = max(1, int(sw * scale)), max(1, int(sh * scale))
        canvas = Image.new("RGB", (tw, th), (0, 0, 0))
        box = img.resize((nw, nh), Image.LANCZOS)
        canvas.paste(box, ((tw - nw) // 2, (th - nh) // 2))
        img = canvas
    else:
        if fit == "cover":
            x1, y1, x2, y2 = _crop_box(sw, sh, tw, th, face, focus, zoom)
            img = img.crop((x1, y1, x2, y2))
        if img.size != (tw, th):
            img = img.resize((tw, th), Image.LANCZOS)

    if sharpen and (img.size[0] < sw or img.size[1] < sh):
        img = img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=55, threshold=3))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, "JPEG", quality=int(quality), optimize=True, progressive=True, subsampling=1)
    return img.size
