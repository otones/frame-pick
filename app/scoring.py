"""Frame quality scoring —— 按"封面能用不用"的五条标准打分。

用户定的五条（2026-12-01）：
  1. 脸不能糊            糊了 0 分
  2. 遮挡越少越好        遮挡概率（ONNX 分类器）连续扣分，超过阈值直接 0 分
  3. 越正对镜头越好      5 点关键点算连续正对度（两眼间距/眼线水平/鼻尖偏移/嘴角偏移）
  4. 眼睛要睁着          闭眼 0 分（FaceLandmarker 的 eyeBlink blendshape）
  5. 有笑容得分高        mouthSmile blendshape，归一化后计入

前四条里 2/4 有硬阈值（0 分），1 也是硬阈值；3/5 是连续项。帧级指标（曝光、构图、
色彩）降级成小权重，只在人脸项接近时做同分排序用 —— 以前的权重表里帧级项占了 0.36，
等于让"整体好看但脸糊了"的帧赢过"脸很清楚"的帧，和这五条标准冲突。

判 0 分的帧并不会"分数抹平"：`score` 归零，分级分留在 `detail["graded"]`，选帧时用
`(score, graded)` 两级排序，所以同一批里遮挡 0.90 的帧仍然排在遮挡 0.99 的帧前面。

所有全局指标都在 640px 归一化副本上算，粗采样（800px）和精修（1600px）才可比。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .attrs import get_scorer as get_attr_scorer
from .config import ScoringCfg
from .models import Face
from .occlusion import get_scorer as get_occ_scorer

NORM_SIDE = 640


def _norm(img: np.ndarray, side: int = NORM_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= side:
        return img
    s = side / longest
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def _lapvar(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())


def _colorfulness(bgr: np.ndarray) -> float:
    b, g, r = cv2.split(bgr.astype(np.float32))
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(math.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * math.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def _gauss(x: float, mu: float, sigma: float) -> float:
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _clip01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _face_crop(bgr: np.ndarray, f: Face) -> np.ndarray | None:
    """只取人脸框本身、不外扩：外扩会把背景/头发的纹理算进来，脸糊了也能拿高分。"""
    h, w = bgr.shape[:2]
    x1 = int(max(0, f.x)); y1 = int(max(0, f.y))
    x2 = int(min(w, f.x + f.w)); y2 = int(min(h, f.y + f.h))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return bgr[y1:y2, x1:x2]


def _face_lapvar(bgr: np.ndarray, f: Face) -> float:
    """人脸裁片缩到 128 后的 Laplacian 方差 —— 老的小脸兜底判据。

    这个值只说明"这张脸相对它自己的尺寸还有多少细节"，并不是绝对锐度：
    把一张 650px 的糊脸缩到 128，模糊半径跟着缩 5 倍，看起来就"不清不糊"了
    （实测同一帧 @128 = 887，按成片尺度量只有 148、按对比度归一化 0.105）。
    所以大脸不能只靠它判，见 `_face_acutance`。
    """
    crop = _face_crop(bgr, f)
    if crop is None:
        return 0.0
    crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    return _lapvar(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))


def _face_acutance(bgr: np.ndarray, f: Face) -> tuple[float, int]:
    """按**解码原尺寸**量锐度，返回 (q, 人脸像素宽)。

    q = Laplacian 方差 / 灰度方差，即"细节能量占总能量的比例"——去掉了对比度、
    曝光、肤色这些干扰，剩下的是真正的高频成分。

    关键是**不缩放**：以前统一缩到 128 才比较，等于把大脸降采样 4~5 倍，
    失焦/拖影被一起缩没了。用户这单就是典型：03:15.8 那张脸在成片里 325px 宽，
    @128 拿到 887 分（判"清晰"），按原尺寸量 q=0.105，和肉眼看到的糊对得上；
    同一支片子里清楚的帧 q 都在 0.2 以上。
    """
    crop = _face_crop(bgr, f)
    if crop is None:
        return 1.0, 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float64)
    var = float(gray.var())
    if var < 1e-6:
        return 0.0, crop.shape[1]
    return _lapvar(gray) / var, crop.shape[1]


def _face_sharpness(q: float) -> float:
    # 实测（1600px 解码、按原尺寸量）：糊脸 q≈0.07~0.11，清楚的脸 0.2~1.4
    # k=0.35 的饱和曲线：q=0.15 → 0.35，0.25 → 0.51，0.45 → 0.72，0.9 → 0.92
    return 1.0 - math.exp(-q / 0.35)


def _frontal_score(f: Face) -> float:
    """正对镜头程度 0..1（越大越正）。只用 5 点关键点，不依赖额外模型。

    eye_ratio = 两眼水平间距 / 人脸框宽：正面约 0.45~0.50，纯侧面掉到 0.2 以下。
    """
    if not f.landmarks or len(f.landmarks) < 5:
        return 1.0 if f.frontal else 0.35
    (rx, ry), (lx, ly) = f.landmarks[0], f.landmarks[1]
    nx, ny = f.landmarks[2]
    (mr_x, mr_y), (ml_x, ml_y) = f.landmarks[3], f.landmarks[4]
    eye_dx = abs(lx - rx) or 1e-6
    eye_ratio = eye_dx / max(f.w, 1e-6)
    f_eye = _clip01((eye_ratio - 0.22) / 0.22)                 # 0.22 侧面 → 0.44 正面 → 1
    f_tilt = 1.0 - _clip01(abs(ly - ry) / (eye_dx * 0.35))     # 头部左右歪
    f_nose = 1.0 - _clip01(abs(nx - (rx + lx) / 2) / (eye_dx * 0.40))
    f_mouth = 1.0 - _clip01(abs((mr_x + ml_x) / 2 - (rx + lx) / 2) / (eye_dx * 0.45))
    return _clip01(0.45 * f_eye + 0.20 * f_tilt + 0.20 * f_nose + 0.15 * f_mouth)


def _mouth_geometry(f: Face) -> tuple[float, float]:
    """关键点兜底的表情分：没装 mediapipe 时用。返回 (score, mouth_width_ratio)。"""
    if not f.landmarks or len(f.landmarks) < 5:
        return 0.35, 0.0
    (rx, ry), (lx, ly) = f.landmarks[0], f.landmarks[1]
    (mr_x, mr_y), (ml_x, ml_y) = f.landmarks[3], f.landmarks[4]
    face_w = max(f.w, 1e-6)
    mouth_w = math.dist((mr_x, mr_y), (ml_x, ml_y)) / face_w
    eye_mid_y = (ry + ly) / 2
    lift = (eye_mid_y - (mr_y + ml_y) / 2) / max(f.h, 1e-6)
    openness = _clip01((mouth_w - 0.26) / 0.16)
    lift_bonus = _clip01((lift - 0.42) / 0.18) * 0.35
    tilt = min(1.0, abs(mr_y - ml_y) / max(f.h * 0.12, 1e-6))
    score = _clip01(0.75 * openness + lift_bonus - 0.10 * tilt)
    if score < 0.15 and abs((rx + lx) / 2 - (mr_x + ml_x) / 2) < face_w * 0.15:
        score = 0.25                       # 面无表情兜底，别把正常帧压死
    return score, mouth_w


def _composition(f: Face, w: int, h: int) -> tuple[float, bool]:
    cx, cy = f.cx / w, f.cy / h
    horiz = 1.0 - min(1.0, abs(cx - 0.5) / 0.32)
    # 竖版舞台直拍常见全身构图，人脸天然偏上；横版则更接近 42% 的常规构图
    ideal_cy, sigma = (0.34, 0.20) if h > w else (0.42, 0.17)
    vert = _gauss(cy, ideal_cy, sigma)
    cut = (f.x <= w * 0.005 or f.y <= h * 0.005 or
           f.x + f.w >= w * 0.995 or f.y + f.h >= h * 0.995)
    headroom = f.y / h
    if not cut and headroom < 0.015:
        cut = True
    return float(0.55 * horiz + 0.45 * vert), cut


def _dominant_face(faces: list[Face], w: int, h: int) -> Face | None:
    if not faces:
        return None
    diag = math.hypot(w, h)
    best, best_s = None, -1.0
    for f in faces:
        d = math.hypot(f.cx - w / 2, f.cy - h / 2) / (diag / 2)
        # 面积用线性、不开方：开方会把大脸/小脸的差距压扁（164px vs 100px 面积差 2.7 倍，
        # 开方后只剩 1.6 倍），小脸更容易靠"离中心近 + 置信度高"抢到主脸位。
        # 线上 c01 那种"主角在右边缘、背景路人居中"的帧就是这么选出配角的。
        s = (f.area / (w * h)) * f.score * (1.0 - 0.55 * min(1.0, d))
        if s > best_s:
            best, best_s = f, s
    return best


def score_frame(bgr: np.ndarray, faces: list[Face], cfg: ScoringCfg,
                occ=None, attr=None) -> dict:
    """Returns {valid, reason, score, detail}. Never raises on odd input.

    occ / attr 用于注入已实例化的模型（测试里传假实现），默认按 cfg 里的路径懒加载。
    """
    if bgr is None or bgr.size == 0:
        return {"valid": False, "reason": "empty_frame", "score": 0.0, "detail": {}}
    h, w = bgr.shape[:2]
    small = _norm(bgr)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap = _lapvar(gray)
    mean = float(gray.mean())
    clip_hi = float((gray > 246).mean())
    clip_lo = float((gray < 9).mean())

    detail: dict[str, float] = {
        "lapvar": round(lap, 2), "luma": round(mean, 1),
        "clip_hi": round(clip_hi, 4), "clip_lo": round(clip_lo, 4),
        "face_count": float(len(faces)),
    }
    # 整帧级硬拒：整张都糊/全黑/过曝，连构图都没法看
    if lap < cfg.blur_reject:
        return {"valid": False, "reason": "blur", "score": 0.0, "detail": detail}
    if mean < cfg.dark_reject:
        return {"valid": False, "reason": "too_dark", "score": 0.0, "detail": detail}
    if mean > cfg.bright_reject or clip_hi > 0.35:
        return {"valid": False, "reason": "overexposed", "score": 0.0, "detail": detail}

    sharp = 1.0 - math.exp(-lap / 1200.0)
    exposure = _gauss(mean, 126.0, 72.0) * (1.0 - min(1.0, (clip_hi + clip_lo) * 2.5))
    contrast = 1.0 - math.exp(-float(gray.std()) / 58.0)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = float(hsv[..., 1].mean()) / 255.0
    color = _gauss(sat, 0.42, 0.26) * (0.5 + 0.5 * contrast)
    detail.update({"sharpness": round(sharp, 3), "exposure": round(exposure, 3),
                   "contrast": round(contrast, 3), "sat": round(sat, 3)})

    dom = _dominant_face(faces, w, h)
    if dom is None:
        # 没脸：只按画面本身给分，且封顶 0.55 —— 封面要的是脸，别让空镜赢过有脸的
        frame_only = 0.55 * sharp + 0.30 * exposure + 0.15 * color
        score = float(max(0.0, min(1.0, 0.55 * frame_only)))
        detail.update({"no_face": 1.0, "score": round(score, 4), "penalty": 1.0})
        return {"valid": True, "reason": "", "score": score, "detail": detail}

    mine = occ if occ is not None else get_occ_scorer(cfg.occlusion_model)
    mine_attr = attr if attr is not None else get_attr_scorer(cfg.attrs_model)

    f_ratio = dom.area / float(w * h)
    face_size = math.exp(-0.5 * (math.log(max(f_ratio, 1e-6) / 0.06) / 0.85) ** 2)
    if f_ratio < cfg.min_face_ratio:
        face_size *= 0.4
    if f_ratio > cfg.max_face_ratio:
        face_size *= 0.6

    face_lap = _face_lapvar(bgr, dom)                 # @128：小脸兜底
    face_q, face_px = _face_acutance(bgr, dom)        # 原尺寸：绝对锐度
    fsharp = _face_sharpness(face_q)
    frontal = _frontal_score(dom) if cfg.continuous_frontal else (1.0 if dom.frontal else 0.42)
    comp, cut = _composition(dom, w, h)

    p_occ = mine.prob(bgr, dom) if mine is not None else None
    occ_term = 1.0 if p_occ is None else _clip01(1.0 - p_occ)

    a = mine_attr.analyze(bgr, dom) if mine_attr is not None else None
    blink = a["blink"] if a else None
    if blink is None:
        eyes_term = 1.0                     # 判不了就不扣分，不能凭空判人闭眼
        smile_raw = None
    else:
        eyes_term = _clip01(1.0 - blink)
        smile_raw = a["smile"]
    if smile_raw is None:
        smile_term, mouth_w = _mouth_geometry(dom)
        smile_src = "landmark"
    else:
        smile_term = _clip01(smile_raw / max(cfg.smile_full, 1e-6))
        mouth_w = 0.0
        smile_src = "blendshape"

    detail.update({
        "face_ratio": round(f_ratio, 4), "face_lapvar": round(face_lap, 1),
        "face_q": round(face_q, 4), "face_px": face_px,
        "face_sharpness": round(fsharp, 3), "frontal": round(frontal, 3),
        "occ_p": -1.0 if p_occ is None else round(p_occ, 3),
        "eyes_open": -1.0 if blink is None else round(1.0 - blink, 3),
        "blink": -1.0 if blink is None else round(blink, 3),
        "smile": round(smile_term, 3), "smile_src": smile_src,
        "expression": round(smile_term, 3), "mouth_ratio": round(mouth_w, 3),
        "composition": round(comp, 3), "face_cut": float(cut),
        "face_score": round(dom.score, 3),
    })

    # ---- 正常项先算完，硬规则留到最后：命中硬规则记 0 分，但把分级分留在
    #      detail["graded"] 里当同组排序用（"遮挡越少越好"在同一批被判遮挡的帧之间
    #      也要成立，否则一支直播素材里全是握麦贴嘴的帧，6 张全是 0 分、彼此不可比）。
    penalty = 1.0
    if cut:
        penalty *= 0.70
    # 主脸比"没人"大不了多少时，这张封面等于没人。线上 c01 就是这个形态：脸宽 64px、
    # 面积占画面 0.11%，face_size 项被高斯压到 1.6e-5（等于 0），权重又只有 0.10，
    # "正对 0.91 + 不遮挡 + 睁眼"几项几乎满分就凑出 0.735 排第一。
    # 分两档（阈值沿用 min_face_ratio=0.004，约等于脸宽占画面宽 6%）：
    #   不到一半 → 当成没人，×0.35；不到一档 → 明显远景，×0.60
    tiny = 0.0
    if f_ratio < cfg.min_face_ratio:
        tiny = 0.35 if f_ratio < cfg.min_face_ratio * 0.5 else 0.60
        penalty *= tiny
    n = len(faces)
    if cfg.prefer_single_face and n > 1:
        penalty *= 0.92 if n == 2 else 0.84 if n == 3 else 0.76

    terms = {"face_sharpness": fsharp, "occlusion": occ_term, "face_frontal": frontal,
             "eyes": eyes_term, "smile": smile_term, "face_size": face_size,
             "composition": comp, "exposure": exposure}
    weights = cfg.weights
    total_w = sum(weights.get(k, 0.0) for k in terms) or 1.0
    graded = sum(weights.get(k, 0.0) * v for k, v in terms.items()) / total_w
    graded = float(max(0.0, min(1.0, graded * penalty)))

    zero = ""
    # 1) 大脸按"原尺寸锐度"判：缩到 128 会把大脸的失焦一起缩没，不能只靠 lapvar@128
    #    （脸小于 64px 时 q 噪声太大，交给下面的老判据）
    if face_px >= cfg.face_q_min_px and face_q < cfg.face_q_reject:
        zero = "face_blur"
    elif face_lap < cfg.face_blur_reject:
        zero = "face_blur"
    elif p_occ is not None and p_occ >= cfg.occlusion_reject:
        zero = "occluded"
    elif blink is not None and blink >= cfg.eyes_closed_reject and frontal >= 0.35:
        zero = "eyes_closed"

    detail["penalty"] = round(penalty, 3)
    detail["tiny_face"] = round(tiny, 2)
    detail["graded"] = round(graded, 4)
    if zero:
        detail.update({"reject": zero, "score": 0.0})
        return {"valid": True, "reason": "", "score": 0.0, "detail": detail}
    detail["score"] = round(graded, 4)
    return {"valid": True, "reason": "", "score": graded, "detail": detail}
