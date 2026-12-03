from __future__ import annotations

import cv2
import numpy as np

from app.config import ScoringCfg
from app.models import Face
from app.scoring import score_frame


def cfg(**kw) -> ScoringCfg:
    c = ScoringCfg()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


class StubOcc:
    """假遮挡模型：固定概率，避免测试依赖真实 ONNX。"""

    available = True

    def __init__(self, p: float = 0.02):
        self.p = p

    def prob(self, bgr, f):
        return self.p


class StubAttr:
    available = True

    def __init__(self, blink: float = 0.02, smile: float = 0.0):
        self.blink, self.smile = blink, smile

    def analyze(self, bgr, f):
        return {"blink": self.blink, "smile": self.smile}


class NoOcc:
    """模拟没有 onnxruntime / 权重缺失：返回 None，打分侧按"不惩罚"处理。"""

    available = False

    def prob(self, bgr, f):
        return None


class NoAttr:
    """模拟没装 mediapipe：让打分退回关键点几何。"""

    available = False

    def analyze(self, bgr, f):
        return None


def sharp_image(w=800, h=450, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    cv2.putText(img, "STAGE", (60, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8)
    return img


def textured_face(img: np.ndarray, f: Face) -> np.ndarray:
    """给"人脸"区域画点细节，否则 128px 裁片 lapvar 低会被判成糊。"""
    out = img.copy()
    x1, y1 = int(f.x), int(f.y)
    x2, y2 = int(f.x + f.w), int(f.y + f.h)
    cv2.rectangle(out, (x1, y1), (x2, y2), (220, 200, 190), -1)
    for i in range(6):
        cx = x1 + int(f.w * (0.2 + 0.12 * i))
        cv2.line(out, (cx, y1 + int(f.h * 0.2)), (cx + 12, y1 + int(f.h * 0.8)),
                 (30, 30, 30), 2)
    return out


def base_face(**kw) -> Face:
    d = dict(x=320, y=120, w=160, h=160, score=0.95,
             landmarks=[(370, 175), (430, 175), (400, 205), (370, 235), (430, 235)])
    d.update(kw)
    return Face(**d)


def run(img, face, occ=None, attr=None, **kw):
    return score_frame(img, [face], cfg(**kw),
                       occ=occ or StubOcc(), attr=attr or StubAttr())


def test_blurred_frame_is_rejected():
    img = sharp_image()
    blur = cv2.GaussianBlur(img, (41, 41), 0)
    r = score_frame(blur, [], cfg(), occ=StubOcc(), attr=StubAttr())
    assert not r["valid"] and r["reason"] == "blur"


def test_dark_frame_is_rejected():
    dark = (sharp_image().astype(np.float32) * 0.03).astype(np.uint8)
    r = score_frame(dark, [], cfg(), occ=StubOcc(), attr=StubAttr())
    assert not r["valid"] and r["reason"] in {"too_dark", "blur"}


def test_sharp_frame_outscores_blurred():
    img = sharp_image()
    ok = score_frame(img, [], cfg(), occ=StubOcc(), attr=StubAttr())
    soft = score_frame(cv2.GaussianBlur(img, (9, 9), 2), [], cfg(),
                       occ=StubOcc(), attr=StubAttr())
    assert ok["valid"] and ok["score"] > soft["score"]


def test_face_present_beats_no_face():
    img = sharp_image()
    face = base_face()
    with_face = run(textured_face(img, face), face)
    without = run(textured_face(img, face), face, min_face_ratio=0.5)
    assert with_face["score"] > without["score"]


def test_face_touching_edge_gets_penalty():
    img = sharp_image()
    inside = base_face()
    edge = base_face(x=0, y=0)
    a = run(textured_face(img, inside), inside)
    b = run(textured_face(img, edge), edge)
    assert a["detail"]["penalty"] > b["detail"]["penalty"]


def test_occluded_face_penalised():
    img = sharp_image()
    solo = run(textured_face(img, base_face()), base_face(), occ=StubOcc(0.10))
    pair = run(textured_face(img, base_face()), base_face(), occ=StubOcc(0.60))
    assert pair["score"] < solo["score"]


# ---------------- 五条标准 ----------------

def test_blurry_face_scores_zero():
    """标准 1：脸糊了 → 0 分，并给出 reject 原因。"""
    img = sharp_image()
    f = base_face()
    flat = cv2.rectangle(img.copy(), (int(f.x), int(f.y)),
                         (int(f.x + f.w), int(f.y + f.h)), (150, 150, 150), -1)
    r = run(flat, f)
    assert r["score"] == 0.0 and r["detail"]["reject"] == "face_blur"


def test_heavy_occlusion_scores_zero():
    """标准 2：遮挡概率过阈值 → 0 分。"""
    img = sharp_image()
    r = run(textured_face(img, base_face()), base_face(), occ=StubOcc(0.92))
    assert r["score"] == 0.0 and r["detail"]["reject"] == "occluded"


def test_more_occlusion_lower_score():
    """标准 2：遮挡越少越好（连续）。"""
    img = sharp_image()
    f = base_face()
    a = run(textured_face(img, f), f, occ=StubOcc(0.05))
    b = run(textured_face(img, f), f, occ=StubOcc(0.55))
    assert a["score"] > b["score"]


def test_occluded_frames_still_ordered_by_graded():
    """同一批全被判遮挡时，"遮挡越少越好"要靠在 detail["graded"] 上继续成立。

    不做这层：一支直播素材里握麦贴嘴的帧全 0 分，6 张候选彼此不可比，
    用户没法从被判 0 的堆里挑一张最不遮的。
    """
    img = sharp_image()
    f = base_face()
    light = run(textured_face(img, f), f, occ=StubOcc(0.86))
    heavy = run(textured_face(img, f), f, occ=StubOcc(0.99))
    assert light["score"] == 0.0 and heavy["score"] == 0.0
    assert light["detail"]["reject"] == heavy["detail"]["reject"] == "occluded"
    assert light["detail"]["graded"] > heavy["detail"]["graded"]


def test_select_puts_lighter_occlusion_first():
    """select() 的两级排序：0 分帧按 graded 排，不是按出现顺序。"""
    from app.dedup import select
    from app.models import Frame

    def frame(ts, p):
        r = run(textured_face(sharp_image(seed=int(ts)), base_face()),
                base_face(), occ=StubOcc(p))
        return Frame(path=f"f{ts}", ts=ts, width=800, height=450, dhash=int(ts * 97),
                     score=r["score"], detail=r["detail"])

    heavy = frame(1.0, 0.99)
    light = frame(5.0, 0.86)
    picked = select([heavy, light], 2, min_gap=0.1, threshold=1)
    assert [f.ts for f in picked] == [5.0, 1.0]


def test_profile_face_scores_lower_than_frontal():
    """标准 3：越正对越好。"""
    img = sharp_image()
    frontal = base_face()
    profile = base_face(x=280, w=120, h=170,
                        landmarks=[(315, 175), (335, 175), (352, 205), (316, 240), (338, 240)])
    a = run(textured_face(img, frontal), frontal)
    b = run(textured_face(img, profile), profile)
    assert a["detail"]["frontal"] > b["detail"]["frontal"]
    assert a["score"] > b["score"]


def test_closed_eyes_score_zero():
    """标准 4：闭眼 → 0 分。"""
    img = sharp_image()
    f = base_face()
    r = run(textured_face(img, f), f, attr=StubAttr(blink=0.72))
    assert r["score"] == 0.0 and r["detail"]["reject"] == "eyes_closed"


def test_smile_scores_higher():
    """标准 5：有笑容得分更高。"""
    img = sharp_image()
    f = base_face()
    neutral = run(textured_face(img, f), f, attr=StubAttr(blink=0.02, smile=0.02))
    smiling = run(textured_face(img, f), f, attr=StubAttr(blink=0.02, smile=0.62))
    assert smiling["detail"]["smile"] > neutral["detail"]["smile"]
    assert smiling["score"] > neutral["score"]


def test_expression_rewards_open_mouth_without_attrs():
    """没装 mediapipe 时，笑容退回关键点几何，仍能区分张嘴/面无表情。"""
    img = sharp_image()
    neutral = base_face(x=320, y=120, w=180, h=180,
                        landmarks=[(380, 180), (440, 180), (410, 215), (385, 245), (435, 245)])
    smiling = base_face(x=320, y=120, w=180, h=180,
                        landmarks=[(380, 180), (440, 180), (410, 215), (370, 238), (450, 238)])
    a = run(textured_face(img, neutral), neutral, attr=NoAttr())["detail"]["expression"]
    b = run(textured_face(img, smiling), smiling, attr=NoAttr())["detail"]["expression"]
    assert b > a


def test_missing_models_do_not_zero_everything():
    """模型缺失时不能把帧全判死：occlusion 项按不惩罚处理。"""
    img = sharp_image()
    f = base_face()
    r = score_frame(textured_face(img, f), [f], cfg(), occ=NoOcc(), attr=NoAttr())
    assert r["valid"] and r["score"] > 0 and r["detail"]["occ_p"] == -1.0


# ---------------- 大脸：按原尺寸锐度判（2026-12-02） ----------------

def photo_face(sigma: float = 0.0, w: int = 1600, h: int = 900) -> tuple[np.ndarray, Face]:
    """造一张"够真实"的大脸：低频肤色渐变 + 几个五官边缘，可按 sigma 整体失焦。

    合成都带有限带宽，sigma=1.5 时裁片 lapvar@128 仍有 880（老判据判"清晰"），
    而原尺寸锐度已经掉到 0.05 —— 正是线上 03:15.8 那张 83 分糊脸的形态。
    """
    f = base_face(x=600, y=180, w=420, h=500,
                  landmarks=[(700, 320), (820, 320), (760, 400), (700, 540), (820, 540)])
    yy, xx = np.mgrid[0:h, 0:w]
    skin = 170 + 25 * np.sin(xx / 90.0) * np.cos(yy / 120.0)
    img = np.dstack([skin, skin * 0.92, skin * 0.88]).astype(np.uint8)
    cv2.ellipse(img, (760, 330), (70, 40), 0, 0, 360, (210, 210, 215), -1)
    cv2.circle(img, (705, 350), 18, (40, 45, 50), -1)
    cv2.circle(img, (815, 350), 18, (40, 45, 50), -1)
    cv2.ellipse(img, (760, 470), (60, 28), 0, 0, 360, (120, 60, 70), -1)
    if sigma:
        x1, y1, x2, y2 = int(f.x), int(f.y), int(f.x + f.w), int(f.y + f.h)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (0, 0), sigma)
    return img, f


def test_soft_large_face_is_rejected_by_absolute_sharpness():
    """标准 1：大脸失焦 → 0 分。

    只缩到 128 判不出这种糊：模糊半径跟着降采样一起缩小，lapvar@128 还会很高
    （线上那张 887，判据阈值只有 120）。这里先断言老判据确实放行，再断言
    原尺寸锐度把它拦下 —— 否则这条测试等于没测。
    """
    img, f = photo_face(sigma=1.5)
    r = run(img, f)
    d = r["detail"]
    assert d["face_lapvar"] > cfg().face_blur_reject        # 老判据看不出来
    assert d["face_q"] < cfg().face_q_reject
    assert r["score"] == 0.0 and d["reject"] == "face_blur"


def test_sharp_large_face_passes_and_keeps_detail():
    img, f = photo_face(sigma=0.0)
    r = run(img, f)
    assert r["score"] > 0 and r["detail"].get("reject") is None
    assert r["detail"]["face_q"] > cfg().face_q_reject
    assert r["detail"]["face_px"] == 420


def test_small_face_still_uses_128_lapvar():
    """小脸（< face_q_min_px）q 噪声大，仍走老判据：糊成一坨就 0 分。"""
    img = sharp_image()
    f = base_face(x=400, y=200, w=40, h=40,
                  landmarks=[(410, 215), (430, 215), (420, 225), (410, 235), (430, 235)])
    flat = cv2.rectangle(img.copy(), (int(f.x), int(f.y)),
                         (int(f.x + f.w), int(f.y + f.h)), (150, 150, 150), -1)
    r = run(flat, f)
    assert r["detail"]["face_px"] < cfg().face_q_min_px
    assert r["score"] == 0.0 and r["detail"]["reject"] == "face_blur"


def test_sharpness_term_follows_face_q():
    """清晰度项用 q 而不是 lapvar@128：同一张脸越糊得分越低。"""
    sharp, f = photo_face(sigma=0.0)
    soft, _ = photo_face(sigma=0.8)
    a, b = run(sharp, f), run(soft, f)
    assert a["detail"]["face_sharpness"] > b["detail"]["face_sharpness"]


# ---------------- 主脸太小 = 等于没人（2026-12-02） ----------------

def tiny_face_image(side: int = 88, w: int = 1600, h: int = 2400, cx: int = 800, cy: int = 700):
    """造一张竖版舞台图，上面只挂一个 `side` 见方的小脸。

    线上那张 0.735 的帧就是这个形态：脸宽 64px、面积占画面 0.11%，其余全是空舞台。
    """
    rng = np.random.default_rng(7)
    img = rng.integers(50, 110, (h, w, 3), dtype=np.uint8)
    f = base_face(x=cx - side // 2, y=cy - side // 2, w=side, h=side,
                  landmarks=[(cx - side // 4, cy - side // 6), (cx + side // 4, cy - side // 6),
                             (cx, cy), (cx - side // 4, cy + side // 3),
                             (cx + side // 4, cy + side // 3)])
    return textured_face(img, f), f


def test_tiny_face_is_heavily_discounted():
    """标准外的前提：人脸几乎看不见时，不能靠"正对 + 不遮挡"凑出高分。

    脸 80px / 画面 1600×2400 → face_ratio≈0.0017，折扣 0.35，总分必须掉到 0.4 以下。
    """
    img, f = tiny_face_image(side=80)
    r = run(img, f)
    assert r["detail"]["face_ratio"] < cfg().min_face_ratio
    assert r["detail"]["tiny_face"] == 0.35
    assert r["score"] < 0.40


def test_small_but_usable_face_not_discounted():
    """0.004~0.01 是正常全身构图（人站远处但看得清），不能被"小脸"规则误伤。"""
    img, f = tiny_face_image(side=170)
    r = run(img, f)
    assert 0.004 <= r["detail"]["face_ratio"] < 0.01
    assert r["detail"]["tiny_face"] == 0.0


def test_bigger_face_wins_over_centered_small_face():
    """多脸时选主脸：大脸优先，别让"居中 + 高置信度"的小脸抢到主脸位。

    线上 c01 那种"主角在边上、背景路人居中"的帧就是被开方后的面积差距骗了。
    """
    img, small = tiny_face_image(side=90, cx=800, cy=700)
    big = base_face(x=1150, y=900, w=300, h=340,
                    landmarks=[(1210, 1010), (1390, 1010), (1300, 1090),
                               (1210, 1180), (1390, 1180)])
    img = textured_face(img, big)
    r = score_frame(img, [small, big], cfg(), occ=StubOcc(), attr=StubAttr())
    assert r["detail"]["face_px"] == 300
    assert r["detail"]["tiny_face"] == 0.0
