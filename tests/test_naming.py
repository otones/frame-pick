from __future__ import annotations

from pathlib import Path

from app import naming
from app.naming import NameContext, build_context, render, resolve_path


def ctx() -> NameContext:
    return build_context(Path("/data/C09-翼下之愿-1-=虹色=サンシャイン-亦寒.mp4"), 1920, 1080)


def test_default_template_matches_existing_convention():
    assert render("{clip}-{index}.jpg", ctx(), 1, 0.8) == "C09-翼下之愿-1-=虹色=サンシャイン-亦寒-1.jpg"


def test_index_padding_and_score():
    assert render("{clip}_{index:02d}_s{score}.jpg", ctx(), 3, 0.812) == \
        "C09-翼下之愿-1-=虹色=サンシャイン-亦寒_03_s81.jpg"


def test_template_without_index_stays_verbatim():
    # 单视频只出一张，模板不写 {index} 就不该被追加序号
    assert render("{clip}.jpg", ctx(), 2, 0.5) == "C09-翼下之愿-1-=虹色=サンシャイン-亦寒.jpg"


def test_illegal_chars_sanitised():
    c = NameContext(clip='a/b:c*?"<>|d', event="e", date="", width=1, height=1)
    out = render("{clip}-{index}.jpg", c, 1, 0.2)
    assert "/" not in out and not any(ch in out for ch in '<>:"|?*')


def test_path_escape_blocked():
    c = ctx()
    name = render("../../etc/passwd", c, 1, 0.1)
    assert ".." not in name.split("/")


def test_event_and_date_tokens():
    c = build_context(Path("/data/20261114 一场不寒冷的雨/20261114_C18_x.mp4"), 100, 100)
    assert c.date == "20261114"
    assert "一场不寒冷的雨" in c.event


def test_conflict_suffix(tmp_path: Path):
    c = ctx()
    (tmp_path / "a.jpg").write_bytes(b"x")
    p = resolve_path(tmp_path, "", c, "a.jpg", "suffix")
    assert p.name == "a_1.jpg"
    assert resolve_path(tmp_path, "", c, "a.jpg", "overwrite").name == "a.jpg"
