"""设置页：后台预跑、首批时刻数、每处帧数。

两条硬要求：改完立刻落盘、下一个工单生效（不能影响正在跑的那一单）；值非法时不许
写进去，否则一个手滑的请求就能让所有后续工单跑错参数。
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Config
from app.settings import Settings
from app.web import create_app


def cfg(tmp: Path) -> Config:
    c = Config()
    c.app.settings_file = str(tmp / "settings.json")
    return c


def test_defaults_come_from_config(tmp_path):
    s = Settings(cfg(tmp_path))
    assert s.effective() == {"prefetch": True, "clusters": 15, "per_pick": 3}
    assert not Path(cfg(tmp_path).app.settings_file).exists()   # 没改过就不写文件


def test_update_persists_and_survives_restart(tmp_path):
    c = cfg(tmp_path)
    s = Settings(c)
    assert s.update({"prefetch": False, "clusters": 24}) == {
        "prefetch": False, "clusters": 24, "per_pick": 3}
    on_disk = json.loads(Path(c.app.settings_file).read_text(encoding="utf-8"))
    assert on_disk == {"prefetch": False, "clusters": 24}

    again = Settings(c)                                  # 进程重启后照样生效
    assert again.effective()["prefetch"] is False
    assert again.effective()["clusters"] == 24


def test_apply_returns_copy_and_keeps_base(tmp_path):
    c = cfg(tmp_path)
    s = Settings(c)
    s.update({"prefetch": False, "per_pick": 5})
    derived = s.apply(c)
    assert derived.sample.prefetch is False and derived.sample.refine_per_pick == 5
    assert c.sample.prefetch is True and c.sample.refine_per_pick == 3   # 基准配置不被改


def test_invalid_values_are_ignored(tmp_path):
    c = cfg(tmp_path)
    s = Settings(c)
    s.update({"clusters": 12, "per_pick": 99, "nonsense": 1})
    assert s.effective()["clusters"] == 15                # 不在候选集里的整数不生效
    assert s.effective()["per_pick"] == 3


def test_describe_lists_editable_options(tmp_path):
    body = Settings(cfg(tmp_path)).describe()
    assert body["values"]["clusters"] == 15
    assert body["options"]["clusters"] == [9, 15, 24]
    assert body["options"]["per_pick"] == [1, 3, 5]
    assert body["defaults"]["prefetch"] is True
    assert body["file"].endswith("settings.json")


def test_settings_api_roundtrip(tmp_path):
    app = create_app(cfg(tmp_path))
    client = TestClient(app)
    body = client.get("/api/settings").json()
    assert body["values"]["prefetch"] is True

    r = client.post("/api/settings", json={"clusters": 9, "prefetch": False})
    assert r.status_code == 200
    assert r.json()["values"] == {"prefetch": False, "clusters": 9, "per_pick": 3}

    # 只传一个字段：其它保持不变
    r = client.post("/api/settings", json={"per_pick": 1})
    assert r.json()["values"]["clusters"] == 9
    assert r.json()["values"]["per_pick"] == 1


def test_settings_api_rejects_bad_value_silently(tmp_path):
    client = TestClient(create_app(cfg(tmp_path)))
    r = client.post("/api/settings", json={"clusters": 7})
    assert r.status_code == 200
    assert r.json()["values"]["clusters"] == 15
