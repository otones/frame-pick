from __future__ import annotations

import pytest

from app.config import Config


def test_weights_are_normalised():
    cfg = Config.from_dict({"scoring": {"weights": {"sharpness": 2, "exposure": 2}}})
    assert pytest.approx(sum(cfg.scoring.weights.values()), abs=1e-6) == 1.0
    assert cfg.scoring.weights["sharpness"] == 0.5


def test_invalid_fit_rejected():
    with pytest.raises(ValueError):
        Config.from_dict({"output": {"fit": "stretch"}})


def test_invalid_conflict_rejected():
    with pytest.raises(ValueError):
        Config.from_dict({"output": {"on_conflict": "rename"}})


def test_inner_clamped():
    assert Config.from_dict({"runtime": {"inner": 0}}).runtime.inner == 1
    assert Config.from_dict({"runtime": {"inner": 99}}).runtime.inner == 16


def test_overrides_types():
    cfg = Config.from_dict({})
    new = cfg.overrides(output__width="1280", output__height="720")
    assert new.output.width == 1280 and isinstance(new.output.width, int)
    assert new.output.height == 720
    assert cfg.output.width == 1920  # 原对象不被修改


def test_dotted_override_ignores_unknown():
    cfg = Config.from_dict({})
    new = cfg.overrides(output__nope=1, nope__x=2)
    assert new.output.width == cfg.output.width
