"""设置页的持久化：只暴露少数会在意、且能立刻生效的运行期开关。

为什么不直接改 config.yaml：部署时 `/config` 是只读挂载（`:ro`），而且改配置文件要重启
容器。这里在输出目录（可写卷）存一份 JSON 覆盖层，作业启动时取快照叠加到配置副本上，
改完下一个工单就生效——不动正在跑的那一单。
"""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
from pathlib import Path

from .config import Config

log = logging.getLogger("stagecover")

# 可写字段 -> (section, key, 类型, 允许值)
EDITABLE: dict[str, tuple[str, str, type, tuple]] = {
    "prefetch": ("sample", "prefetch", bool, ()),
    "clusters": ("sample", "seed_top", int, (9, 15, 24)),
    "per_pick": ("sample", "refine_per_pick", int, (1, 3, 5)),
}

LABELS = {
    "prefetch": "后台预跑下一批",
    "clusters": "首批最多看多少个时刻",
    "per_pick": "每个时刻取几帧",
}


class Settings:
    def __init__(self, cfg: Config):
        self.base = cfg
        self.path = (Path(cfg.app.settings_file) if cfg.app.settings_file
                     else Path(cfg.app.default_output) / ".sc-settings.json")
        self.lock = threading.RLock()       # update() 持锁期间还要读快照，必须可重入
        self._raw = self._read()

    # ------------------------------------------------------------------ io
    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {k: v for k, v in (data or {}).items() if k in EDITABLE}

    def _write(self, raw: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("设置写入失败（%s）：%r", self.path, exc)
            tmp.unlink(missing_ok=True)

    # --------------------------------------------------------------- query
    def snapshot(self) -> dict:
        with self.lock:
            return copy.deepcopy(self._raw)

    def effective(self) -> dict:
        """当前实际生效值（文件里没写就用配置默认值）。"""
        snap = self.snapshot()
        out = {}
        for name, (section, key, _typ, _opts) in EDITABLE.items():
            out[name] = snap.get(name, getattr(getattr(self.base, section), key))
        return out

    def describe(self) -> dict:
        return {
            "values": self.effective(),
            "defaults": {name: getattr(getattr(self.base, s), k)
                         for name, (s, k, _t, _o) in EDITABLE.items()},
            "options": {name: list(opts) for name, (_s, _k, _t, opts) in EDITABLE.items() if opts},
            "file": str(self.path),
        }

    # -------------------------------------------------------------- update
    def update(self, patch: dict) -> dict:
        clean: dict = {}
        for name, value in (patch or {}).items():
            spec = EDITABLE.get(name)
            if spec is None:
                continue
            _section, _key, typ, opts = spec
            if typ is bool:
                clean[name] = bool(value)
            elif typ is int:
                try:
                    val = int(value)
                except (TypeError, ValueError):
                    continue
                if opts and val not in opts:
                    continue
                clean[name] = val
            elif typ is str:
                val = str(value).strip().lower()
                if opts and val not in opts:
                    continue
                clean[name] = val
        if not clean:
            return self.effective()
        with self.lock:
            self._raw.update(clean)
            self._write(self._raw)
            return self.effective()

    def apply(self, cfg: Config | None = None) -> Config:
        """叠加到配置副本；作业启动时调用（避免改动跑着的那一单）。"""
        out = copy.deepcopy(cfg or self.base)
        for name, value in self.snapshot().items():
            section, key, _typ, _opts = EDITABLE[name]
            setattr(getattr(out, section), key, value)
        return out
