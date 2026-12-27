"""Версии слоя: u001, u002… Старые не удаляем — откат это одна строка. on — работает, shadow — только записывает своё мнение."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from vision.feedback.learner import Head

log = logging.getLogger("feedback")


class Versions:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._path = self.folder / "state.json"
        self._seen, self._state, self._heads = None, {}, {}

    def refresh(self) -> None:
        """state.json мог поменять человек (python -m vision.feedback)."""
        try:
            stamp = self._path.stat().st_mtime_ns
        except OSError:
            return
        if stamp != self._seen:
            try:
                self._state = json.loads(self._path.read_text(encoding="utf-8"))
                self._seen = stamp
            except (OSError, ValueError) as e:
                log.error("%s не читается (%s): остаёмся на прежних версиях", self._path, e)

    def name(self, incident_type: str, slot: str) -> str | None:
        return (self._state.get(incident_type) or {}).get(slot)

    def head(self, incident_type: str, slot: str) -> Head | None:
        v = self.name(incident_type, slot)
        return self.load(incident_type, v) if v else None

    def load(self, incident_type: str, version: str) -> Head | None:
        """Не читается — слоя нет, тревоги идут как без него."""
        key = (incident_type, version)
        if key not in self._heads:
            try:
                self._heads[key] = Head.load(self.folder / incident_type / f"{version}.npz")
            except (OSError, ValueError, KeyError) as e:
                log.error("слой %s %s не читается: %s", incident_type, version, e)
                self._heads[key] = None
        return self._heads[key]

    def add(self, incident_type: str, head: Head) -> str:
        """Новая версия — всегда в тень."""
        n = max((int(p.stem[1:]) for p in (self.folder / incident_type).glob("u[0-9]*.npz")), default=0) + 1
        head.version = f"u{n:03d}"
        head.meta["trained_at"] = time.time()
        head.save(self.folder / incident_type / f"{head.version}.npz")
        self.set(incident_type, "обучена", shadow=head.version, last=head.version)
        return head.version

    def set(self, incident_type: str, why: str, who: str = "узел", **slots) -> None:
        self.refresh()
        state = {**self._state, incident_type: {**(self._state.get(incident_type) or {}), **slots}}
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self._path)
        self._state, self._seen = state, self._path.stat().st_mtime_ns
        row = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "who": who, "type": incident_type, "why": why, **slots}
        with (self.folder / "journal.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.warning("слой %s: %s %s", incident_type, why, slots)
