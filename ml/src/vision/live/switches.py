"""Выключатели моделей: какая модель на какой камере сейчас не работает.

Храним только выключенное: новая камера и новая модель включены сами. Файл переживает перезапуск узла;
кто и когда переключал — в журнале (JSON-строки). Не читается файл — всё включено: лишняя тревога
лучше, чем камера, которая молчит из-за битого файла.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("live")


class ModelSwitches:
    def __init__(self, path: Path, journal: Path | None = None):
        self.path, self.journal = Path(path), Path(journal) if journal else None
        self.version = 0
        self._lock = threading.Lock()
        self._off = self._load()

    def _load(self) -> dict[str, set[str]]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {str(c): {str(m) for m in models} for c, models in data["off"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.error("%s не читается (%s): все модели включены", self.path, e)
            return {}

    def off(self) -> dict[str, frozenset[str]]:
        with self._lock:
            return {c: frozenset(m) for c, m in self._off.items() if m}

    def set(self, camera_id: str, model: str, on: bool, who: str) -> bool:
        """True — состояние изменилось. Сначала файл, потом память: не записалось — не переключилось (OSError)."""
        with self._lock:
            new = {c: set(m) for c, m in self._off.items()}
            models = new.setdefault(camera_id, set())
            if on == (model not in models):
                return False
            models.symmetric_difference_update({model})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"off": {c: sorted(m) for c, m in sorted(new.items()) if m}},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)
            self._off = new
            self.version += 1
        self.note(who, camera_id, model=model, on=on)
        return True

    def note(self, who: str, camera_id: str, **what) -> None:
        """Строка журнала. Не записалась — только предупреждение."""
        log.info("%s, камера %s: %s", who, camera_id, what)
        if self.journal is None:
            return
        row = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "who": who, "camera": camera_id, **what}
        try:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as e:
            log.warning("журнал переключений не записан: %s", e)
