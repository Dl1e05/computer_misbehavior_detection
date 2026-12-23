"""LiveHub: конвейер кладёт последний кадр камеры, зрители забирают. Медленный зритель пропускает кадры, узел не ждёт.

Пока камеру никто не смотрит, ничего не считается. Имена (names) — отдельная демонстрация, по умолчанию её нет:
работает, только пока открыт хотя бы один эфир с включёнными именами, и всё забывает, когда он закрыт.
"""
from __future__ import annotations

import logging
import threading
from collections import Counter

from vision.live.switches import ModelSwitches
from vision.live.view import FrameView, title

log = logging.getLogger("live")
NAMES_OFF = "Имена в эфире выключены в настройках узла"


class LiveHub:
    def __init__(self, switches: ModelSwitches, names=None, names_reason: str = NAMES_OFF):
        self.switches, self.names, self.names_reason = switches, names, names_reason
        self._cond = threading.Condition()
        self._frames: dict[str, tuple[int, dict]] = {}
        self._models: dict[str, list[tuple[str, str | None]]] = {}      # камера -> [(модель, почему недоступна)]
        self._viewers, self._name_viewers = Counter(), Counter()
        self._named: set[str] = set()                                   # камеры, где имена сейчас считаются
        self._view, self._state_seq, self._failed = FrameView(), 0, False
        self.closed = False

    # ---------- поток конвейера ----------

    def set_cameras(self, models: dict[str, list[tuple[str, str | None]]], face_service=None) -> None:
        """Собран новый конвейер: какие у камер модели."""
        if self.names is not None:
            self.names.face_service = face_service
        with self._cond:
            self._models = dict(models)
            self._frames.clear()
            self._bump()

    def on_frame(self, out) -> None:
        """Ошибка показа не должна останавливать тревоги."""
        cid = out.frame.camera_id
        with self._cond:
            watched, named = self._viewers[cid] > 0, self._name_viewers[cid] > 0
        try:
            if self.names is not None:
                if named:
                    self._named.add(cid)
                    self.names.on_frame(out)
                elif cid in self._named:                 # последний зритель выключил имена — забыть сразу
                    self._named.discard(cid)
                    self.names.forget(cid)
            if not watched:
                return
            msg = self._view.build(out)
        except Exception:
            if not self._failed:
                log.exception("эфир камеры %s: кадр не показан (дальше такие ошибки не пишем)", cid)
            self._failed = True
            return
        with self._cond:
            self._frames[cid] = (self._frames.get(cid, (0, None))[0] + 1, msg)
            self._cond.notify_all()

    # ---------- потоки зрителей ----------

    def cameras(self) -> list[str]:
        with self._cond:
            return sorted(self._models)

    def models(self, cid: str) -> list[dict]:
        off = self.switches.off().get(cid, frozenset())
        with self._cond:
            rows = list(self._models.get(cid, ()))
        out = []
        for model, reason in rows:
            name, hint = title(model)
            out.append({"id": model, "title": name, "hint": hint, "on": model not in off,
                        "available": reason is None, "reason": reason})
        return out

    def names_state(self, cid: str) -> dict:
        reason = self.names_reason if self.names is None else self.names.problem(cid)
        return {"available": reason is None, "reason": reason}

    def switch(self, cid: str, model: str, on: bool, who: str) -> None:
        if self.switches.set(cid, model, on, who):
            with self._cond:
                self._bump()

    def watch(self, cid: str, names: bool) -> "Viewer":
        return Viewer(self, cid, names)

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()

    def _bump(self) -> None:
        self._state_seq += 1
        self._cond.notify_all()


class Viewer:
    """Один открытый эфир: with hub.watch(...) as v: v.next(2.0) -> сообщение или None (тишина)."""

    def __init__(self, hub: LiveHub, cid: str, names: bool):
        self.hub, self.cid, self.names = hub, cid, names and hub.names is not None
        self._seq, self._state = 0, 0

    def __enter__(self) -> "Viewer":
        with self.hub._cond:
            self.hub._viewers[self.cid] += 1
            self.hub._name_viewers[self.cid] += self.names
            self._seq = self.hub._frames.get(self.cid, (0, None))[0]      # старый кадр не показываем
        return self

    def __exit__(self, *exc) -> None:
        with self.hub._cond:
            self.hub._viewers[self.cid] -= 1
            self.hub._name_viewers[self.cid] -= self.names
            last = self.names and not self.hub._name_viewers[self.cid]
        if last:                                                          # и без новых кадров (камера офлайн)
            self.hub.names.forget(self.cid)

    def next(self, timeout: float) -> dict | None:
        hub = self.hub

        def fresh() -> bool:
            return (hub.closed or hub._state_seq != self._state
                    or hub._frames.get(self.cid, (self._seq, None))[0] != self._seq)

        with hub._cond:
            if not hub._cond.wait_for(fresh, timeout) or hub.closed:
                return None
            if hub._state_seq != self._state:
                self._state = hub._state_seq
                self._seq = 0 if self.cid not in hub._frames else self._seq
                frame = None
            else:
                self._seq, frame = hub._frames[self.cid]
        if frame is None:
            return {"t": "state"}
        if self.names:
            found = hub.names.found(self.cid)
            frame = {**frame, "people": [{**p, "name": found[p["id"]]} if p["id"] in found else p
                                         for p in frame["people"]]}
        return frame
