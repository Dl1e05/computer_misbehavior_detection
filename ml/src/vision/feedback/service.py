"""Обучение на решениях оператора внутри узла.

Поток конвейера: check(тревога) -> отправлять ли; record(тревога) -> в очередь. Всё остальное (база, сеть, обучение) — в своём
потоке. Любая ошибка здесь — тревога уходит как обычно.

Слой никогда не создаёт тревог и придерживает их только в режиме on:
- каждая control_every-я придержанная всё равно уходит — иначе не узнать, что слой ошибается;
- оператор подтвердил тревогу, которую слой считал ложной, — слой выключается сам;
- упавший, который не встал за held_max_s, — тревога уходит в любом случае (rules/fall_model.py, Detection.force);
- у драки придерживается только подтверждение: подозрение в ленте остаётся, через секунду группа проверяется снова.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vision.feedback.clips import ClipRecorder
from vision.feedback.labels import SourceError
from vision.feedback.learner import checks, train
from vision.feedback.store import Store
from vision.feedback.versions import Versions

log = logging.getLogger("feedback")


@dataclass(frozen=True)
class Verdict:
    send: bool = True
    on_version: str | None = None
    on_hold: bool | None = None
    shadow_version: str | None = None
    shadow_hold: bool | None = None


def load_ref(folder: Path, incident_type: str, space: str) -> np.ndarray | None:
    """Эталон настоящих случаев; от другой модели признаков — не подходит."""
    path = Path(folder) / f"ref_{incident_type}.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return z["x"].astype(np.float32) if str(z["space"]) == space else None


def shadow_stats(rows: list[dict], version: str | None) -> dict:
    """Что версия думала о тревогах, которые оператор разобрал после её обучения."""
    seen = [r for r in rows if version and r["real"] is not None and r["shadow_version"] == version and r["shadow_hold"] is not None]
    return {"n": len(seen), "false": sum(not r["real"] for r in seen),
            "false_held": sum(bool(r["shadow_hold"]) and not r["real"] for r in seen),
            "real_held": sum(bool(r["shadow_hold"]) and bool(r["real"]) for r in seen)}


def retrain(store: Store, versions: Versions, incident_type: str, ref_dir: Path) -> tuple[str | None, dict]:
    space, x, real, groups = store.training(incident_type)
    if space is None or not len(x):
        return None, {"false": 0, "real": 0, "why": "нет тревог с решением"}
    head, rep = train(x, real, groups, load_ref(ref_dir, incident_type, space), space)
    return (versions.add(incident_type, head) if head else None), rep


class Feedback:
    def __init__(self, cfg: dict, root: Path, source=None):
        self.cfg, self.source = cfg, source
        self.types = set(cfg.get("learn", ["fall"]))
        self.poll_s, self.min_new = float(cfg.get("poll_s", 60)), int(cfg.get("min_new", 20))
        self.control = max(1, int(cfg.get("control_every", 5)))
        self.keep_s = float(cfg.get("keep_days", 180)) * 86400
        self.ref_dir = Path(root) / cfg.get("reference", "weights/feedback")
        folder = Path(root) / cfg.get("storage", "data/feedback")
        self.store, self.versions = Store(folder / "feedback.sqlite"), Versions(folder)
        self.versions.refresh()
        clips = cfg.get("clips") or {}                                     # видео — только включено явно и камера названа
        self.clips = ClipRecorder(clips, folder / "clips") if clips.get("enabled") and clips.get("cameras") else None
        self._held = Counter()
        self._times: OrderedDict[str, float] = OrderedDict()                # эпизод драки -> время подозрения
        self._control: OrderedDict[str, bool] = OrderedDict()              # эпизод -> контрольный ли
        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------- поток конвейера ----------

    def check(self, d) -> Verdict:
        if d.event_type == "suspicion" or d.learn is None or d.incident_type not in self.types:
            return Verdict()
        try:
            got = {}
            for slot in ("on", "shadow"):
                h = self.versions.head(d.incident_type, slot)
                if h is not None and h.space == d.learn.space:             # модель сменили — старый слой не для неё
                    got[slot] = h.version, bool(h.p(d.learn.x)[0] < h.thr)
            on, shadow = got.get("on", (None, None)), got.get("shadow", (None, None))
            send = True
            if on[1] and not d.force:
                send = self._is_control(d)
            return Verdict(send, *on, *shadow)
        except Exception:
            log.exception("слой не сработал — тревога уходит как обычно")
            return Verdict()

    def _is_control(self, d) -> bool:
        """Каждая control_every-я придержанная. Драку проверяют раз в секунду — решаем один раз на эпизод."""
        if d.episode_id in self._control:
            return self._control[d.episode_id]
        self._held[d.incident_type] += 1
        send = self._held[d.incident_type] % self.control == 0
        if d.episode_id is not None:
            self._control[d.episode_id] = send
            while len(self._control) > 500:
                self._control.popitem(last=False)
        return send

    def record(self, d, event_id: str | None, v: Verdict, model_version: str = "") -> None:
        t = d.occurred_at.timestamp()
        if d.event_type == "suspicion":
            self._times[d.episode_id] = t
            while len(self._times) > 500:
                self._times.popitem(last=False)
            return
        first = self._times.get(d.episode_id)
        k = d.learn
        s = {"id": event_id or f"held:{d.episode_id or uuid.uuid4()}", "incident_type": d.incident_type, "camera_id": d.camera_id,
             "occurred_at": t, "times": [t] if first is None else [first, t], "episode_id": d.episode_id,
             "model_version": model_version, "confidence": d.confidence, "sent": int(event_id is not None),
             "space": k.space if k else None, "x": k.x if k else None, "raw": k.raw if k else None,
             "on_version": v.on_version, "on_hold": v.on_hold, "shadow_version": v.shadow_version, "shadow_hold": v.shadow_hold}
        try:
            self._queue.put_nowait(s)
        except queue.Full:
            log.error("очередь обучения полна — тревога в обучение не попадёт")
            return
        if self.clips is not None and event_id is not None:                # придержанную оператор не видел — метки не будет
            self.clips.alarm({k: s[k] for k in ("id", "incident_type", "camera_id", "occurred_at", "confidence", "model_version")})

    # ---------- свой поток ----------

    def start(self) -> "Feedback":
        if self.clips is not None:
            log.warning("ролики тревог пишутся с камер: %s", ", ".join(sorted(self.clips.cameras)))
            self.clips.start()
        self._thread = threading.Thread(target=self._run, name="feedback", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
        self.drain()
        if self.clips is not None:
            self.clips.stop()
            self.clips.write()

    def _run(self) -> None:
        due = 0.0
        while not self._stop.is_set():
            try:
                self.drain(timeout=1.0)
                if self.clips is not None:
                    self.clips.write()
                if time.monotonic() >= due:
                    due = time.monotonic() + self.poll_s
                    self.poll()
            except SourceError as e:
                log.warning("решения оператора: %s; повтор через %.0f с", e, self.poll_s)
            except Exception:
                log.exception("обучение на решениях: ошибка, тревоги не затронуты")
                self._stop.wait(5)

    def drain(self, timeout: float = 0.0) -> None:
        try:
            while True:
                self.store.add(self._queue.get(timeout=timeout) if timeout else self._queue.get_nowait())
                timeout = 0.0
        except queue.Empty:
            pass

    def poll(self) -> None:
        self.versions.refresh()
        self.store.forget(time.time() - self.keep_s)
        since = self.store.oldest_open()
        if self.source is not None and since is not None:
            n = self.store.label(self.source.fetch(since - 60), time.time())
            if n:
                log.info("решений оператора получено: %d", n)
        if self.clips is not None:
            self.clips.clean(self.store.rows(), time.time())
        for kind in sorted(self.types):
            rows = self.store.rows(kind)
            self._watch(kind, rows)
            if self._due(kind, rows):
                version, rep = retrain(self.store, self.versions, kind, self.ref_dir)
                log.info("обучение %s: %s %s", kind, version or "не вышло", rep)
            elif self.cfg.get("auto_enable", False):
                self._promote(kind, rows)

    def _due(self, kind: str, rows: list[dict]) -> bool:
        """Новая версия — когда после прошлой набралось min_new решений."""
        space = next((r["space"] for r in reversed(rows) if r["space"]), None)
        h = self.versions.head(kind, "last")
        since = h.meta["trained_at"] if h is not None and h.space == space else 0.0
        return sum(r["real"] is not None and r["space"] == space and r["decided_at"] > since for r in rows) >= self.min_new

    def _watch(self, kind: str, rows: list[dict]) -> None:
        on = self.versions.name(kind, "on")
        wrong = [r for r in rows if on and r["on_version"] == on and r["on_hold"] and r["real"]]
        if wrong:
            self.versions.set(kind, f"выключен сам: оператор подтвердил тревогу {wrong[-1]['id']}, а {on} считал её ложной", on=None)

    def _promote(self, kind: str, rows: list[dict]) -> None:
        h = self.versions.head(kind, "shadow")
        if h is not None and all(ok for ok, _ in checks(h.meta, shadow_stats(rows, h.version), self.cfg.get("limits"))):
            self.versions.set(kind, "включена сама: все проверки пройдены", on=h.version, shadow=None)
