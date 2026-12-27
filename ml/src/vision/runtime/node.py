"""Узел ML вместе с BE и фронтом: камеры из BE, видео с медиасервера, события в MQTT.

    python scripts/run_node.py            # настройки — app.yaml (backend, mqtt), cameras.yaml, ml/.env

Опрос GET /api/v1/ml/cameras-zones раз в backend.poll_s (30 с, как договорено с BE):
- включили / выключили / добавили камеру -> конвейер собирается заново (модели — те же,
  уже загруженные; run_id новый, BE это понимает);
- поменяли только зоны -> правила получают новые зоны на ходу, без перезапуска видео;
- выключили модель на камере в интерфейсе (vision/live) -> правило перестаёт работать со следующего кадра;
- BE недоступен -> работаем со старым списком камер и пробуем снова.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from vision.runtime.bus import FrameBus
from vision.runtime.pipeline import Pipeline
from vision.sources.registry import BackendRegistry, RegistryError, Snapshot, cameras_from

log = logging.getLogger("node")


class SnapshotPoller:
    """Фоновый опрос BE: конвейер не ждёт сеть. take() — новый список, если он изменился."""

    def __init__(self, registry: BackendRegistry, poll_s: float, first: Snapshot):
        self.registry, self.poll_s = registry, poll_s
        self._last = first
        self._fresh: Snapshot | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ok = True
        self._thread = threading.Thread(target=self._run, name="registry", daemon=True)

    def start(self) -> "SnapshotPoller":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self.registry.timeout_s + 1)

    def take(self) -> Snapshot | None:
        with self._lock:
            snap, self._fresh = self._fresh, None
        return snap

    def _run(self) -> None:
        while not self._stop.wait(self.poll_s):
            try:
                snap = self.registry.fetch()
            except RegistryError as e:
                if self._ok:
                    log.warning("BE: %s — работаем со старым списком камер", e)
                self._ok = False
                continue
            if not self._ok:
                log.info("BE снова отвечает")
            self._ok = True
            if snap != self._last:
                self._last = snap
                with self._lock:
                    self._fresh = snap


class Node:
    def __init__(self, app: dict, root: Path, registry: BackendRegistry, rules: dict, *,
                 media_url: str, process_fps: float = 8, poll_s: float = 30.0,
                 faces: bool = True, mqtt: bool = True, on_event=None, on_participant=None, live=None,
                 feedback=None, extra_rules: dict | None = None, own_rules: dict | None = None):
        self.own_rules = own_rules or {}            # {код камеры: правила только для неё} — демо-камера кражи
        self.extra_rules = extra_rules or {}        # {код камеры: добавка к правилам} — коридоры
        self.feedback = feedback                    # vision.feedback.service.Feedback: обучение на решениях оператора
        self.live = live                            # vision.live.hub.LiveHub: рамки для интерфейса и выключатели моделей
        self.app, self.root, self.registry, self.rules = app, root, registry, rules
        self.media_url, self.process_fps, self.poll_s = media_url, process_fps, poll_s
        self.faces, self.mqtt = faces, mqtt
        self.on_event, self.on_participant = on_event, on_participant

    def _fetch(self, stop: threading.Event) -> Snapshot | None:
        """Список камер; пока BE недоступен — повторы с паузой 1, 2, 4 … 30 с."""
        backoff = 1.0
        while not stop.is_set():
            try:
                return self.registry.fetch()
            except RegistryError as e:
                log.warning("BE: %s; повтор через %.0f с", e, backoff)
                stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)
        return None

    def _apply_switches(self, pipeline: Pipeline, seen: int | None) -> int | None:
        """Выключатели моделей из интерфейса; seen — версия, которая уже применена."""
        if self.live is None or self.live.switches.version == seen:
            return seen
        version = self.live.switches.version        # до чтения: переключат между строками — применим ещё раз
        pipeline.set_off(self.live.switches.off())
        return version

    def run(self, stop: threading.Event) -> None:
        snap = self._fetch(stop)
        shared: Pipeline | None = None
        while snap is not None and not stop.is_set():
            if not snap.cameras:
                log.warning("в BE нет включённых камер — жду (добавь камеру в интерфейсе: Камеры)")
                stop.wait(self.poll_s)
                snap = self._fetch(stop)
                continue
            cams = cameras_from(snap, self.rules, self.media_url, self.process_fps, self.extra_rules, self.own_rules)
            log.info("камеры из BE: %s; правила %s", ", ".join(snap.cameras), sorted(self.rules))
            pipeline = Pipeline(self.app, cams, dict(snap.zones), self.root, faces=self.faces, mqtt=self.mqtt,
                                on_event=self.on_event, on_participant=self.on_participant, shared=shared,
                                feedback=self.feedback)
            switched = self._apply_switches(pipeline, None)
            if self.live is not None:
                self.live.set_cameras(pipeline.models(), pipeline.face_service)
            log.info("статус узла:\n%s", pipeline.status.describe())
            bus = FrameBus(pipeline.sources).start()
            poller = SnapshotPoller(self.registry, self.poll_s, snap).start()
            try:
                while not stop.is_set():
                    switched = self._apply_switches(pipeline, switched)
                    for out in pipeline.process(bus.next_batch(timeout=1.0)):
                        if self.live is not None:
                            self.live.on_frame(out)
                    new = poller.take()
                    if new is not None and new.cameras == snap.cameras:
                        pipeline.set_zones(new.zones)
                        log.info("зоны из BE обновлены: %d", len(new.zones))
                        snap = new
                    elif new is not None:
                        log.info("камеры в BE изменились: %s -> %s — пересобираю конвейер",
                                 ", ".join(snap.cameras) or "нет", ", ".join(new.cameras) or "нет")
                        snap = new
                        break
            finally:
                poller.stop()
                bus.stop()
                pipeline.close()
            pipeline.release()                      # новому конвейеру — только модели, кадры людей забываем сразу
            shared, pipeline, bus = pipeline, None, None
