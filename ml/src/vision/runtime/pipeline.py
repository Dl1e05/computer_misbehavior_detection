"""Конвейер узла v1: Reader -> Inference (батч) -> Analytics (трекер + правила + лица) -> Publisher.

Один и тот же код для демо (scripts/run_tracking.py) и замеров (scripts/load_test.py).

    node = Pipeline(app_cfg, cams, zones, root)      # модели, трекеры, правила, лица, MQTT
    bus = FrameBus(node.sources).start()
    while not bus.done:
        for out in node.process(bus.next_batch()):    # out: tracks, poses, phases, events кадра
            ...
    node.close()

Замеры по стадиям копятся в node.metrics (мс на батч, задержка кадра от чтения до конца правил).
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from vision.analytics.tracker import CameraTracker
from vision.analytics.zones import zones_of
from vision.events.builder import ModelVersions, event_from_detection, new_run_id, participant_from
from vision.events.schema import is_agreed
from vision.events.outbox import Outbox
from vision.events.publisher import Publisher
from vision.face.participants import FACE_EVENTS, ParticipantCollector
from vision.inference.detector import PERSON, BatchDetector
from vision.inference.fast import FastYolo
from vision.inference.fire import FireDetector
from vision.inference.objects import ObjectDetector
from vision.inference.pose import PoseEstimator, attach_poses
from vision.rules import RULES, RuleContext, build_rules, required_inputs
from vision.runtime.status import NodeStatus
from vision.sources.video_source import Frame, VideoSource

log = logging.getLogger("pipeline")


@dataclass
class FrameOut:
    frame: Frame
    tracks: list
    poses: dict | None
    events: list                                   # контрактные Event этого кадра
    rules: list                                    # правила камеры (для отрисовки зон/фаз)
    objects: list = field(default_factory=list)    # треки предметов (если камере они нужны)
    fire: object = None                            # рамки огня; None — на этом кадре огонь не искали
    fire_names: dict | None = None

    @property
    def ctx_size(self) -> tuple[int, int]:
        h, w = self.frame.image.shape[:2]
        return w, h


METRICS_KEEP = 100_000                             # последних замеров: узел работает сутками, память не должна расти


def _recent():
    return field(default_factory=lambda: deque(maxlen=METRICS_KEEP))


@dataclass
class Metrics:
    """Сырые замеры (последние METRICS_KEEP); агрегирует load_test.py."""
    batch_size: deque[int] = _recent()
    det_ms: deque[float] = _recent()
    pose_ms: deque[float] = _recent()
    fire_ms: deque[float] = _recent()
    object_ms: deque[float] = _recent()
    analytics_ms: deque[float] = _recent()                      # трекеры + правила + кропы, весь батч
    latency_ms: deque[tuple[float, float]] = _recent()          # (момент, задержка кадра)
    frames: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    events: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    held: dict[str, int] = field(default_factory=lambda: defaultdict(int))         # придержал слой обучения
    participants: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    local_only: dict[str, int] = field(default_factory=lambda: defaultdict(int))   # не отправлено: тип не согласован

    def reset(self) -> None:
        self.__init__()


class Pipeline:
    feedback = None                                # vision.feedback.service.Feedback: обучение на решениях оператора
    _off: dict = {}                                # камера -> модели (incident_type), выключенные в интерфейсе

    def __init__(self, app: dict, cams: list[dict], zones: dict, root: Path, *, fast: bool = False,
                 fps: float | None = None, faces: bool = True, mqtt: bool = True,
                 on_event=None, on_participant=None, shared: "Pipeline | None" = None, feedback=None):
        """app — app.yaml; cams — камеры (как в cameras.yaml); fast — файлы без ожидания и без loop.

        shared — взять уже загруженные модели у другого Pipeline (оценка пачками роликов).
        """
        self.app, self.cams, self.root = app, cams, root
        self.on_event, self.on_participant, self.feedback = on_event, on_participant, feedback
        self.status = NodeStatus(node_id=app.get("node", {}).get("node_id", "ml-node-1"))
        self.metrics = Metrics()
        self.sources, self.trackers, self.rules = [], {}, {}

        for cam in cams:
            cid = cam["id"]
            cam_fps = fps or cam.get("process_fps", 8)
            src = str(cam["source"])
            if not src.startswith(("rtsp", "http")) and not Path(src).is_absolute():
                src = str(root / src)
            self.sources.append(VideoSource(cid, src, process_fps=cam_fps,
                                            realtime=not fast and cam.get("realtime", True),
                                            loop=cam.get("loop", False) and not fast,
                                            on_status=self.status.set_camera,
                                            crop=cam.get("crop"), hold_last_s=cam.get("hold_last_s", 0.0)))
            self.status.set_camera(cid, "offline")
            self.trackers[cid] = CameraTracker.from_config(cid, cam_fps, app["tracker"])
            self.rules[cid] = build_rules(cid, cam.get("rules"), zones)
            for r in self.rules[cid]:
                self.status.set_rule(cid, r.incident_type, "on")
            log.info("camera %s: правила %s", cid, [type(r).__name__ for r in self.rules[cid]])

        self._init_models(shared)
        self._init_objects(shared)
        self._init_faces(faces, shared, threaded=not fast)
        self._init_publisher(mqtt)
        self._sessions: dict[str, int] = {}

    # ---------- сборка ----------

    def _weights(self, cfg: dict) -> dict:
        cfg = dict(cfg)
        cfg["weights"] = str(self.root / cfg["weights"])
        return cfg

    def _init_models(self, shared: "Pipeline | None" = None) -> None:
        n = len(self.cams)
        if shared is not None:
            self.detector = shared.detector
        else:
            self.detector = BatchDetector.from_config(self._weights(self.app["detector"]))
            self.detector.warmup(n)

        # огонь: только камеры с правилом fire; нет весов — правило выключено, узел работает
        self.fire_cams = {c for c, rs in self.rules.items() if "fire" in required_inputs(rs)}
        self.fire_model, self.fire_period = None, 1.0
        self._last_fire: dict[str, object] = {}
        if self.fire_cams:
            cfg = self._weights(self.app["fire"])
            self.fire_period = 1.0 / float(cfg.pop("run_hz", 3))
            if shared is not None and shared.fire_model is not None:
                self.fire_model = shared.fire_model
            else:
                self.fire_model = FireDetector.from_config(cfg)
                if self.fire_model.available:
                    self.fire_model.warmup(len(self.fire_cams))
            if not self.fire_model.available:
                for c in self.fire_cams:
                    self.rules[c] = [r for r in self.rules[c] if "fire" not in r.requires]
                    self.status.set_rule(c, "fire", f"off: {self.fire_model.reason}")
                log.warning("правило fire выключено на %s: %s", sorted(self.fire_cams), self.fire_model.reason)
                self.fire_cams = set()

        # поза: только камеры, где правилам нужны скелеты
        self.pose_cams = {c for c, rs in self.rules.items() if "poses" in required_inputs(rs)}
        self.pose_model, self.match_iou = None, 0.5
        if self.pose_cams:
            cfg = self._weights(self.app["pose"])
            cfg.pop("mode", None)
            self.match_iou = cfg.pop("match_iou", 0.5)
            if shared is not None and shared.pose_model is not None:
                self.pose_model = shared.pose_model
            else:
                self.pose_model = PoseEstimator.from_config(cfg)
                self.pose_model.warmup(len(self.pose_cams))

    def _init_objects(self, shared: "Pipeline | None" = None) -> None:
        """Предметы (рюкзак, сумка...) — только для камер, где правилам нужны objects.

        objects.weights задан — свой детектор run_hz раз в секунду (OBJECTS_V1.md), на остальных кадрах ctx.objects = None;
        не задан — классы COCO ищет общий детектор людей на каждом кадре, как раньше.
        """
        cfg = dict(self.app.get("objects", {}))
        self.object_model, self.object_period = None, 0.0
        self._last_objects: dict[str, object] = {}
        if cfg.get("weights"):
            self._init_object_model(cfg, shared)
            return
        self.object_names = {int(k): v for k, v in (cfg.get("classes") or
                                                    {24: "backpack", 26: "handbag", 28: "suitcase", 63: "laptop"}).items()}
        self.object_cams = {c for c, rs in self.rules.items() if "objects" in required_inputs(rs)}
        self.det_classes = (PERSON,) + (tuple(sorted(self.object_names)) if self.object_cams else ())
        tcfg = {**self.app["tracker"], **(cfg.get("tracker") or {})}
        fps = {cam["id"]: cam.get("process_fps", 8) for cam in self.cams}
        self.object_trackers = {c: CameraTracker.from_config(c, fps[c], tcfg) for c in self.object_cams}
        if self.object_cams:
            log.info("предметы %s для камер: %s", sorted(self.object_names.values()), sorted(self.object_cams))

    def _init_object_model(self, cfg: dict, shared: "Pipeline | None") -> None:
        self.det_classes, self.object_names, self.object_trackers = (PERSON,), dict(ObjectDetector.names), {}
        self.object_cams = {c for c, rs in self.rules.items() if "objects" in required_inputs(rs)}
        if not self.object_cams:
            return
        cfg = self._weights(cfg)
        hz, tcfg = float(cfg.pop("run_hz", 2)), {**self.app["tracker"], **(cfg.pop("tracker", None) or {})}
        cfg.pop("classes", None)
        ready = getattr(shared, "object_model", None)
        self.object_model = ready or ObjectDetector.from_config(cfg)
        if not self.object_model.available:
            for c in self.object_cams:
                for r in self.rules[c]:
                    if "objects" in r.requires:
                        self.status.set_rule(c, r.incident_type, f"off: {self.object_model.reason}")
                self.rules[c] = [r for r in self.rules[c] if "objects" not in r.requires]
            log.warning("правила предметов выключены на %s: %s", sorted(self.object_cams), self.object_model.reason)
            self.object_cams, self.object_model = set(), None
            return
        if ready is None:
            self.object_model.warmup(len(self.object_cams))
        self.object_period = 1.0 / hz
        self.object_trackers = {c: CameraTracker.from_config(c, hz, tcfg) for c in self.object_cams}

    def _init_faces(self, enabled: bool, shared: "Pipeline | None" = None, threaded: bool = False) -> None:
        """threaded — лица ищет отдельный поток, один на все камеры: ~0.4 с на участника не задерживают кадры.
        При оценке по файлам (fast) потока нет: порядок участников должен повторяться от прогона к прогону."""
        from vision.face.face_service import FaceService
        from vision.face.storage import LocalSnapshotStorage
        from vision.face.track_buffer import TrackBuffer

        incidents = {inc for inc, _ in FACE_EVENTS}
        face_cams = {c for c, rs in self.rules.items() if any(r.incident_type in incidents for r in rs)}
        self.collectors: dict[str, ParticipantCollector] = {}
        self.face_pool: ThreadPoolExecutor | None = None
        self.face_service = getattr(shared, "face_service", None)      # модель лиц — одна на процесс
        if not face_cams:
            return
        if not enabled:
            for c in face_cams:
                self.status.set_rule(c, "faces", "off: выключено при запуске")
            return
        cfg = dict(self.app["face"])
        service = self.face_service = self.face_service or FaceService.from_config(cfg)
        storage = LocalSnapshotStorage(self.root / cfg.get("storage", "data/snapshots"))
        if threaded:
            self.face_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="faces")
        for c in face_cams:
            keep_s = float(cfg.get("buffer_s", 5))
            # пропавшего помним столько же: участником драки бывает и тот, кого закрыли (fight.partner_s)
            buf = TrackBuffer(keep_s=keep_s, every_n=int(cfg.get("every_n", 3)),
                              upper_frac=float(cfg.get("upper_frac", 0.5)), lost_s=keep_s)
            self.collectors[c] = ParticipantCollector(c, service, storage, buf, float(cfg.get("after_s", 2)),
                                                      pool=self.face_pool)
            self.status.set_rule(c, "faces", f"on ({service.model_version})")

    def _init_publisher(self, enabled: bool) -> None:
        self.run_id = new_run_id(self.status.node_id)
        self.versions = ModelVersions(self.app.get("versions", {}))
        cfg = dict(self.app.get("mqtt", {}))
        if cfg.get("dropped_log"):
            cfg["dropped_log"] = str(self.root / cfg["dropped_log"])
        self.send_proposed = bool(cfg.get("send_proposed", False))
        self.send_types = set(cfg.get("send_types") or ())             # новые типы, которые BE уже принимает
        self.publisher = None
        if enabled and cfg.get("enabled", True):
            outbox = Outbox(self.root / cfg.get("outbox", "data/outbox.sqlite"))
            self.publisher = Publisher.from_config({**cfg, **self.app.get("node", {})}, self.run_id, outbox,
                                                   status_fn=self.status.snapshot,
                                                   model_version=self.versions.node()).start()
            log.info("MQTT: %s:%s, node %s, run %s, в outbox с прошлых запусков: %d",
                     self.publisher.host, self.publisher.port, self.publisher.node_id, self.run_id, len(outbox))
        else:
            log.info("MQTT выключен — события только локально (run %s)", self.run_id)

    # ---------- работа ----------

    def process(self, batch: list[Frame]) -> list[FrameOut]:
        for cid, col in self.collectors.items():       # и без новых кадров: камера могла уйти в офлайн, а лицо уже готово
            self._emit_participants(cid, col.ready())
        if not batch:
            return []
        m = self.metrics
        m.batch_size.append(len(batch))
        t0 = time.perf_counter()
        dets = self.detector([f.image for f in batch], classes=self.det_classes)   # ОДИН прогон на все камеры
        m.det_ms.append((time.perf_counter() - t0) * 1000)

        need = [i for i, f in enumerate(batch) if f.camera_id in self.pose_cams and self._needs(f.camera_id, "poses")]
        pose_by_idx = {i: [] for i in need}
        if not any((dets[i][:, 5] == PERSON).any() for i in need):     # людей нет ни на одной камере — скелеты не к кому
            need = []                                                  # привязать; часть пачки не вынимаем: сдвинутся поля
        if need:                                                       # поза — вторым батчем, где нужна
            t0 = time.perf_counter()
            for i, ps in zip(need, self.pose_model([batch[i].image for i in need])):
                pose_by_idx[i] = ps
            m.pose_ms.append((time.perf_counter() - t0) * 1000)

        due = [i for i, f in enumerate(batch) if f.camera_id in self.fire_cams and self._needs(f.camera_id, "fire") and (
            f.camera_id not in self._last_fire
            or (f.ts - self._last_fire[f.camera_id]).total_seconds() >= self.fire_period)]
        fire_by_idx = {}
        if due:                                                        # огонь — третьим, run_hz раз в секунду
            t0 = time.perf_counter()
            for i, boxes in zip(due, self.fire_model([batch[i].image for i in due])):
                fire_by_idx[i] = boxes
                self._last_fire[batch[i].camera_id] = batch[i].ts
            m.fire_ms.append((time.perf_counter() - t0) * 1000)

        things_by_idx = {}
        if self.object_model is not None:                              # предметы — четвёртым, run_hz раз в секунду
            due = [i for i, f in enumerate(batch) if f.camera_id in self.object_cams and self._needs(f.camera_id, "objects") and (
                f.camera_id not in self._last_objects
                or (f.ts - self._last_objects[f.camera_id]).total_seconds() >= self.object_period - 0.01)]
            if due:
                t0 = time.perf_counter()
                for i, boxes in zip(due, self.object_model([batch[i].image for i in due])):
                    things_by_idx[i] = boxes
                    self._last_objects[batch[i].camera_id] = batch[i].ts
                m.object_ms.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        # Три прохода по пачке, а не камера за камерой: в prepare правила всех камер складывают работу для общей модели,
        # и она считает одним прогоном. Стадия 0 всех камер — раньше стадии 1 любой из них.
        ctxs = [self._observe(f, d, pose_by_idx.get(idx), fire_by_idx.get(idx), things_by_idx.get(idx))
                for idx, (f, d) in enumerate(zip(batch, dets))]
        for stage in (0, 1):
            for ctx in ctxs:
                for r in self._active(ctx.camera_id):
                    r.prepare(ctx, stage)
        outs = [self._decide(f, ctx) for f, ctx in zip(batch, ctxs)]
        m.analytics_ms.append((time.perf_counter() - t0) * 1000)
        now = time.monotonic()
        for f in batch:
            m.latency_ms.append((now, (now - f.t_read) * 1000))
        return outs

    def _observe(self, f: Frame, dets, poses_raw, fire, things=None) -> RuleContext:
        """Проход 1: трекер, сброс при новой сессии, кропы людей, скелеты -> то, что увидят правила камеры."""
        cid = f.camera_id
        objects = None
        if self.object_model is not None:
            if things is not None and cid in self.object_trackers:
                objects = self.object_trackers[cid].update(things, f.image, session=f.session)
        elif len(dets) and self.object_cams:                           # люди — в трекер людей, предметы — в свой
            is_person = dets[:, 5] == PERSON
            if cid in self.object_cams:
                objects = self.object_trackers[cid].update(dets[~is_person], f.image, session=f.session)
            dets = dets[is_person]
        elif cid in self.object_cams:
            objects = self.object_trackers[cid].update(dets[:0], f.image, session=f.session)
        tracks = self.trackers[cid].update(dets, f.image, session=f.session)
        self.metrics.frames[cid] += 1
        if self.feedback and self.feedback.clips:                      # датасет из работы: последние секунды — в памяти
            self.feedback.clips.frame(cid, f.ts, f.image)
        col = self.collectors.get(cid)
        if self._sessions.get(cid) not in (None, f.session):
            for r in self.rules[cid]:
                r.reset()                                              # после переподключения id недействительны
            if col:
                self._emit_participants(cid, col.reset())
        self._sessions[cid] = f.session
        if col:                                                        # кропы в память; лица — только по событию
            self._emit_participants(cid, col.on_frame(f.ts, f.image, tracks))

        h, w = f.image.shape[:2]
        poses = attach_poses(tracks, poses_raw, self.match_iou) if poses_raw is not None else None
        return RuleContext(cid, f.ts, w, h, tracks, session=f.session, poses=poses, image=f.image, fire=fire,
                           fire_names=self.fire_model.names if self.fire_model else None,
                           objects=objects, object_names=self.object_names)

    def _decide(self, f: Frame, ctx: RuleContext) -> FrameOut:
        """Проход 3: решения правил камеры -> события."""
        cid, col = f.camera_id, self.collectors.get(f.camera_id)
        events = []
        active = self._active(cid)
        for r in active:
            held, sent = [], 0
            for d in r.update(ctx):
                v = self.feedback.check(d) if self.feedback else None
                if v is not None and not v.send:                       # слой обучения: похоже на прежние ложные
                    held.append(d)
                    self.metrics.held[cid] += 1
                    self.feedback.record(d, None, v)
                    log.info("придержано %s на %s (%s)", d.incident_type, cid, v.on_version)
                    continue
                self.metrics.events[cid] += 1
                e = self._emit_event(r, d)
                if e is not None:
                    sent += d.event_type != "suspicion"
                    events.append(e)
                    if v is not None and is_agreed(e.incident_type):
                        self.feedback.record(d, str(e.event_id), v, e.model_version)
                    if col and d.faces:
                        col.on_event(d, str(e.event_id))               # сам проверит, подтверждающее ли
            if held:
                r.on_held(held, quiet=not sent)
        return FrameOut(f, ctx.tracks, ctx.poses, events, active, ctx.objects or [], ctx.fire, ctx.fire_names)

    def _active(self, cid: str) -> list:
        off = self._off.get(cid)
        return [r for r in self.rules[cid] if r.incident_type not in off] if off else self.rules[cid]

    def _needs(self, cid: str, what: str) -> bool:
        return cid not in self._off or any(what in r.requires for r in self._active(cid))

    def models(self) -> dict[str, list[tuple[str, str | None]]]:
        """Модели камер для интерфейса: (incident_type, почему недоступна | None)."""
        out = {}
        for cam in self.status.snapshot()["cameras"]:
            cid = cam["camera_id"]
            ready = {r.incident_type for r in self.rules.get(cid, [])}
            out[cid] = [(m, None if m in ready else state.removeprefix("off: "))
                        for m, state in cam["rules"].items() if m != "faces"]
        return out

    def set_off(self, off: dict) -> None:
        """Выключенные модели {камера: {incident_type}} — на ходу, без пересборки. Звать из потока process().

        Переключённое правило начинает с нуля: старое подозрение не должно сработать после включения.
        """
        for cid, cam_rules in self.rules.items():
            old, new = self._off.get(cid, frozenset()), off.get(cid, frozenset())
            for r in cam_rules:
                if (r.incident_type in old) != (r.incident_type in new):
                    r.reset()
                    self.status.set_rule(cid, r.incident_type, "off: выключено в интерфейсе" if r.incident_type in new else "on")
        self._off = {c: frozenset(m) for c, m in off.items() if m}

    def set_zones(self, zones: dict) -> None:
        """Новые зоны из BE без пересборки: зона с прежней версией состояние не теряет."""
        for cid, cam_rules in self.rules.items():
            for r in cam_rules:
                if r.uses_zones and "zones" not in self._rule_cfg(cid, r):   # список зон не задан в конфиге явно
                    r.set_zones(zones_of(zones, cid))

    def _rule_cfg(self, cid: str, rule) -> dict:
        cam = next(c for c in self.cams if c["id"] == cid)
        for name, params in (cam.get("rules") or {}).items():
            if RULES[name] is type(rule):
                return params or {}
        return {}

    def _emit_event(self, rule, d):
        try:
            e = event_from_detection(d, self.run_id, self.versions.for_incident(d.version_of or d.incident_type, rule.requires))
        except ValueError as err:
            log.error("событие %s/%s не по контракту, не отправлено: %s", d.incident_type, d.event_type, err)
            return None
        if self.publisher:
            if is_agreed(e.incident_type) or self.send_proposed or e.incident_type in self.send_types:
                self.publisher.submit_event(e)
            else:                                                      # тип ещё не согласован с BE
                self.metrics.local_only[e.incident_type] += 1
        if self.on_event:
            self.on_event(e)
        return e

    def _emit_participants(self, cid: str, msgs) -> None:
        for msg in msgs:
            self.metrics.participants[cid]["face" if msg.embedding else "no_usable_face"] += 1
            try:
                p = participant_from(msg)
            except ValueError as err:
                log.error("участник не по контракту: %s", err)
                continue
            if self.publisher:
                self.publisher.submit_participant(p)
            if self.on_participant:
                self.on_participant(p, msg.reason)

    def close(self) -> None:
        for cid, col in self.collectors.items():
            self._emit_participants(cid, col.flush())                  # дожидается и тех лиц, что сейчас в потоке
        if self.face_pool:
            self.face_pool.shutdown()
            self.face_pool = None
        if self.publisher:
            self.publisher.stop(flush_timeout=5)

    def release(self) -> None:
        """После close(): забыть кадры и кропы людей (им положено жить face.buffer_s), оставить только модели.

        Узел отдаёт такой конвейер следующему как shared, поэтому сам объект живёт до новой смены камер.
        """
        self.sources, self.trackers, self.rules, self.collectors = [], {}, {}, {}
        FastYolo.forget()
