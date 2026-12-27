"""ДЕМОНСТРАЦИЯ: имя человека прямо в эфире. По умолчанию выключено (configs/app.yaml, live.names.enabled).

ТЗ запрещает искать людей по списку в обычном потоке: в работе лицо считается только у участника подтверждённого
события, а сравнивает BE. Поэтому это отдельный файл вне src/vision, в образ Docker он не попадает, и включать его
можно только с согласия руководителя и BE. Ограничения:
- только камеры из live.names.cameras и только люди с действующей строкой в data/faces/consents.csv;
- считается, только пока кто-то смотрит эфир с включёнными именами; закрыли — всё забыто;
- на диск, в MQTT и в BE ничего не уходит: векторы и кропы живут до конца сравнения.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vision.face.consents import load_consents
from vision.face.gallery import AMBIGUOUS, BE_MARGIN, BE_THRESHOLD, CANDIDATE, Gallery
from vision.face.track_buffer import upper_crop

log = logging.getLogger("live.names")
PERIOD_S, RECHECK_S, FORGET_S, AGREE = 0.4, 3.0, 5.0, 2


class LiveNames:
    def __init__(self, gallery: Gallery, consents: dict, cameras, threshold: float = BE_THRESHOLD,
                 margin: float = BE_MARGIN):
        self.consents, self.cameras = consents, set(cameras)
        allowed = {p: v for p, v in gallery.vectors.items() if p in consents and consents[p].problem() is None}
        self.gallery = Gallery(allowed, gallery.model_version) if allowed else None
        self.threshold, self.margin = threshold, margin
        self.face_service = None                          # даёт узел: модель лиц одна на процесс
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-names")
        self._lock = threading.Lock()
        self._job = None
        self._asked = 0.0
        self._tracks: dict[tuple, dict] = {}              # (камера, трек) -> результат
        self._epoch: dict[str, int] = {}                  # сменилась — ответ старого поиска выбрасываем
        self._session: dict[str, int] = {}

    @classmethod
    def load(cls, root: Path, cfg: dict) -> "LiveNames":
        """ValueError / OSError — нет базы или согласий: узел продолжит без имён."""
        gallery = Gallery.load(root / cfg.get("gallery", "data/faces/enrolled.json"))
        return cls(gallery, load_consents(root / cfg.get("consents", "data/faces/consents.csv")),
                   cfg.get("cameras") or [], float(cfg.get("threshold", BE_THRESHOLD)), float(cfg.get("margin", BE_MARGIN)))

    def problem(self, cid: str) -> str | None:
        if cid not in self.cameras:
            return "Для этой камеры имена в эфире не разрешены"
        if self.gallery is None:
            return "Нет людей с действующим согласием"
        if self.face_service is None:
            return "Модель лиц на узле не запущена"
        if self.face_service.model_version != self.gallery.model_version:
            return "База лиц собрана другой моделью"
        return None

    def on_frame(self, out) -> None:
        cid, now = out.frame.camera_id, time.monotonic()
        if self.problem(cid) is not None:
            return
        if self._session.get(cid) not in (None, out.frame.session):
            self.forget(cid)                              # после переподключения номера треков другие
        self._session[cid] = out.frame.session
        with self._lock:
            for t in out.tracks:
                self._tracks.setdefault((cid, t.track_id), {"checked": 0.0, "votes": [], "show": None})["seen"] = now
            for key in [k for k, v in self._tracks.items() if now - v["seen"] > FORGET_S]:
                del self._tracks[key]
            if now - self._asked < PERIOD_S or (self._job is not None and not self._job.done()):
                return
            due = [(self._tracks[cid, t.track_id]["checked"], t) for t in out.tracks
                   if self._tracks[cid, t.track_id]["show"] is None
                   or now - self._tracks[cid, t.track_id]["checked"] > RECHECK_S]
            if not due:
                return
            track = min(due, key=lambda x: x[0])[1]
            self._tracks[cid, track.track_id]["checked"] = self._asked = now
            epoch = self._epoch.get(cid, 0)
        crop = upper_crop(out.frame.image, track.bbox)
        if crop is not None:
            self._job = self._pool.submit(self._look, cid, track.track_id, crop, epoch)

    def _look(self, cid: str, tid: int, crop, epoch: int) -> None:
        try:
            face = self.face_service.best_face([crop])
            if face.embedding is None:
                return                                    # отвернулся — прежний ответ не трогаем
            m = self.gallery.search(face.embedding, self.gallery.model_version, self.threshold, self.margin)
        except Exception:
            log.exception("поиск имени")
            return
        who = m.person_id if m.status == CANDIDATE else m.status
        with self._lock:
            row = self._tracks.get((cid, tid))
            if row is None or self._epoch.get(cid, 0) != epoch:
                return
            row["votes"] = (row["votes"] + [who])[-AGREE:]
            if len(row["votes"]) < AGREE or len(set(row["votes"])) > 1:   # имя — только два раза подряд одно и то же
                row["show"] = None
            elif m.status == CANDIDATE and self.consents[who].problem() is None:
                row["show"] = {"status": "known", "label": self.consents[who].display_label, "score": round(m.score, 2)}
            else:
                row["show"] = {"status": "unsure" if m.status == AMBIGUOUS else "unknown"}

    def found(self, cid: str) -> dict[int, dict]:
        with self._lock:
            return {tid: v["show"] or {"status": "searching"} for (c, tid), v in self._tracks.items() if c == cid}

    def forget(self, cid: str) -> None:
        with self._lock:
            self._epoch[cid] = self._epoch.get(cid, 0) + 1
            for key in [k for k in self._tracks if k[0] == cid]:
                del self._tracks[key]
