"""Датасет из работы: короткий ролик каждой тревоги + ответ оператора = пример для дообучения самой модели.

По умолчанию выключено. Это видео людей: включать только на камерах, где есть письменное согласие (docs/FEEDBACK.md).
Кадры — те же, что видела модель (process_fps), без звука, лиц отдельно и имён.

Поток конвейера: frame() и alarm() — только положить в очередь. Свой поток сжимает кадры в JPEG и держит в памяти последние
секунды. На диск ролик пишет поток обучения (service.py), поэтому запись не задерживает ни камеры, ни сжатие.
"""
from __future__ import annotations

import csv
import json
import logging
import queue
import threading
import time
import zlib
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("feedback")
COLUMNS = ("video_id", "file", "source", "license", "task", "label", "group_id", "duration_s", "fps", "split",
           "camera_id", "occurred_at", "alarm_s", "confidence", "model_version")      # начало — как в data/manifest.csv
OFFLINE_S = 5.0                     # камера пропала — ролик пишем из того, что есть


class ClipRecorder:
    def __init__(self, cfg: dict, folder: Path):
        self.cameras = set(cfg.get("cameras") or [])
        self.before_s, self.after_s = float(cfg.get("before_s", 10)), float(cfg.get("after_s", 5))
        self.max_side, self.quality = int(cfg.get("max_side", 1280)), int(cfg.get("jpeg_quality", 85))
        self.undecided_s = float(cfg.get("undecided_days", 14)) * 86400
        self.max_bytes = float(cfg.get("max_gb", 5)) * 1e9
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.dropped = 0                                           # кадров не успели сжать
        self._ring: dict[str, deque] = defaultdict(deque)          # камера -> (время, JPEG)
        self._seen: dict[str, float] = {}                          # камера -> когда пришёл последний кадр (monotonic)
        self._frames: queue.Queue = queue.Queue(maxsize=16)        # сырые кадры тяжёлые: больше не копим
        self._alarms: queue.SimpleQueue = queue.SimpleQueue()      # тревоги не теряем
        self._ready: queue.SimpleQueue = queue.SimpleQueue()       # (тревога, кадры) — осталось записать
        self._waiting: list[dict] = []                             # тревоги, у которых ещё идёт after_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._full = False

    # ---------- поток конвейера ----------

    def frame(self, camera_id: str, ts: datetime, image: np.ndarray) -> None:
        if camera_id not in self.cameras:
            return
        try:
            self._frames.put_nowait((camera_id, ts.timestamp(), image))
        except queue.Full:
            self.dropped += 1

    def alarm(self, meta: dict) -> None:
        if meta["camera_id"] in self.cameras:
            self._alarms.put(meta)

    # ---------- свой поток ----------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="clips", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Недописанные ролики закончить тем, что есть; записать их должен write()."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        while self.step():
            pass
        self._finish(everything=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step(timeout=0.5)
            except Exception:
                log.exception("запись роликов: ошибка, тревоги не затронуты")

    def step(self, timeout: float = 0.0) -> bool:
        """Один кадр из очереди -> память; готовые тревоги -> на запись. False — кадров нет."""
        try:
            item = self._frames.get(timeout=timeout) if timeout else self._frames.get_nowait()
        except queue.Empty:
            item = None
        if item is not None:
            cid, t, image = item
            k = self.max_side / max(image.shape[:2])
            if k < 1:
                image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                ring = self._ring[cid]
                if ring and t < ring[-1][0]:                       # часы пошли назад — старые кадры не к этому времени
                    ring.clear()
                ring.append((t, jpg))
                self._seen[cid] = time.monotonic()
                while ring[0][0] < t - self.before_s - self.after_s - 1:
                    ring.popleft()
        while not self._alarms.empty():
            self._waiting.append({**self._alarms.get(), "since": time.monotonic()})
        self._finish()
        return item is not None

    def _finish(self, everything: bool = False) -> None:
        rest = []
        for a in self._waiting:
            ring = self._ring[a["camera_id"]]
            t, end = a["occurred_at"], a["occurred_at"] + self.after_s
            quiet = time.monotonic() - max(a["since"], self._seen.get(a["camera_id"], 0.0)) > OFFLINE_S
            if (ring and ring[-1][0] >= end) or quiet or everything:
                got = [f for f in ring if t - self.before_s <= f[0] <= end]
                if len(got) >= 2:
                    self._ready.put((a, got))
                else:
                    log.warning("ролик тревоги %s не записан: нет кадров", a["id"])
            else:
                rest.append(a)
        self._waiting = rest

    # ---------- поток обучения ----------

    def write(self) -> int:
        n = 0
        while not self._ready.empty():
            n += self._write(*self._ready.get())
        return n

    def _write(self, a: dict, frames: list) -> int:
        if sum(p.stat().st_size for p in self.folder.glob("*.mp4")) >= self.max_bytes:
            if not self._full:
                log.error("ролики заняли %.1f ГБ (feedback.clips.max_gb) — новые не пишутся", self.max_bytes / 1e9)
            self._full = True
            return 0
        self._full = False
        times = [t for t, _ in frames]
        fps = round((len(times) - 1) / max(times[-1] - times[0], 1e-3), 3)
        path, part = self.folder / f"{a['id']}.mp4", self.folder / f"{a['id']}.part.mp4"
        first = cv2.imdecode(frames[0][1], cv2.IMREAD_COLOR)
        h, w = (s // 2 * 2 for s in first.shape[:2])
        out = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not out.isOpened():
            log.error("ролик %s не записан: нет кодека mp4v", path.name)
            return 0
        try:
            for _, jpg in frames:
                img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                out.write(img[:h, :w] if img.shape[:2] == first.shape[:2] else cv2.resize(img, (w, h)))
        finally:
            out.release()
        meta = {k: v for k, v in a.items() if k != "since"}
        path.with_suffix(".json").write_text(json.dumps(
            {**meta, "fps": fps, "times": [round(t - times[0], 3) for t in times], "alarm_s": round(a["occurred_at"] - times[0], 3)},
            ensure_ascii=False), encoding="utf-8")
        part.replace(path)
        return 1

    def clean(self, rows: list[dict], now: float) -> int:
        """Ролик без ответа живёт undecided_days, остальные — пока тревога есть в базе (keep_days)."""
        known = {r["id"]: r for r in rows}
        n = 0
        for path in self.folder.glob("*.json"):
            r = known.get(path.stem)
            if r is None or (r["real"] is None and r["occurred_at"] < now - self.undecided_s):
                path.with_suffix(".mp4").unlink(missing_ok=True)
                path.unlink()
                n += 1
        return n


def split_of(occurred_at: float) -> str:
    """Проверочная часть — целыми днями: одни и те же люди и сцены не должны попасть и в обучение, и в проверку."""
    day = datetime.fromtimestamp(occurred_at, timezone.utc).date().isoformat()
    return "test" if zlib.crc32(day.encode()) % 4 == 0 else "dev"


def build_dataset(folder: Path, rows: list[dict], root: Path) -> tuple[Path, Counter]:
    """Ролики с ответом оператора -> dataset.csv. (файл, сколько: (тип, метка, часть) и «без ответа»)"""
    folder, out, count = Path(folder), [], Counter()
    for r in rows:
        side = folder / f"{r['id']}.json"
        if not side.exists() or not side.with_suffix(".mp4").exists():
            continue
        if r["real"] is None:
            count["без ответа"] += 1
            continue
        m = json.loads(side.read_text(encoding="utf-8"))
        label, split = "positive" if r["real"] else "negative", split_of(r["occurred_at"])
        when = datetime.fromtimestamp(r["occurred_at"], timezone.utc)
        file = side.with_suffix(".mp4")
        out.append({"video_id": r["id"], "file": (file.relative_to(root) if file.is_relative_to(root) else file).as_posix(),
                    "source": "own_operator", "license": "видео с наших камер, не публиковать", "task": r["incident_type"], "label": label,
                    "group_id": f"{r['camera_id']}|{when.date()}", "duration_s": round(m["times"][-1], 1), "fps": m["fps"],
                    "split": split, "camera_id": r["camera_id"], "occurred_at": when.isoformat(timespec="seconds"),
                    "alarm_s": m["alarm_s"], "confidence": m.get("confidence"), "model_version": m.get("model_version")})
        count[(r["incident_type"], label, split)] += 1
    path = folder / "dataset.csv"
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(out)
    return path, count
