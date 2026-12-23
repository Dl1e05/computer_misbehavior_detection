"""Тревоги и решения по ним (SQLite). Кадров, лиц и имён здесь нет: только числа, по которым решала модель."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY,            -- event_id; у придержанной тревоги — held:...
    incident_type TEXT NOT NULL, camera_id TEXT NOT NULL, occurred_at REAL NOT NULL,
    times TEXT NOT NULL,            -- JSON: времена событий инцидента (у драки — и подозрения)
    episode_id TEXT, model_version TEXT, confidence REAL,
    space TEXT, x BLOB,             -- признаки (float16) и из какой модели они
    raw BLOB, raw_shape TEXT,       -- окна скелета (float16) — для будущего обучения самой модели
    sent INTEGER NOT NULL,          -- 0 — слой придержал, оператор её не видел
    on_version TEXT, on_hold INTEGER, shadow_version TEXT, shadow_hold INTEGER,
    real INTEGER, decided_at REAL, source TEXT);      -- решение оператора и когда узел о нём узнал
CREATE INDEX IF NOT EXISTS by_type ON samples (incident_type, real);
CREATE INDEX IF NOT EXISTS by_time ON samples (occurred_at);
"""
MATCH_S = 1.0                       # решение без event_id: та же камера и тип, время в пределах секунды


def _blob(a) -> bytes | None:
    return None if a is None else np.asarray(a, np.float16).tobytes()


class Store:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def add(self, s: dict) -> None:
        raw = s.get("raw")
        row = {**s, "x": _blob(s.get("x")), "raw": _blob(raw), "raw_shape": None if raw is None else json.dumps(np.shape(raw)),
               "times": json.dumps(s["times"])}
        cols = ("id", "incident_type", "camera_id", "occurred_at", "times", "episode_id", "model_version", "confidence",
                "space", "x", "raw", "raw_shape", "sent", "on_version", "on_hold", "shadow_version", "shadow_hold")
        with self._lock, self._db:
            self._db.execute(f"INSERT OR REPLACE INTO samples ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                             [row.get(c) for c in cols])

    def label(self, decisions, now: float) -> int:
        """Решения оператора -> сколько тревог получили метку. Уже размеченные не меняем."""
        done = 0
        with self._lock, self._db:
            for d in decisions:
                sid = d.event_id or self._find(d)
                if sid is not None:
                    done += self._db.execute(
                        "UPDATE samples SET real = ?, decided_at = ?, source = ? WHERE id = ? AND sent = 1 AND real IS NULL",
                        (int(d.real), now, d.source, sid)).rowcount
        return done

    def _find(self, d) -> str | None:
        rows = self._db.execute("SELECT id, times FROM samples WHERE sent = 1 AND real IS NULL AND camera_id = ? AND "
                                "incident_type = ? AND occurred_at BETWEEN ? AND ?",
                                (d.camera_id, d.incident_type, d.occurred_at - 600, d.occurred_at + 600)).fetchall()
        near = [(min(abs(t - d.occurred_at) for t in json.loads(r["times"])), r["id"]) for r in rows]
        gap, sid = min(near, default=(1e9, None))
        return sid if gap <= MATCH_S else None

    def oldest_open(self) -> float | None:
        """Время самой старой отправленной тревоги без решения."""
        with self._lock:
            return self._db.execute("SELECT MIN(occurred_at) FROM samples WHERE sent = 1 AND real IS NULL").fetchone()[0]

    def rows(self, incident_type: str | None = None) -> list[dict]:
        """Все тревоги без признаков — для отчёта и проверок."""
        q = ("SELECT id, incident_type, camera_id, occurred_at, space, sent, on_version, on_hold, shadow_version, shadow_hold, "
             "real, decided_at FROM samples")
        with self._lock:
            rows = self._db.execute(q + (" WHERE incident_type = ?" if incident_type else "") + " ORDER BY occurred_at",
                                    (incident_type,) if incident_type else ()).fetchall()
        return [dict(r) for r in rows]

    def training(self, incident_type: str) -> tuple[str | None, np.ndarray, np.ndarray, np.ndarray]:
        """(модель признаков, x, настоящая ли, группа «камера + день») — только тревоги нынешней модели."""
        with self._lock:
            last = self._db.execute("SELECT space FROM samples WHERE incident_type = ? AND x IS NOT NULL "
                                    "ORDER BY occurred_at DESC LIMIT 1", (incident_type,)).fetchone()
            rows = [] if last is None else self._db.execute(
                "SELECT x, real, camera_id, occurred_at FROM samples WHERE incident_type = ? AND space = ? AND x IS NOT NULL "
                "AND real IS NOT NULL ORDER BY occurred_at", (incident_type, last["space"])).fetchall()
        if not rows:
            return (last["space"] if last else None), np.zeros((0, 0), np.float32), np.zeros(0, bool), np.zeros(0, str)
        x = np.stack([np.frombuffer(r["x"], np.float16) for r in rows]).astype(np.float32)
        return (last["space"], x, np.array([bool(r["real"]) for r in rows]),
                np.array([f"{r['camera_id']}|{int(r['occurred_at'] // 86400)}" for r in rows]))

    def forget(self, before: float) -> int:
        """Срок хранения: удалить тревоги старше."""
        with self._lock, self._db:
            return self._db.execute("DELETE FROM samples WHERE occurred_at < ?", (before,)).rowcount
