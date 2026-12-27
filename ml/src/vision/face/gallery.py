"""Локальная База лиц — ТОЛЬКО для офлайн-проверок (identify_video.py, calibrate_own_faces.py).

В работе узел никого ни с кем не сравнивает: он отдаёт вектор участника, а ищет BE (ТЗ 9.1).
Поэтому vision.runtime и vision.face.participants этот модуль не импортируют — за этим следит тест.

Правила решения повторяют BE (app/domain/identification.decide):
    никто не дотянул до порога                      -> no_match
    один дотянул и впереди следующего на margin     -> candidate_presented
    дотянули двое или второй ближе margin к первому -> ambiguous (имени не называем)
Человек с несколькими фото — одна строка: берётся его самое похожее фото.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CANDIDATE, NO_MATCH, AMBIGUOUS = "candidate_presented", "no_match", "ambiguous"
BE_THRESHOLD, BE_MARGIN = 0.5, 0.05          # значения BE по умолчанию (IDENT_MATCH_THRESHOLD, IDENT_MARGIN)


@dataclass(frozen=True)
class Match:
    status: str
    person_id: str | None                    # только у candidate_presented
    score: float                             # сходство лучшего (и для no_match — для разбора)
    best_id: str | None = None               # кто был ближе всех: только для отчётов, не для показа


def decide(ids, scores, threshold: float = BE_THRESHOLD, margin: float = BE_MARGIN) -> Match:
    """ids и scores — по одному на человека, в любом порядке."""
    if not len(ids):
        return Match(NO_MATCH, None, 0.0)
    order = np.argsort(-np.asarray(scores, dtype=float))
    best = float(scores[order[0]])
    best_id = ids[order[0]]
    if best < threshold:
        return Match(NO_MATCH, None, best, best_id)
    if len(order) > 1:
        second = float(scores[order[1]])
        if second >= threshold or best - second < margin:
            return Match(AMBIGUOUS, None, best, best_id)
    return Match(CANDIDATE, best_id, best, best_id)


class Gallery:
    def __init__(self, vectors: dict[str, np.ndarray], model_version: str):
        """vectors: person_id -> (k, 512), строки нормированы."""
        self.people = sorted(vectors)
        self.vectors = {p: np.atleast_2d(np.asarray(vectors[p], np.float32)) for p in self.people}
        self.model_version = model_version

    @classmethod
    def load(cls, path: str | Path) -> "Gallery":
        """enrolled.json (scripts/enroll_faces.py); отклонённые фото пропускаются."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vecs: dict[str, list] = {}
        for r in data["records"]:
            if r["status"] == "ok":
                vecs.setdefault(r["person_id"], []).append(r["embedding"])
        return cls({p: np.array(v, np.float32) for p, v in vecs.items()}, data["embedding_model_version"])

    def __len__(self) -> int:
        return len(self.people)

    def scores(self, vector) -> np.ndarray:
        v = np.asarray(vector, np.float32)
        return np.array([float((self.vectors[p] @ v).max()) for p in self.people])

    def search(self, vector, model_version: str, threshold: float = BE_THRESHOLD,
               margin: float = BE_MARGIN) -> Match:
        if model_version != self.model_version:
            raise ValueError(f"версии векторов разные: {model_version} и {self.model_version} — "
                             "пересчитай базу (scripts/enroll_faces.py)")
        return decide(self.people, self.scores(vector), threshold, margin)
