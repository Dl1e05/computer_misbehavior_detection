"""Порог «кандидат / совпадений нет» на своей Базе (Фаза 3.5, M6): чистые функции без моделей.

Запрос — вектор участника (своего или постороннего), ответ — по правилам BE (gallery.decide).
Считаем на ПОИСК по всей Базе, а не на пару: именно так ошибается система (замечание BE 25.11).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from vision.face.gallery import AMBIGUOUS, BE_MARGIN, CANDIDATE, Gallery, decide

GRID = np.round(np.arange(0.20, 0.701, 0.01), 2)


@dataclass(frozen=True)
class Row:
    threshold: float
    own: int                    # запросов от людей из Базы
    correct: float              # доля: кандидат — он сам
    wrong: float                # доля: кандидат — другой человек (худшая ошибка)
    ambiguous: float
    no_match: float
    strangers: int              # запросов от людей, которых в Базе нет
    false_candidate: float      # доля: постороннему дали имя


def score_table(gallery: Gallery, queries: np.ndarray) -> np.ndarray:
    """(запросы, люди): сходство с самым похожим фото каждого человека."""
    q = np.atleast_2d(np.asarray(queries, np.float32))
    return np.stack([(q @ gallery.vectors[p].T).max(axis=1) for p in gallery.people], axis=1)


def leave_one_out(gallery: Gallery) -> tuple[list[str], np.ndarray]:
    """Пока роликов нет: каждое фото — запрос к Базе без этого фото (у кого фото >= 2)."""
    who, rows = [], []
    for pid in gallery.people:
        vecs = gallery.vectors[pid]
        if len(vecs) < 2:
            continue
        for i, q in enumerate(vecs):
            s = score_table(gallery, q)[0]
            s[gallery.people.index(pid)] = float((np.delete(vecs, i, axis=0) @ q).max())
            who.append(pid)
            rows.append(s)
    return who, np.array(rows).reshape(-1, len(gallery))


def sweep(people: list[str], own_who: list[str], own: np.ndarray, strangers: np.ndarray,
          margin: float = BE_MARGIN, grid=GRID) -> list[Row]:
    """own — таблица сходств запросов своих (own_who — чьи они), strangers — посторонних."""
    out = []
    n, m = len(own), len(strangers)
    for t in grid:
        got = [decide(people, s, float(t), margin) for s in own]
        ok = sum(g.status == CANDIDATE and g.person_id == w for g, w in zip(got, own_who))
        bad = sum(g.status == CANDIDATE and g.person_id != w for g, w in zip(got, own_who))
        amb = sum(g.status == AMBIGUOUS for g in got)
        false = sum(decide(people, s, float(t), margin).status == CANDIDATE for s in strangers)
        out.append(Row(float(t), n, ok / max(n, 1), bad / max(n, 1), amb / max(n, 1),
                       (n - ok - bad - amb) / max(n, 1), m, false / max(m, 1)))
    return out


def pick(rows: list[Row], max_false: float) -> Row | None:
    """Самый низкий порог, начиная с которого (и выше) ложных кандидатов у посторонних <= max_false и
    ни одному своему не дано чужое имя. None — такого порога в сетке нет."""
    best = None
    for r in reversed(rows):
        if r.false_candidate > max_false or r.wrong > 0:
            break
        best = r
    return best


def upper_bound(errors: int, n: int) -> float:
    """Верхняя граница 95% для доли ошибок (0 ошибок из n -> 3/n: «правило трёх»)."""
    if n == 0:
        return 1.0
    if errors == 0:
        return min(1.0, 3.0 / n)
    z, p = 1.645, errors / n                                   # Уилсон, односторонняя
    return float((p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def as_dicts(rows: list[Row]) -> list[dict]:
    return [{k: round(v, 5) if isinstance(v, float) else v for k, v in asdict(r).items()} for r in rows]
