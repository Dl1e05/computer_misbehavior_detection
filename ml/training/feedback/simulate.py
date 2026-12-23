"""Имитация: оператор разбирает тревоги, слой учится, проверяем на тревогах ДРУГИХ людей (падение) / роликов (драка).

    python training/feedback/reference.py && python training/feedback/simulate.py       # ~1 мин, dev

Падение: модель v5_a_nohare не видела комнат HARE — это «новое здание». Метки — тревоги части людей HARE, проверка — остальные
люди; эталон — настоящие падения других датасетов. Драка: метки и проверка — разные группы камер UBI, эталон — третьи.
Код слоя — рабочий (vision/feedback/learner.py): порог и проверки те же. Вывод — reports/eval/FEEDBACK_V1.md.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ML / "src"))
from vision.feedback.learner import LIMITS, train  # noqa: E402

DATA, REPEATS = ML / "data/processed/feedback", 12


def load(name):
    with np.load(DATA / f"{name}.npz") as z:
        return z["x"].astype(np.float32), z["real"], z["group"]


def one(job):
    kind, n_false, n_real, seed = job
    rng = np.random.default_rng(seed)
    if kind == "fall":
        x, real, group = load("fall_new_room")
        ox, oreal, _ = load("fall_other")
        ref, names = ox[oreal], rng.permutation(np.unique(group))
        test = np.isin(group, names[:4])
        pool = ~test
    else:
        x, real, group = load("fight")
        names = rng.permutation(np.unique(group))
        a, b = len(names) // 3, 2 * len(names) // 3
        ref = x[np.isin(group, names[:a]) & real]
        pool, test = np.isin(group, names[a:b]), np.isin(group, names[b:])
    f, r = rng.permutation(np.flatnonzero(pool & ~real))[:n_false], rng.permutation(np.flatnonzero(pool & real))[:n_real]
    if len(f) < n_false or len(r) < n_real or (test & ~real).sum() < 8:
        return None
    own = np.r_[f, r]
    head, rep = train(x[own], real[own], group[own], ref, "sim")
    hold = head.p(x[test]) < head.thr
    ok = (rep["false"] >= LIMITS["min_false"] and rep["real"] >= LIMITS["min_real"] and rep["removed"] >= LIMITS["min_removed"]
          and rep["lost"] <= LIMITS["max_lost"])
    return kind, n_false, n_real, hold[~real[test]].mean(), hold[real[test]].mean(), rep["removed"], rep["lost"], ok


def main() -> None:
    grid = [("fall", f, r) for f in (20, 40) for r in (0, 10, 30, 60)] + [("fight", f, r) for f in (20, 40) for r in (0, 30, 60)]
    with Pool(4) as p:
        got = [g for g in p.map(one, [(*c, s) for c in grid for s in range(REPEATS)], chunksize=4) if g]
    out = []
    print("| что | ложных / подтверждённых | убрано ложных | потеряно настоящих (худший повтор) | проверка обещала: убрано / потеряно "
          "| допущено к включению |\n|---|---|---|---|---|---|")
    for c in grid:
        a = [g for g in got if g[:3] == c]
        if not a:
            print(f"| {c[0]} | {c[1]} / {c[2]} | не хватило тревог | | | |")
            continue
        rem, lost, cr = (np.array([g[i] for g in a], float) for i in (3, 4, 5))
        cl = [g[6] for g in a if g[6] is not None]
        ok = [g for g in a if g[7]]
        out.append({"kind": c[0], "false": c[1], "real": c[2], "repeats": len(a), "removed": rem.mean(), "lost": lost.mean(),
                    "lost_max": lost.max(), "cv_removed": cr.mean(), "cv_lost": float(np.mean(cl)) if cl else None, "allowed": len(ok),
                    "allowed_removed": float(np.mean([g[3] for g in ok])) if ok else None,
                    "allowed_lost": float(np.mean([g[4] for g in ok])) if ok else None})
        print(f"| {c[0]} | {c[1]} / {c[2]} | {rem.mean():.0%} | {lost.mean():.1%} ({lost.max():.0%}) | {cr.mean():.0%} / "
              f"{format(np.mean(cl), '.1%') if cl else '—'} | {len(ok)} из {len(a)} |")
    for k in ("fall", "fight"):
        ok = [g for g in got if g[0] == k and g[7]]
        if ok:
            print(f"{k}, только допущенные ({len(ok)}): убрано {np.mean([g[3] for g in ok]):.0%}, потеряно {np.mean([g[4] for g in ok]):.1%}")
    (ML / "reports/eval/feedback_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
