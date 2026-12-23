"""Слой «настоящая ли тревога» и его честная проверка.

Учится на трёх группах: ложные этой площадки, подтверждённые этой площадки и эталон — настоящие случаи из датасетов
(weights/feedback/ref_<тип>.npz). Порог ставится под самую слабую из настоящих тревог, поэтому доля будущих настоящих ниже
порога — примерно 1 / (число своих подтверждённых + 1). Отсюда min_real: эталона мало — на одних ложных и эталоне слой учит «эта
комната», а не «ложная», и теряет 18–22% настоящих падений, причём внутренняя проверка этого не видит (FEEDBACK_V1.md).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

C, FOLDS, REF_LOST, MAX_THR, FEW = 0.001, 5, 0.02, 0.5, 5
LIMITS = {"min_false": 20, "min_real": 30, "min_removed": 0.2, "max_lost": 0.05, "min_shadow": 10}


@dataclass
class Head:
    """p(x) — вероятность, что тревога настоящая; ниже thr — ложная."""
    w: np.ndarray
    b: float
    mu: np.ndarray
    sd: np.ndarray
    thr: float
    space: str
    version: str = ""
    meta: dict = field(default_factory=dict)

    def p(self, x) -> np.ndarray:
        z = (np.atleast_2d(np.asarray(x, np.float32)) - self.mu) / self.sd @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, w=self.w, b=self.b, mu=self.mu, sd=self.sd, thr=self.thr, space=self.space, version=self.version,
                 meta=json.dumps(self.meta, ensure_ascii=False))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Head":
        with np.load(path) as z:
            return cls(z["w"], float(z["b"]), z["mu"], z["sd"], float(z["thr"]), str(z["space"]), str(z["version"]),
                       json.loads(str(z["meta"])))


def _fit(x, y) -> Head:
    from sklearn.linear_model import LogisticRegression

    mu, sd = x.mean(0), x.std(0) + 1e-2
    w = np.where(y, len(y) / 2 / y.sum(), len(y) / 2 / (~y).sum())        # ложных и настоящих — поровну
    m = LogisticRegression(C=C, max_iter=300).fit((x - mu) / sd, y, sample_weight=w)
    return Head(m.coef_[0].astype(np.float32), float(m.intercept_[0]), mu, sd, 0.0, "")


def _folds(real, groups, n_ref: int) -> np.ndarray:
    """Одна камера за один день — в одном фолде; групп мало — делим по тревогам. Эталон — по кругу."""
    rng, n = np.random.default_rng(0), len(real)
    names = rng.permutation(np.unique(groups))
    if len(names) >= 2 * FOLDS:
        at = {g: i % FOLDS for i, g in enumerate(names)}
        own = np.array([at[g] for g in groups], int)
    else:
        own = np.zeros(n, int)
        for c in (True, False):
            k = np.flatnonzero(real == c)
            own[rng.permutation(k)] = np.arange(len(k)) % FOLDS
    return np.concatenate([own, np.arange(n_ref) % FOLDS])


def _threshold(own_real, ref) -> float:
    return float(min([MAX_THR, *own_real, *([np.quantile(ref, REF_LOST)] if len(ref) else [])]))


def train(x, real, groups, ref, space: str) -> tuple[Head | None, dict]:
    """-> (слой, проверка). x, real, groups — тревоги с решением; ref — признаки настоящих случаев из датасетов."""
    real, n = np.asarray(real, bool), len(real)
    ref = np.zeros((0, x.shape[1] if n else 0), np.float32) if ref is None else np.asarray(ref, np.float32)
    rep = {"false": int((~real).sum()), "real": int(real.sum()), "ref": len(ref), "space": space}
    if rep["false"] < FEW or rep["real"] + len(ref) < FEW:
        return None, {**rep, "why": f"мало решений: нужно хотя бы {FEW} ложных и {FEW} настоящих (вместе с эталоном)"}
    X, y = np.concatenate([x, ref]), np.concatenate([real, np.ones(len(ref), bool)])
    f, own = _folds(real, groups, len(ref)), np.arange(len(y)) < n
    p = np.ones(len(y))
    for k in range(FOLDS):
        tr = f != k
        if (f == k).any() and y[tr].any() and not y[tr].all():
            p[f == k] = _fit(X[tr], y[tr]).p(X[f == k])
    cut = np.zeros(len(y), bool)                                           # порог фолда — без его собственных тревог
    for k in range(FOLDS):
        o = f != k
        cut[f == k] = p[f == k] < _threshold(p[o & own & y], p[o & ~own])
    head = _fit(X, y)
    head.thr, head.space = _threshold(p[own & y], p[~own]), space
    rep["removed"] = round(float(cut[own & ~y].mean()), 3)
    rep["lost"] = round(float(cut[own & y].mean()), 3) if real.any() else None
    head.meta = rep
    return head, rep


def checks(rep: dict, shadow: dict, limits: dict | None = None) -> list[tuple[bool, str]]:
    """Можно ли включать: [(да/нет, что проверено)]. shadow — решения оператора уже после обучения версии."""
    m = {**LIMITS, **(limits or {})}
    lost = rep.get("lost")
    return [
        (rep["false"] >= m["min_false"], f"ложных с решением {rep['false']} (нужно {m['min_false']})"),
        (rep["real"] >= m["min_real"], f"подтверждённых {rep['real']} (нужно {m['min_real']}; можно постановки)"),
        (rep.get("removed", 0) >= m["min_removed"], f"убирает ложных {rep.get('removed', 0):.0%} (нужно {m['min_removed']:.0%})"),
        (lost is not None and lost <= m["max_lost"],
         f"теряет настоящих {'—' if lost is None else format(lost, '.0%')} (можно {m['max_lost']:.0%})"),
        (shadow["n"] >= m["min_shadow"], f"в тени с решением {shadow['n']} (нужно {m['min_shadow']})"),
        (shadow["real_held"] == 0, f"в тени придержал бы настоящих {shadow['real_held']} (можно 0)"),
    ]
