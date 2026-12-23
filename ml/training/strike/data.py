"""STRIKE_V1: окна одного человека для модели удара. Признаки — те же, что у падения (window_features)."""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vision.rules.fall_model import WINDOW_S, window_features  # noqa: E402

POSES = ROOT / "data/processed/strike/poses"
MEVA = ROOT / "data/processed/fight/poses"
TRAIN_CAMS, DEV_CAMS = ("G299", "G336", "G424"), ("G330", "G326", "G329", "G508")
TRACE = ROOT / "data/processed/fall/trace_v5"          # те же камеры, другое время (снято для темы падений)
MIN_SEEN = 5          # человек виден хотя бы столько шагов из 16: иначе окно пустое


def tracks(npz: Path) -> tuple[np.ndarray, dict[int, list]]:
    """-> (время кадров, {track_id: [(t, рамка, точки | None)]})."""
    with np.load(npz) as d:
        if "raw_tid" in d:                             # запись темы падений: берём обычные треки, без поиска лежащего
            k = d["raw_tid"] >= 0
            t, fi, tid, box, kpt = d["ts"] - d["ts"][0], d["fi"][k], d["raw_tid"][k], d["bbox"][k], d["kp"][k]
            has = kpt[..., 2].max(1, initial=0) > 0
        else:
            t, fi, tid, box, kpt, has = (d[k] for k in ("t", "fi", "tid", "box", "kpt", "has_kpt"))
    out: dict[int, list] = {}
    for f, i, b, k, h in zip(fi, tid, box, kpt, has):
        out.setdefault(int(i), []).append((float(t[f]), b, k if h else None))
    return t, out


def windows(npz: Path, stride: int = 1, min_t: float = 0.0):
    """Все окна всех людей. -> (X float16 (n, 16, F), время окна, track_id)."""
    X, T, I = [], [], []
    for tid, s in tracks(npz)[1].items():
        lo = 0
        for j in range(0, len(s), stride):
            now = s[j][0]
            while s[lo][0] <= now - WINDOW_S:
                lo += 1
            if now < min_t:
                continue
            x = window_features(s[lo:j + 1], now)
            if x[:, 1].sum() >= MIN_SEEN:
                X.append(x.astype(np.float16)), T.append(now), I.append(tid)
    F = X[0].shape if X else window_features([], 0.0).shape
    return np.asarray(X, np.float16).reshape(-1, *F), np.asarray(T), np.asarray(I, int)


def person(vid: str) -> int:
    return int(vid[9:12])


def action(vid: str) -> int:
    return int(vid[17:20])


def val_people(seed: int = 0) -> set[int]:
    ids = list(range(1, 107))
    random.Random(seed).shuffle(ids)
    return set(ids[:21])


def meva(cams) -> list[Path]:
    rows = csv.DictReader((ROOT / "data/raw/meva/selection.csv").open(encoding="utf-8"))
    names = [f"mevamine-{r['name'].lower()}" for r in rows if r["role"] == "mine" and r["cam"] in cams]
    mine = [MEVA / f"{n}.npz" for n in names]
    known = {n.removeprefix("mevamine-") for n in names}
    more = [p for p in sorted(TRACE.glob("meva*.npz"))
            if p.stem.split(".")[-1].upper() in cams and p.stem.split("-", 1)[1] not in known]
    random.Random(1).shuffle(more)
    return mine + more[:24]


def events(t: np.ndarray, tid: np.ndarray, p: np.ndarray, thr: float, hold: int = 2, merge_s: float = 30.0) -> list[float]:
    """События одного видео: hold кадров подряд >= thr у одного человека; ближе merge_s — одно."""
    hits = []
    for i in np.unique(tid):
        k = tid == i
        run, last = 0, -9.0
        for a, q in zip(t[k], p[k]):
            run = run + 1 if q >= thr and a - last <= 0.3 else int(q >= thr)
            last = a
            if run == hold:
                hits.append(float(a))
    out: list[float] = []
    for h in sorted(hits):
        if not out or h - out[-1] > merge_s:
            out.append(h)
    return out
