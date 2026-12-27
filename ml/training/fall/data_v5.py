"""FALL_V5: общий код обучения и подбора — запись, метки, разметка падений.

Метка окна — НАБОР допустимых классов (битовая маска) состояния человека в последний момент окна:
  1 обычное, 2 падает, 4 на полу; 0 — не учим.
  le2i, gmdcsa24, caucafall  секунды OmniFall; urfall — метки авторов; у границы ±0.25 с не учим;
  meva                       обычное;
  HARE «не падение»          «обычное или на полу» — то есть НЕ падает (сел, лёг сам, встал, идёт);
  HARE Fall                  момент падения авторами не размечен -> онлайн-поиск по движению: самое быстрое
                             опускание верха рамки; ±0.4 с — «падает», до −1 с — обычное, после +1 с — на полу.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "training/fall"):
    sys.path.insert(0, str(ROOT / p))

from train_model import label_at, omnifall_classes, urfall_classes  # noqa: E402
from videos_v5 import read  # noqa: E402
from vision.eval.datasets import _omnifall_segments, read_intervals  # noqa: E402

TRACE = ROOT / "data/processed/fall/trace_v5"
OTHER, FALL, GROUND, NOT_FALL = 1, 2, 4, 5
HOLD = 5.0


def load_trace(vid: str, repaired: bool = True) -> dict | None:
    f = TRACE / f"{vid}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    keep = np.ones(len(d["fi"]), bool) if repaired else d["raw_tid"] >= 0
    tid = d["tid"] if repaired else d["raw_tid"]
    return {"ts": d["ts"], "wh": tuple(int(x) for x in d["wh"]), "fi": d["fi"][keep], "tid": tid[keep],
            "bbox": d["bbox"][keep], "conf": d["conf"][keep], "kp": d["kp"][keep], "calls": int(d["calls"])}


def segments(rows) -> dict[str, list]:
    segs = {**omnifall_classes(ROOT), **urfall_classes(ROOT, rows)}
    m = {1: 1, 2: 2, 6: 2}
    for key, ss in _omnifall_segments(ROOT, "caucafall").items():
        for r in rows:
            if r.source == "caucafall" and Path(r.file).stem == key.split("/")[-1]:
                segs[r.video_id] = [(s, e, m.get(c, 0)) for s, e, c in ss]
    return segs


def hare_fall_time(tr: dict) -> tuple[float, float] | None:
    """(момент падения, сила) по самому длинному треку: где верх рамки быстрее всего опускается, в ростах."""
    if not len(tr["fi"]):
        return None
    ids, n = np.unique(tr["tid"], return_counts=True)
    k = tr["tid"] == ids[n.argmax()]
    t, b = tr["ts"][tr["fi"][k]], tr["bbox"][k]
    if len(t) < 8 or t[-1] - t[0] < 1.0:
        return None
    size = max(np.percentile(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]), 90), 1.0)
    g = np.arange(t[0], t[-1], 0.125)
    h = np.interp(g, t, b[:, 3] - b[:, 1]) / size
    cy = np.interp(g, t, (b[:, 1] + b[:, 3]) / 2) / size
    cx = np.interp(g, t, (b[:, 0] + b[:, 2]) / 2) / size
    w = 6                                                   # 0.75 с
    if len(g) <= w:
        return None
    mv = np.abs(h[w:] - h[:-w]) + np.hypot(cy[w:] - cy[:-w], cx[w:] - cx[:-w])
    i = int(mv.argmax())
    return float(g[i] + w * 0.125 / 2), float(mv[i])


def masks(row, tr: dict, segs: dict) -> np.ndarray:
    """Маска допустимых классов на каждый кадр записи."""
    ts = tr["ts"]
    if row.source == "meva":
        return np.full(len(ts), OTHER, np.int8)
    if row.source == "hare":
        if row.cls != "Fall":
            return np.full(len(ts), NOT_FALL, np.int8)
        got = hare_fall_time(tr)
        if got is None or got[1] < 0.5:
            return np.zeros(len(ts), np.int8)
        d = ts - got[0]
        m = np.zeros(len(ts), np.int8)
        m[d < -1.0] = OTHER
        m[np.abs(d) <= 0.4] = FALL
        m[(d > 1.0) & (ts <= row.duration_s + HOLD) & (d < 3.0)] = GROUND
        return m
    s = segs.get(row.video_id, [])
    return np.asarray([{-1: 0, 0: OTHER, 1: FALL, 2: GROUND}[label_at(s, float(t))] for t in ts], np.int8)


def truth(rows) -> dict[str, list[tuple[float, float]]]:
    """Интервалы падений для оценки. HARE: весь ролик Fall (начало не размечено — задержку по нему не считаем)."""
    out = {r.video_id: [] for r in rows}
    dur = {r.video_id: r.duration_s + HOLD for r in rows}
    for iv in read_intervals(ROOT / "data/annotations/events.csv"):
        if iv.type == "fall" and iv.video_id in out:
            out[iv.video_id].append((iv.start_s, dur[iv.video_id] if iv.to_end else iv.end_s))
    for r in rows:
        if r.source == "hare" and r.cls == "Fall":
            out[r.video_id] = [(0.0, dur[r.video_id])]
    return out


__all__ = ["read", "load_trace", "segments", "masks", "truth", "hare_fall_time", "OTHER", "FALL", "GROUND", "NOT_FALL", "HOLD"]
