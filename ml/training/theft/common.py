"""R1: общее для обучения и оценки — голова, события из оценок окон, загрузка кэша признаков."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FEATS = ROOT / "data" / "processed" / "theft" / "feats"
RUNS = ROOT / "runs" / "theft"
WEIGHTS = ROOT / "weights" / "theft" / "r1"
MERGE_S = 10.0          # окна выше порога ближе 10 с — одно событие
MAX_FP_H = 1.0          # порог θ: не больше 1 ложного события в час на обычных роликах val
WIN_S = 2.0             # окно признака — 2 с, t — его конец


def feat_path(v: dict) -> Path:
    return FEATS / v["source"] / f"{v['id']}.npz"


def load(v: dict) -> dict | None:
    p = feat_path(v)
    if not p.exists():
        return None
    d = np.load(p)
    return {"x": d["x"], "t": d["t"], "dur": float(d["dur"])}


def make_head(hidden: int):
    from torch import nn
    if not hidden:
        return nn.Linear(768, 1)
    return nn.Sequential(nn.Linear(768, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, 1))


def scores(head, x: np.ndarray, device="cuda") -> np.ndarray:
    """Вероятность «событие» для каждого окна ролика."""
    import torch
    if len(x) == 0:
        return np.zeros(0, np.float32)
    with torch.inference_mode():
        return torch.sigmoid(head(torch.from_numpy(x.astype(np.float32)).to(device))[:, 0]).cpu().numpy()


def events(p: np.ndarray, t: np.ndarray, thr: float, merge_s: float = MERGE_S) -> list[float]:
    """Моменты событий: первое окно ≥ thr; следующие окна ≥ thr ближе merge_s к предыдущему — то же событие."""
    out, last = [], None
    for pi, ti in zip(p, t):
        if pi >= thr:
            if last is None or ti - last > merge_s:
                out.append(float(ti))
            last = ti
    return out


def pick_threshold(normals: list[tuple[np.ndarray, np.ndarray, float]], max_fp_h: float = MAX_FP_H) -> tuple[float, float]:
    """Наименьший θ, при котором на обычных роликах ≤ max_fp_h ложных в час (и при всех θ выше — тоже).
    normals: [(p, t, dur_s)]. -> (θ, ложных в час при θ)."""
    hours = sum(d for _, _, d in normals) / 3600
    cands = np.unique(np.concatenate([p for p, _, _ in normals] + [np.array([1.0], np.float32)]))[::-1]
    best, best_fp = 1.0 + 1e-6, 0.0
    for thr in cands:
        n = sum(len(events(p, t, float(thr))) for p, t, _ in normals)
        if n / hours > max_fp_h:
            break
        best, best_fp = float(thr), n / hours
    return best, best_fp
