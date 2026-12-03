"""Признаки группы людей за окно ~2 с для скелетной модели драки (M2, ступень 1).

Одна функция и для обучения, и для работы: модель видит ровно то, что правило fight передаёт в
scorer (окно FrameObs + список track_id группы). Тензор (T, P, F):
  T = последние T кадров окна (16 = 2 с при 8 кадр/с; короче — нули в начале),
  P = до 3 человек группы (ближайшие к центру группы на последнем кадре),
  F = 17 точек × (x, y, conf) + рамка (4) + «человек есть на кадре» = 56.
Координаты — в системе группы: центр и размер общей рамки участников за окно. Поэтому признаки не
зависят от разрешения, положения группы в кадре и расстояния до камеры. Точки с conf < kpt_conf — нули.
"""
from __future__ import annotations

import math

import numpy as np

T_STEPS, PERSONS = 16, 3
N_KPT = 17
FEAT = N_KPT * 3 + 5
BOX, PRESENT = slice(N_KPT * 3, N_KPT * 3 + 4), N_KPT * 3 + 4
# пары левая/правая точка COCO — для отражения при обучении
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def _center(b) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def order_members(window, group: list[int], persons: int = PERSONS) -> list[int]:
    """До persons участников: сначала те, кто есть на последнем кадре, ближе к центру группы."""
    last = window[-1].boxes
    here = [g for g in group if g in last]
    if here:
        cx = float(np.mean([_center(last[g])[0] for g in here]))
        cy = float(np.mean([_center(last[g])[1] for g in here]))
    else:
        cx = cy = 0.0
    key = lambda g: (0, math.dist(_center(last[g]), (cx, cy))) if g in last else (1, 0.0)  # noqa: E731
    return sorted(group, key=key)[:persons]


def group_tensor(window, group: list[int], steps: int = T_STEPS, persons: int = PERSONS,
                 kpt_conf: float = 0.3) -> np.ndarray:
    """window: список FrameObs (старые -> новые), group: track_id. -> float32 (steps, persons, FEAT)."""
    out = np.zeros((steps, persons, FEAT), np.float32)
    if not window:
        return out
    frames = window[-steps:]
    members = order_members(window, group, persons)
    boxes = [f.boxes[m] for f in frames for m in members if m in f.boxes]
    if not boxes:
        return out
    b = np.asarray(boxes, np.float32)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0, 1.0)
    off = steps - len(frames)
    for i, f in enumerate(frames):
        for j, tid in enumerate(members):
            box = f.boxes.get(tid)
            if box is None:
                continue
            row = out[off + i, j]
            row[BOX] = ((box[0] - cx) / s, (box[1] - cy) / s, (box[2] - cx) / s, (box[3] - cy) / s)
            row[PRESENT] = 1.0
            k = f.poses.get(tid)
            if k is not None:
                k = np.asarray(k, np.float32)
                vis = (k[:, 2] >= kpt_conf).astype(np.float32)
                pts = np.empty((N_KPT, 3), np.float32)
                pts[:, 0] = (k[:, 0] - cx) / s * vis
                pts[:, 1] = (k[:, 1] - cy) / s * vis
                pts[:, 2] = k[:, 2] * vis
                row[:N_KPT * 3] = pts.ravel()
    return out


def flip_x(x: np.ndarray) -> np.ndarray:
    """Зеркало по горизонтали (аугментация): x -> -x, левые и правые точки меняются местами."""
    y = x.copy()
    k = y[..., :N_KPT * 3].reshape(*y.shape[:-1], N_KPT, 3)
    vis = k[..., 2] > 0
    k[..., 0] = np.where(vis, -k[..., 0], 0.0)
    for a, b in FLIP_PAIRS:
        k[..., [a, b], :] = k[..., [b, a], :]
    y[..., :N_KPT * 3] = k.reshape(*y.shape[:-1], N_KPT * 3)
    pres = y[..., PRESENT] > 0
    bx0, bx1 = y[..., BOX.start].copy(), y[..., BOX.start + 2].copy()
    y[..., BOX.start] = np.where(pres, -bx1, 0.0)
    y[..., BOX.start + 2] = np.where(pres, -bx0, 0.0)
    return y
