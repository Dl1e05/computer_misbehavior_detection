"""Скелетная модель драки (M2): маленькая GRU по тензору группы из fight_features.

Вход (B, T, P, F): на каждом шаге для каждого человека — точки и рамка + их изменение с прошлого кадра
(скорость считаем внутри, а не отдельным признаком). Общий кодировщик человека, затем люди склеиваются
(порядок — от центра группы) и берётся максимум по людям; GRU по времени; на выходе логит «драка».
~60 тыс. параметров: работает на CPU за доли миллисекунды на группу.
"""
from __future__ import annotations

import torch
from torch import nn

from vision.analytics.fight_features import FEAT, PERSONS, PRESENT


class FightGRU(nn.Module):
    def __init__(self, persons: int = PERSONS, feat: int = FEAT, emb: int = 64, hidden: int = 128,
                 dropout: float = 0.2):
        super().__init__()
        self.person = nn.Sequential(nn.Linear(feat * 2, emb), nn.ReLU(), nn.Linear(emb, emb), nn.ReLU())
        self.gru = nn.GRU(emb * persons + emb, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, T, P, F) -> (B,) логиты
        pres = x[..., PRESENT:PRESENT + 1]
        prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
        prev_pres = torch.cat([torch.zeros_like(pres[:, :1]), pres[:, :-1]], 1)
        d = (x - prev) * pres * prev_pres                          # скорость, только если человек был и есть
        h = self.person(torch.cat([x, d], -1)) * pres              # (B, T, P, emb)
        z = torch.cat([h.flatten(2), h.max(2).values], -1)
        out, _ = self.gru(z)
        return self.head(out[:, -1]).squeeze(-1)
