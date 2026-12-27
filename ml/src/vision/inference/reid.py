"""Узнать того же человека по внешности: одежда, силуэт, вещи (REID_V1.md). Лица не нужны и не используются.

Только для правила object_taken: вещь взял хозяин или другой, если трекер потерял хозяина. Вектор живёт в памяти правила,
пока помнят вещь; в события, журнал и BE не попадает, между камерами не сравнивается.
Работает на процессоре: ~28 мс на человека, нужен редко — видеокарту не занимает.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def prepare(crop: np.ndarray) -> np.ndarray:
    x = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)


class PersonLook:
    """Рамка человека -> вектор длины 1; похожесть двух — скалярное произведение."""

    def __init__(self, weights: str):
        import torch
        from vision.inference.osnet_ain import osnet_ain_x1_0
        self.torch = torch
        torch.set_flush_denormal(True)                         # без этого на процессоре в 8 раз медленнее
        self.model = osnet_ain_x1_0()
        d = torch.load(weights, map_location="cpu", weights_only=True)
        d = {k.removeprefix("module."): v for k, v in d.get("state_dict", d).items() if "classifier" not in k}
        self.model.load_state_dict({**self.model.state_dict(), **d})
        self.model.eval()

    def __call__(self, image: np.ndarray, bbox) -> np.ndarray | None:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = (int(max(0, bbox[0])), int(max(0, bbox[1])), int(min(w, bbox[2])), int(min(h, bbox[3])))
        if x2 - x1 < 12 or y2 - y1 < 40:                       # слишком мелко — не судим
            return None
        with self.torch.inference_mode():
            f = self.model(self.torch.from_numpy(prepare(image[y1:y2, x1:x2])[None]))[0]
            return self.torch.nn.functional.normalize(f, dim=0).numpy()


@lru_cache(maxsize=2)
def load(weights: str) -> PersonLook | None:
    """Одна модель на узел. Нет весов — None: правило узнаёт хозяина по цвету одежды, как раньше."""
    return PersonLook(weights) if Path(weights).is_file() else None
