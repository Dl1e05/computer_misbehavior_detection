"""Огонь и дым: отдельная YOLO26, веса — после обучения на D-Fire (Фаза 3.1).

Пока весов нет, FireDetector.available == False: правило огня выключается, и это
видно в статусе узла — остальной модуль работает дальше (не падает).

На выходе для каждого кадра — (N, 6): x1, y1, x2, y2, conf, cls в пикселях;
cls — индекс в self.names (у D-Fire: 0 smoke, 1 fire — проверено по разметке).

Вторая ступень (v8, reports/eval/FIRE_V8.md), по умолчанию выключена: YOLO только предлагает рамки, а маленький
классификатор смотрит на вырезку вокруг рамки и решает «огонь / дым / ничего». Работает только на найденных
рамках, поэтому на обычном кадре почти ничего не стоит. Включается параметром verifier (путь к весам).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from vision.inference.detector import boxes_to_array

VERIFIER_CLASSES = ("none", "smoke", "fire")


def crop_square(image: np.ndarray, box, size: int = 160, k: float = 2.0, min_side: int = 48) -> np.ndarray:
    """Квадрат со стороной k * (большая сторона рамки) вокруг её центра, size x size; за краем кадра — серое.

    Окружение нужно: по самой рамке фара и пламя похожи, а по месту (машина, рукав, лампа) — нет.
    """
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    side = max(k * max(x2 - x1, y2 - y1), min_side)
    m = np.float32([[size / side, 0, size / 2 - (x1 + x2) / 2 * size / side],
                    [0, size / side, size / 2 - (y1 + y2) / 2 * size / side]])
    interp = cv2.INTER_LINEAR
    if side > 2 * size:                            # сильное уменьшение: сначала ужимаем кусок, иначе рябь
        h, w = image.shape[:2]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        a, b = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        c, d = min(w, int(np.ceil(cx + side / 2))), min(h, int(np.ceil(cy + side / 2)))
        f = size / side
        part = image[b:d, a:c]
        if part.size:
            part = cv2.resize(part, (max(1, round((c - a) * f)), max(1, round((d - b) * f))), interpolation=cv2.INTER_AREA)
            out = np.full((size, size, 3), 114, np.uint8)
            ox, oy = round((a - (cx - side / 2)) * f), round((b - (cy - side / 2)) * f)
            ph, pw = min(part.shape[0], size - oy), min(part.shape[1], size - ox)
            out[oy:oy + ph, ox:ox + pw] = part[:ph, :pw]
            return out
    return cv2.warpAffine(image, m, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(114,) * 3)


def build_verifier(arch: str = "resnet18", pretrained: bool = False):
    import torch
    import torchvision

    net = getattr(torchvision.models, arch)(weights="DEFAULT" if pretrained else None)
    if hasattr(net, "fc"):
        net.fc = torch.nn.Linear(net.fc.in_features, len(VERIFIER_CLASSES))
    else:
        net.classifier[-1] = torch.nn.Linear(net.classifier[-1].in_features, len(VERIFIER_CLASSES))
    return net


class FireVerifier:
    """Классификатор вырезки. Веса — словарь {arch, state, size, k, thr: {smoke, fire}, fuse} (training/fire/v8/train_cls.py)."""

    def __init__(self, weights: str, device: int | str = 0, half: bool = True, thr: dict | None = None):
        import torch

        ck = torch.load(weights, map_location="cpu", weights_only=True)
        self.torch, self.size, self.k = torch, int(ck["size"]), float(ck["k"])
        self.thr = {**ck["thr"], **(thr or {})}
        self.fuse = bool(ck.get("fuse", False))    # оценка = среднее вероятности и уверенности YOLO
        self.device = torch.device("cpu" if device == "cpu" or not torch.cuda.is_available() else f"cuda:{device}")
        self.half = half and self.device.type == "cuda"
        net = build_verifier(ck["arch"])
        net.load_state_dict(ck["state"])
        self.net = net.eval().to(self.device)
        if self.half:
            self.net.half()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def probs(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """(N, 3): вероятности none / smoke / fire."""
        out = []
        for i in range(0, len(crops), 64):
            x = np.stack(crops[i:i + 64])[:, :, :, ::-1].copy()
            t = self.torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 255
            t = (t - self.mean) / self.std
            with self.torch.no_grad():
                out.append(self.net(t.half() if self.half else t).float().softmax(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(VERIFIER_CLASSES)), np.float32)

    def filter(self, images: Sequence[np.ndarray], dets: list[np.ndarray], names: dict[int, str]) -> list[np.ndarray]:
        """Оставляет рамки, которые классификатор подтвердил; conf рамки становится её новой оценкой."""
        where = [(i, j) for i, d in enumerate(dets) for j in range(len(d))]
        if not where:
            return dets
        p = self.probs([crop_square(images[i], dets[i][j], self.size, self.k) for i, j in where])
        keep: list[list[np.ndarray]] = [[] for _ in dets]
        for (i, j), q in zip(where, p):
            name = names.get(int(dets[i][j][5]), "")
            score = float(q[VERIFIER_CLASSES.index(name)]) if name in VERIFIER_CLASSES else 0.0
            if self.fuse:
                score = (score + float(dets[i][j][4])) / 2
            if score >= self.thr.get(name, 1.1):
                row = dets[i][j].copy()
                row[4] = score
                keep[i].append(row)
        return [np.array(k, np.float32).reshape(-1, 6) for k in keep]


class FireDetector:
    def __init__(self, weights: str = "weights/fire_yolo26n.pt", imgsz: int = 640,
                 conf: float = 0.25, device: int | str = 0, half: bool = True,
                 verifier: str = "", verifier_thr: dict | None = None, fast: bool = False):
        self.weights = weights
        self.verifier: FireVerifier | None = None
        self.model = None
        self.names: dict[int, str] = {}
        self.reason = ""
        if not Path(weights).exists():
            self.reason = f"нет весов {weights} (обучение — Фаза 3.1)"
            return
        if verifier and not Path(verifier).exists():    # без второй ступени модель-кандидат ложнит — лучше выключить
            self.reason = f"нет весов второй ступени {verifier}"
            return
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.names = dict(self.model.names)
        fp16 = half and device != "cpu"
        self.kw = dict(imgsz=imgsz, conf=conf, device=device,
                       quantize=16 if fp16 else None, verbose=False)
        self.fast = None
        if fast and device != "cpu":                 # те же рамки без обвязки ultralytics (inference/fast.py)
            from vision.inference.fast import FastYolo
            self.fast = FastYolo.shared(weights, imgsz, conf, device, half)
        if verifier:
            self.verifier = FireVerifier(verifier, device, half, verifier_thr)

    @property
    def available(self) -> bool:
        return self.model is not None

    @classmethod
    def from_config(cls, cfg: dict) -> "FireDetector":
        return cls(**cfg)

    def warmup(self, batch: int = 1) -> None:
        if self.available:
            self([np.zeros((480, 640, 3), dtype=np.uint8)] * batch)

    def __call__(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        if not self.available or not images:
            return [np.empty((0, 6), np.float32) for _ in images]
        out = (self.fast(images) if self.fast is not None
               else [boxes_to_array(r.boxes) for r in self.model.predict(list(images), **self.kw)])
        return self.verifier.filter(images, out, self.names) if self.verifier else out


class MockFireDetector:
    """Для тестов и демо: выдаёт заранее заданную последовательность рамок.

    script: список «прогонов», каждый — список рамок (x1, y1, x2, y2, conf, cls) в пикселях.
    Когда список кончился — дальше пусто.
    """

    def __init__(self, script: list[list[tuple]], names: dict[int, str] | None = None):
        self.script = list(script)
        self.names = names or {0: "smoke", 1: "fire"}
        self.reason = ""
        self.available = True

    def warmup(self, batch: int = 1) -> None:
        pass

    def __call__(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        out = []
        for _ in images:
            boxes = self.script.pop(0) if self.script else []
            out.append(np.array(boxes, dtype=np.float32).reshape(-1, 6))
        return out
