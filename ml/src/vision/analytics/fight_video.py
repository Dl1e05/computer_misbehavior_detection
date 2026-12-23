"""Драка, ступень 2 (M3): видео-модель (Kinetics-400, дообучена на RWF-2000) по кропу вокруг группы.

Архитектуры (ARCHS): r2plus1d_18 — кроп 112 (m3_v1, m3_v2); swin3d_t — кроп 224 (m3_v3). Какая — пишется в
чекпойнт (arch, input.size); старые чекпойнты без этих полей — r2plus1d_18 / 112.
Запускается не на каждом кадре: на эпизодах подозрения и при сканировании (правило fight). Кроп — одна функция
и для обучения, и для работы: квадрат вокруг общей рамки участников за последние 16 кадров (×1.5).

M3 J (FIGHT_UBI.md «M3 J»): голова на признаках Swin3D-T, к которым может быть добавлена оценка M3 1.0.0
(r2plus1d_18) по тому же кропу — «слияние» (чекпойнт с полем fuse; признак — fuse_feature).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

STEPS, SIZE, EXPAND = 16, 112, 1.5
MEAN = np.array([0.43216, 0.394666, 0.37645], np.float32)
STD = np.array([0.22803, 0.22145, 0.216989], np.float32)
# arch -> (размер кропа, mean, std) — как при предобучении на Kinetics (torchvision weights.transforms())
ARCHS = {
    "r2plus1d_18": (112, MEAN, STD),
    "swin3d_t": (224, np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)),
}


def crop_box(window, group: list[int], frame_wh: tuple[int, int], steps: int = STEPS,
             expand: float = EXPAND) -> tuple[int, int, int, int] | None:
    """Квадрат вокруг участников группы за последние steps кадров, в пикселях кадра (в его границах)."""
    boxes = [f.boxes[t] for f in window[-steps:] for t in group if t in f.boxes]
    if not boxes:
        return None
    b = np.asarray(boxes, np.float32)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    w, h = frame_wh
    side = min(max(x1 - x0, y1 - y0) * expand, w, h)
    cx = min(max((x0 + x1) / 2, side / 2), w - side / 2)
    cy = min(max((y0 + y1) / 2, side / 2), h - side / 2)
    return int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)


def cut(images: list[np.ndarray], box, size: int = SIZE, steps: int = STEPS) -> np.ndarray:
    """Кадры (BGR) + квадрат -> uint8 (steps, size, size, 3) RGB; короткое окно дополняется первым кадром."""
    x0, y0, x1, y1 = box
    out = [cv2.resize(im[max(y0, 0):y1, max(x0, 0):x1], (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
           for im in images[-steps:]]
    while len(out) < steps:
        out.insert(0, out[0])
    return np.ascontiguousarray(np.stack(out))


def full_frame(images: list[np.ndarray], size: int = SIZE, steps: int = STEPS) -> np.ndarray:
    """Весь кадр, вписанный в квадрат (для обучения на роликах, где группы не видно)."""
    h, w = images[0].shape[:2]
    side = max(h, w)
    pad = [cv2.copyMakeBorder(im, (side - h) // 2, side - h - (side - h) // 2, (side - w) // 2,
                              side - w - (side - w) // 2, cv2.BORDER_CONSTANT) for im in images]
    return cut(pad, (0, 0, side, side), size, steps)


def to_input(clip_uint8: np.ndarray, arch: str = "r2plus1d_18") -> np.ndarray:
    """(T, H, W, 3) uint8 RGB -> (3, T, H, W) float32, нормировка как при предобучении arch."""
    _, mean, std = ARCHS[arch]
    x = (clip_uint8.astype(np.float32) / 255.0 - mean) / std
    return np.ascontiguousarray(x.transpose(3, 0, 1, 2))


def build_model(pretrained: bool = False, arch: str = "r2plus1d_18", head_hidden: int = 0):
    """head_hidden > 0 — голова MLP (признаки -> head_hidden -> 2), только для swin3d_t (m3_v5)."""
    from torch import nn
    from torchvision.models import video as tv

    if arch == "r2plus1d_18":
        m = tv.r2plus1d_18(weights=tv.R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)              # 0 — не драка, 1 — драка
    elif arch == "swin3d_t":
        m = tv.swin3d_t(weights=tv.Swin3D_T_Weights.KINETICS400_V1 if pretrained else None)
        m.head = make_head(m.head.in_features, head_hidden)
    else:
        raise ValueError(f"M3: нет архитектуры {arch} (есть: {', '.join(ARCHS)})")
    return m


def make_head(n_in: int, hidden: int = 0):
    """Последний слой: линейный (hidden 0) или MLP n_in -> hidden -> 2 (train_head.py учит его на кэше признаков)."""
    from torch import nn

    if not hidden:
        return nn.Linear(n_in, 2)
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, 2))


def head(model):
    """Последний слой (этап 1 обучения — только он)."""
    return model.fc if hasattr(model, "fc") else model.head


def fuse_feature(p: float) -> float:
    """Оценка M3 1.0.0 -> признак для головы J: логит, обрезанный до [-8, 8], / 4 (одна функция и в обучении)."""
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(np.clip(np.log(p / (1 - p)), -8.0, 8.0) / 4.0)


class VideoFightScorer:
    """score = вероятность драки по кропу группы. Кадры окна — FrameObs.image (уменьшенные, FrameObs.scale).

    Чекпойнт с полем fuse (M3 J): Swin3D-T без головы (признаки 768) + оценка модели fuse["weights"] по тому же
    окну -> голова head_state (вход head_in = 769); J2 — head_states (ансамбль, среднее вероятностей). Без fuse —
    обычная модель (вход — кадры, выход — 2 класса).
    """
    needs_images = True

    def __init__(self, weights: str, device: str | int = 0, half: bool = True):
        import torch
        from torch import nn

        dev = torch.device(f"cuda:{device}" if isinstance(device, int) and torch.cuda.is_available()
                           else ("cpu" if device == "cpu" or not torch.cuda.is_available() else device))
        ck = torch.load(weights, map_location=dev, weights_only=False)
        self.arch = ck.get("arch", "r2plus1d_18")
        self.size = int(ck.get("input", {}).get("size", ARCHS[self.arch][0]))
        self.fuse = None
        if ck.get("fuse"):                                 # путь — от папки ml/, если не найден от текущей
            fw = Path(ck["fuse"]["weights"])
            fw = fw if fw.is_absolute() or fw.exists() else Path(__file__).resolve().parents[3] / fw
            self.fuse = VideoFightScorer(str(fw), device, half)
        hidden = int(ck.get("head_hidden", 0))
        self.model = build_model(arch=self.arch, head_hidden=hidden).to(dev).eval()
        self.head, self.heads = None, []
        if self.fuse is not None:                         # J: признаки + оценка 1.0.0 -> своя голова
            self.model.head = nn.Identity()               # J2: head_states — ансамбль голов, вероятности усредняем
            for st in ck.get("head_states") or [ck["head_state"]]:
                h = make_head(int(ck["head_in"]), hidden).to(dev).eval()
                h.load_state_dict(st)
                self.heads.append(h)
            self.head = self.heads[0]
        self.model.load_state_dict(ck["state_dict"])
        self.half = half and dev.type == "cuda"
        if self.half:
            self.model.half()
        self.dev, self._torch = dev, torch
        self.space, self.last_features = Path(weights).stem, None     # вход головы последней оценки: для vision/feedback

    def clip(self, window, group: list[int]) -> np.ndarray | None:
        """Кроп группы за окно -> uint8 (16, size, size, 3) RGB; None, если кадров или людей мало."""
        frames = [f for f in window[-STEPS:] if f.image is not None]
        if len(frames) < STEPS // 2:
            return None
        s = frames[-1].scale
        h, w = frames[-1].image.shape[:2]
        scaled = [type(f)(f.ts, {t: tuple(v * s for v in b) for t, b in f.boxes.items()}) for f in frames]
        box = crop_box(scaled, group, (w, h))
        if box is None:
            return None
        return cut([f.image for f in frames], box, self.size)

    def score(self, window, group: list[int], window_s: float | None = None) -> float:
        self.last_features = None
        clip = self.clip(window, group)
        if clip is None:
            return 0.0
        if self.fuse is None:
            return self._prob(clip)
        return self._fused(self.features(clip), self.fuse.score(window, group, window_s))

    def score_full(self, window) -> float:
        """Весь кадр (вписан в квадрат) — для сканирования, когда кроп группы промахивается."""
        self.last_features = None
        frames = [f for f in window[-STEPS:] if f.image is not None]
        if len(frames) < STEPS // 2:
            return 0.0
        clip = full_frame([f.image for f in frames], self.size)
        if self.fuse is None:
            return self._prob(clip)
        return self._fused(self.features(clip), self.fuse.score_full(window))

    def _input(self, clip: np.ndarray):
        """to_input() + пачка из одного. На видеокарте нормирует она сама: на CPU это 20 мс на клип 224."""
        t = self._torch
        if self.dev.type != "cuda":
            return t.from_numpy(to_input(clip, self.arch)[None]).to(self.dev)
        _, mean, std = ARCHS[self.arch]
        mean, std = t.from_numpy(mean).to(self.dev), t.from_numpy(std).to(self.dev)
        x = t.from_numpy(clip).to(self.dev).float().div_(255).sub_(mean).div_(std)
        return x.permute(3, 0, 1, 2)[None].contiguous()

    def features(self, clip: np.ndarray) -> np.ndarray:
        """Признаки перед головой (только для модели без головы: J или трассировка)."""
        x = self._input(clip)
        with self._torch.no_grad():
            return self.model(x.half() if self.half else x).float().cpu().numpy()[0]

    def _fused(self, feats: np.ndarray, p_fuse: float) -> float:
        x = self.last_features = np.concatenate([feats, [fuse_feature(p_fuse)]]).astype(np.float32)
        xt = self._torch.from_numpy(x[None]).to(self.dev)
        with self._torch.no_grad():
            return float(np.mean([self._torch.softmax(h(xt), 1)[0, 1].item() for h in self.heads]))

    def _prob(self, clip: np.ndarray) -> float:
        x = self._input(clip)
        with self._torch.no_grad():
            p = self._torch.softmax(self.model(x.half() if self.half else x).float(), 1)
        return float(p[0, 1])
