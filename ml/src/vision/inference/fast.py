"""YOLO без обвязки ultralytics: те же рамки и точки, но почти вдвое быстрее на пачке кадров.

Куда уходило время predict() на 4 кадрах (RTX 4060 Laptop, FALL_V5.md): сеть 10.6 мс из 20.4, остальное —
подготовка кадров (её детектор и поза делали каждый заново) и NMS по одному кадру с ожиданием видеокарты.
Здесь: TorchScript вместо слоёв на Python, одна подготовка на детектор, позу и огонь, одна пересылка с видеокарты
на всю пачку, NMS на CPU. Порядок действий и точность чисел — как у ultralytics: решения правил не меняются.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

NMS_IOU, MAX_DET = 0.5, 300              # как у predict() по умолчанию


def traced(backend, shape: tuple[int, int, int, int], warm=(1, 1, 2, 3, 4)):
    """AutoBackend ultralytics (слитые слои, нужная точность) -> TorchScript. Python при запуске слоёв не нужен."""
    import warnings

    import torch

    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            y = self.m(x)
            return y[0] if isinstance(y, (tuple, list)) else y

    # Без склейки операций: склеенные считают без промежуточных округлений FP16, и рамки сдвигаются на доли пикселя
    torch.jit.set_fusion_strategy([("STATIC", 0), ("DYNAMIC", 0)])
    x = torch.zeros(shape, device=backend.device, dtype=torch.float16 if backend.fp16 else torch.float32)
    head = backend.model.model[-1]
    was, head.dynamic = getattr(head, "dynamic", False), True  # сетка якорей — по размеру входа, а не записана в модель
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        try:
            net = torch.jit.freeze(torch.jit.trace(Net(backend.model).eval(), x, check_trace=False))
        finally:
            head.dynamic = was
        for n in warm:                                         # первые прогоны TorchScript медленные
            net(x[:1].expand(n, -1, -1, -1).contiguous())
    return net


class FastYolo:
    """images (BGR) -> [(N, 6 + доп.) float32: x1, y1, x2, y2, conf, cls, ...] в пикселях кадра."""

    _prepared = (None, None, None)       # (ключ, кадры, тензор) последней пачки: поза и огонь идут сразу за детектором

    _shared: dict = {}

    @classmethod
    def shared(cls, weights: str, *args) -> "FastYolo":
        """Одна копия на процесс: память TorchScript при пересоздании не возвращается (оценка пачками роликов)."""
        key = (str(weights), *args)
        if key not in cls._shared:
            from ultralytics import YOLO
            cls._shared[key] = cls(YOLO(weights), *args)
        return cls._shared[key]

    @classmethod
    def forget(cls) -> None:
        """Не держать последнюю пачку кадров (камеры выключены или меняются)."""
        cls._prepared = (None, None, None)

    def __init__(self, yolo, imgsz: int, conf: float, device, half: bool = True):
        import torch

        self._torch = torch
        fp16 = half and device != "cpu"
        yolo.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, conf=conf, device=device,
                     quantize=16 if fp16 else None, verbose=False)
        b = yolo.predictor.model
        self.device, self.dtype = b.device, torch.float16 if b.fp16 else torch.float32
        self.imgsz, self.stride, self.conf, self.nc = imgsz, b.stride, conf, len(b.names)
        self.kpt_shape = getattr(b, "kpt_shape", None)
        self.net = traced(b, (2, 3, imgsz, imgsz))

    def prepare(self, images: Sequence[np.ndarray]):
        from ultralytics.data.augment import LetterBox

        t, key = self._torch, (self.imgsz, self.stride, str(self.device), self.dtype)
        k, ims, x = FastYolo._prepared
        same = len({i.shape for i in images}) == 1
        if k == key:
            at = {id(im): i for i, im in enumerate(ims)}
            idx = [at.get(id(im)) for im in images]
            if idx == list(range(len(ims))):
                return x
            # часть пачки детектора (огонь смотрит кадры реже): поля вокруг кадра должны выйти теми же
            if None not in idx and same == (len({i.shape for i in ims}) == 1):
                return x[idx]
        box = LetterBox((self.imgsz, self.imgsz), auto=same, stride=self.stride)
        x = t.from_numpy(np.stack([box(image=i) for i in images])).to(self.device)
        x = x.permute(0, 3, 1, 2).contiguous().flip(1).to(self.dtype).div_(255)
        FastYolo._prepared = (key, list(images), x)
        return x

    def __call__(self, images: Sequence[np.ndarray], classes: Sequence[int] | None = None) -> list[np.ndarray]:
        from torchvision.ops import nms

        t = self._torch
        with t.inference_mode():
            x = self.prepare(images)
            shape = tuple(x.shape[2:])
            p = self.net(x)                                         # (кадров, 4 + классы + доп., якорей)
            i, j = t.nonzero(p[:, 4:4 + self.nc].amax(1) > self.conf, as_tuple=True)
            n = t.bincount(i, minlength=len(images))
            rows = p[i, :, j]                                                # строки идут по кадрам
            rows, n = rows.cpu(), n.cpu().tolist()
            out = []
            for im, r in zip(images, rows.split(n)):
                conf, cls = r[:, 4:4 + self.nc].max(1, keepdim=True)
                half = r[:, 2:4] / 2
                r = t.cat([r[:, :2] - half, r[:, :2] + half, conf, cls.float(), r[:, 4 + self.nc:]], 1)      # дальше float32
                if classes is not None:
                    r = r[(cls == t.as_tensor(list(classes))).any(1)]
                r = r[nms(r[:, :4] + r[:, 5:6] * 7680, r[:, 4], NMS_IOU)[:MAX_DET]]
                if len(r):
                    self._to_frame(r, shape, im.shape)
                out.append(r.numpy())
        return out

    def _to_frame(self, r, shape, frame) -> None:
        """Пиксели входа сети -> пиксели кадра, на месте. То же, что scale_boxes/scale_coords ultralytics."""
        h, w = frame[:2]
        gain = min(shape[0] / h, shape[1] / w)
        nh, nw = max(round(h * gain), 1), max(round(w * gain), 1)
        pads = round((shape[1] - nw) / 2 - 0.1), round((shape[0] - nh) / 2 - 0.1)
        step = self.kpt_shape[1] if self.kpt_shape else 1
        for axis, (pad, g, top) in enumerate(zip(pads, (nw / w, nh / h), (w, h))):
            cols = [axis, axis + 2] + (list(range(6 + axis, r.shape[1], step)) if self.kpt_shape else [])
            r[:, cols] = ((r[:, cols] - pad) / g).clamp(0, top)
