"""STRIKE_V1, рецепт 3: 3D-скелет -> случайная камера под потолком -> те же признаки, что window_features.

Мир как у Kinect: метры, y вверх, правая тройка. 25 точек Kinect -> 17 точек COCO, как отдаёт YOLO-pose.
"""
from __future__ import annotations

import math

import torch

# COCO: нос, глаза, уши (считаем от головы), плечи, локти, кисти, таз, колени, ступни; левый — левый самого человека
KINECT = [4, 8, 5, 9, 6, 10, 12, 16, 13, 17, 14, 18]
STEPS, FPS15 = 16, 15


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-4)


def coco(p):
    """(..., 25, 3) -> (..., 17, 3)."""
    up = _unit(p[..., 3, :] - p[..., 2, :])                                    # шея -> голова
    left = _unit(p[..., 4, :] - p[..., 8, :])
    fwd = _unit(torch.linalg.cross(left, up, dim=-1))
    h = p[..., 3, :]
    face = [h + .10 * fwd, h + .08 * fwd + .03 * left + .03 * up, h + .08 * fwd - .03 * left + .03 * up, h + .07 * left, h - .07 * left]
    return torch.cat([torch.stack(face, -2), p[..., KINECT, :]], -2)


def cameras(n: int, g, dev, ceiling: float = 0.75):
    """Параметры n камер: высота, расстояние, поворот вокруг человека, куда смотрит, наклон, бочка объектива."""
    r = lambda: torch.rand(n, device=dev, generator=g)                         # noqa: E731
    top = r() < ceiling
    H = torch.where(top, 2.2 + 1.8 * r(), 1.1 + 1.1 * r())
    D = torch.exp(math.log(1.5) + r() * math.log(6.0))                         # 1.5–9 м
    a, aim, da = 2 * math.pi * r(), 0.3 + 1.2 * r(), (r() - .5) * 1.2           # человек до ±34° в стороне от центра кадра
    return torch.stack([H, D, a, aim, da, (r() - .5) * .17, .15 * r()], -1)


def project(p, cam):
    """p (n, T, J, 3) в метрах от точки пола под человеком. -> (n, T, J, 2), глубина. Кадр: x вправо, y вниз."""
    H, D, a, aim, da, roll, k = (c[:, None, None] for c in cam.unbind(-1))
    zero = torch.zeros_like(H)
    C = torch.stack([D * a.cos(), H, D * a.sin()], -1)
    look = torch.stack([-(a + da).cos() * D, aim - H, -(a + da).sin() * D], -1)
    f = _unit(look)
    right = _unit(torch.linalg.cross(f, torch.stack([zero, zero + 1, zero], -1).expand_as(f), dim=-1))
    up = torch.linalg.cross(right, f, dim=-1)
    q = p - C
    z = (q * f).sum(-1).clamp(min=.3)
    x, y = (q * right).sum(-1) / z, -(q * up).sum(-1) / z
    x, y = roll.cos() * x - roll.sin() * y, roll.sin() * x + roll.cos() * y
    s = 1 - k * (x * x + y * y).clamp(max=2)
    return torch.stack([x * s, y * s], -1), z


def windows3d(xyz, start, length, end_s, speed, cam, conf, g=None):
    """Окна по 2 с, 8 кадр/с. xyz (кадры, 25, 3) — весь массив; start, length, end_s, speed — на окно; conf (n, 16, 17) с настоящих
    камер, отрицательное значение — кадр без скелета. g — дрожание точек; None — без него. -> (n, 16, 58)."""
    n, dev = len(start), xyz.device
    k = torch.arange(STEPS, device=dev)[None]
    i = ((end_s[:, None] - (STEPS - 1 - k) * 0.125 * speed[:, None]) * FPS15).round().long()
    seen = (i >= 0) & (i < length[:, None])
    p = xyz[start[:, None] + i.clamp(min=0).minimum(length[:, None] - 1)].float()
    m = seen[..., None].float()
    base = (p[:, :, [12, 16]].mean(2) * m).sum(1) / m.sum(1).clamp(min=1)
    feet = p[:, :, [14, 15, 18, 19], 1].amin(2).masked_fill(~seen, 9).amin(1)
    p = p - torch.stack([base[:, 0], feet, base[:, 2]], -1)[:, None, None]
    top = p[..., 3, :] + .12 * _unit(p[..., 3, :] - p[..., 2, :])
    q, z = project(torch.cat([coco(p), p, top[..., None, :]], 2), cam)
    kp, body, r = q[:, :, :17], q[:, :, 17:], .06 / z[:, :, 17:, None]         # толщина тела вокруг точек
    lo, hi = (body - r).amin(2), (body + r).amax(2)
    size = (hi - lo).clamp(min=1e-3)
    if g is not None:
        h = size[..., 1:2]
        lo, hi = (v + .015 * h * torch.randn(v.shape, device=dev, generator=g) for v in (lo, hi))
        size = (hi - lo).clamp(min=1e-3)
        amp = (.008 + .06 * (1 - conf.clamp(0, 1)) * torch.rand(n, 1, 1, device=dev, generator=g))[..., None]
        kp = kp + amp * h[:, :, None] * torch.randn(kp.shape, device=dev, generator=g)
    c = (lo + hi) / 2
    j = seen.float().argmax(1)
    row = torch.arange(n, device=dev)
    c0, h0 = c[row, j][:, None], size[row, j, 1][:, None, None]
    box = torch.cat([(c - c0) / h0, size / h0, torch.log(size[..., :1] / size[..., 1:])], -1) * m
    posed = (seen & (conf[..., 0] >= 0)).float()[..., None]
    kk = torch.cat([(kp - c0[:, :, None]) / h0[..., None], conf.clamp(min=0)[..., None]], -1).reshape(n, STEPS, 51) * posed
    return torch.cat([m, posed, box, kk], -1)
