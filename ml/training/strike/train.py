"""STRIKE_V1: GRU по скелету одного человека за 2 с -> «удар». Протокол — reports/eval/STRIKE_V1.md.

Метка у ролика NTU одна на 2–4 с, сам удар занимает меньше секунды. Поэтому ролик с ударом — «мешок» окон: учим среднее
двух самых похожих на удар. Все окна роликов без удара и записей MEVA — «не удар».

    python training/strike/train.py --name s1
Выход: runs/strike/<name>/{model.pt, log.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/strike")]

import data as D  # noqa: E402
from vision.rules.fall_model import FEAT, FLIP_PAIRS  # noqa: E402,F401

CACHE = ROOT / "data/processed/strike/windows"


def make_net(hidden: int = 96):
    import torch
    from torch import nn

    class StrikeNet(nn.Module):
        """Точки и их скорость -> двунаправленная GRU -> максимум по времени -> логит."""

        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(2 * FEAT, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.1))
            self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * hidden, 1))

        def forward(self, x):                                      # (B, 16, FEAT)
            seen = x[..., 1:2]
            both = seen.clone()
            both[:, 0] = 0
            both[:, 1:] *= seen[:, :-1]
            v = torch.zeros_like(x)
            v[:, 1:] = (x[:, 1:] - x[:, :-1]) * both[:, 1:]         # скорость, только если человек виден на обоих кадрах
            h, _ = self.gru(self.inp(torch.cat([x, 4 * v], -1)))
            return self.head(torch.cat([h.amax(1), h.mean(1)], -1)).squeeze(-1)
    return StrikeNet()


def cached(kind: str, files: list[Path], stride: int):
    """Окна списка роликов одним файлом. -> X, номер ролика, время, трек."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{kind}_{len(files)}_s{stride}.npz"
    if not f.exists():
        X, V, T, I = [], [], [], []
        for n, p in enumerate(files):
            x, t, i = D.windows(p, stride)
            X.append(x), V.append(np.full(len(x), n)), T.append(t), I.append(i)
        np.savez(f, X=np.concatenate(X), V=np.concatenate(V), T=np.concatenate(T), I=np.concatenate(I))
    with np.load(f) as z:
        return z["X"], z["V"], z["T"], z["I"]


def view(x, g):
    """Рецепт 2: камера сверху и под углом — поворот скелета в кадре до ±30°, сжатие по высоте до 0.4, низ мельче верха;
    удар быстрее или медленнее (0.6–1.5). Настоящий поворот камеры по точкам на плоскости не восстановить, это приближение."""
    import torch

    n, dev = len(x), x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=g)      # noqa: E731
    speed = 0.6 + 0.9 * r(n)
    idx = (15 - (15 - torch.arange(16, device=dev))[None] * speed[:, None]).round().long()
    ok = (idx >= 0).float()
    x = torch.gather(x, 1, idx.clamp(min=0)[..., None].expand(-1, -1, x.shape[2])) * ok[..., None]
    k = x[..., 7:].reshape(n, 16, 17, 3)
    vis = (k[..., 2] > 0).float()
    a, sq, key = (r(n) - 0.5) * 1.05, 0.4 + 0.7 * r(n), 0.5 * r(n)
    px = k[..., 0] * (1 - key[:, None, None] * k[..., 1].clamp(-1, 1))
    py = k[..., 1] * sq[:, None, None]
    c, s = torch.cos(a)[:, None, None], torch.sin(a)[:, None, None]
    q = torch.stack([(c * px - s * py) * vis, (s * px + c * py) * vis, k[..., 2]], -1)
    cx, cy = x[..., 2], x[..., 3] * sq[:, None]
    c, s = c[..., 0], s[..., 0]
    has = x[..., :1]
    # рамка — по повёрнутым точкам, где скелет есть; иначе прежняя, сжатая по высоте
    big = 1e3 * (1 - vis)
    x0, x1 = (q[..., 0] + big).amin(2), (q[..., 0] - big).amax(2)
    y0, y1 = (q[..., 1] + big).amin(2), (q[..., 1] - big).amax(2)
    good = vis.sum(2) >= 6
    w = torch.where(good, (x1 - x0).clamp(min=.05) * 1.15, x[..., 4])
    h = torch.where(good, (y1 - y0).clamp(min=.05) * 1.15, x[..., 5] * sq[:, None])
    box = torch.stack([torch.where(good, (x0 + x1) / 2, c * cx - s * cy), torch.where(good, (y0 + y1) / 2, s * cx + c * cy), w, h,
                       torch.log(w.clamp(min=.02) / h.clamp(min=.02))], -1) * has
    # window_features меряет всё от первой видимой рамки — приводим к тому же виду
    first = has[..., 0].argmax(1)
    b0 = box[torch.arange(n, device=dev), first]
    rh = b0[:, 3].clamp(min=.05)[:, None]
    box[..., 0] = (box[..., 0] - b0[:, :1]) / rh * has[..., 0]
    box[..., 1] = (box[..., 1] - b0[:, 1:2]) / rh * has[..., 0]
    box[..., 2:4] = box[..., 2:4] / rh[..., None]
    q[..., 0] = (q[..., 0] - b0[:, 0, None, None]) / rh[..., None] * vis
    q[..., 1] = (q[..., 1] - b0[:, 1, None, None]) / rh[..., None] * vis
    return torch.cat([x[..., :2], box, q.reshape(n, 16, 51)], -1)


def augment(x, g, legs: float):
    """Зеркало, наклон и сжатие кадра (камера под потолком), дрожание точек, пропавшие точки и кадры, закрытые ноги."""
    import torch

    n, dev = len(x), x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=g)      # noqa: E731
    x = x.clone()
    k = x[..., 7:].reshape(n, 16, 17, 3)
    m = r(n) < 0.5
    perm = torch.arange(17, device=dev)
    for a, b in FLIP_PAIRS:
        perm[a], perm[b] = b, a
    k[m] = k[m][:, :, perm]
    sgn = torch.where(m, -1.0, 1.0)
    x[..., 2] *= sgn[:, None]
    k[..., 0] *= sgn[:, None, None]
    sx, sy, sh = 0.75 + 0.5 * r(n), 0.6 + 0.55 * r(n), 0.5 * (r(n) - 0.5)
    px, py = k[..., 0].clone(), k[..., 1].clone()
    ok = (k[..., 2] > 0).float()
    k[..., 0] = (px * sx[:, None, None] + py * sh[:, None, None] * 0.5) * ok
    k[..., 1] = (py * sy[:, None, None] + px * sh[:, None, None]) * ok
    x[..., 2] *= sx[:, None]
    x[..., 3] *= sy[:, None]
    x[..., 4] *= sx[:, None]
    x[..., 5] *= sy[:, None]
    x[..., 6] = torch.where(x[..., 0] > 0, x[..., 6] + torch.log(sx / sy)[:, None], x[..., 6])
    noise = torch.randn(k[..., :2].shape, device=dev, generator=g) * (0.02 * r(n))[:, None, None, None]
    k[..., :2] += noise * ok[..., None]
    k *= (r(n, 16, 17, 1) > 0.05).float()
    hide = (r(n) < legs)[:, None, None, None]
    low = torch.zeros(17, device=dev)
    low[13:] = 1                                                    # колени и ступни закрыты партой
    k *= 1 - hide * low[None, None, :, None]
    x = torch.cat([x[..., :7], k.reshape(n, 16, 51)], -1)
    x *= (r(n, 16, 1) > 0.05).float()
    return x


def auc(p, y):
    o = np.argsort(p, kind="stable")
    rk = np.empty(len(o))
    rk[o] = np.arange(1, len(o) + 1)
    a, b = int(y.sum()), int((1 - y).sum())
    return float((rk[y == 1].sum() - a * (a + 1) / 2) / max(a * b, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=150, help="шагов в эпохе")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--legs", type=float, default=0.1, help="доля окон с закрытыми ногами")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", action="store_true", help="рецепт 2: приближение камеры сверху")
    ap.add_argument("--no-meva", action="store_true")
    a = ap.parse_args()
    import torch

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    files = sorted(D.POSES.glob("*.npz"))
    val_p = D.val_people()
    tr = [f for f in files if D.person(f.stem) not in val_p]
    va = [f for f in files if D.person(f.stem) in val_p]
    Xt, Vt, _, _ = cached("ntu_train", tr, 2)
    Xv, Vv, _, _ = cached("ntu_val", va, 1)
    Xm, *_ = cached("meva_train2", D.meva(D.TRAIN_CAMS), 4)
    Xd, Vd, Td, Id = cached("meva_dev2", D.meva(D.DEV_CAMS), 2)
    yt, yv = (np.array([D.action(f.stem) == 24 for f in fs]) for fs in (tr, va))
    print(f"NTU train {len(tr)} роликов ({yt.sum()} ударов), val {len(va)} ({yv.sum()}); окна: {len(Xt)}, {len(Xv)}; "
          f"MEVA train {len(Xm)}, dev {len(Xd)}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(dev).manual_seed(a.seed)
    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    order = np.argsort(Vt, kind="stable")
    bounds = np.searchsorted(Vt[order], np.arange(len(tr) + 1))
    pos_bags = [order[bounds[i]:bounds[i + 1]] for i in np.flatnonzero(yt) if bounds[i + 1] > bounds[i]]
    neg = np.flatnonzero(~yt[Vt])
    w_m = np.ones(len(Xm))

    def score(X):
        net.eval()
        with torch.inference_mode():
            return np.concatenate([torch.sigmoid(net(torch.from_numpy(X[i:i + 4096].astype(np.float32)).to(dev))).cpu().numpy()
                                   for i in range(0, len(X), 4096)])
    dev_h = len(D.meva(D.DEV_CAMS)) / 12                           # ролики по 5 минут
    log, best = [], (-1.0, None)
    out = ROOT / "runs/strike" / a.name
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(1, a.epochs + 1):
        t0, tot = time.time(), 0.0
        if ep > 2 and not a.no_meva:                                # чаще показываем обычную жизнь, похожую на удар
            w_m = 0.05 + score(Xm)
        net.train()
        for _ in range(a.steps):
            bags = [pos_bags[i] for i in rng.integers(len(pos_bags), size=64)]
            own = torch.from_numpy(np.repeat(np.arange(64), [len(b) for b in bags])).to(dev)
            xs = [Xt[np.concatenate(bags)], Xt[rng.choice(neg, 256)]]
            if not a.no_meva:
                xs.append(Xm[rng.choice(len(Xm), 256, p=w_m / w_m.sum())])
            n0 = len(xs[0])
            x = torch.from_numpy(np.concatenate(xs).astype(np.float32)).to(dev)
            if a.view:                                              # половину окон оставляем как есть
                m = torch.rand(len(x), device=dev, generator=g) < 0.5
                x[m] = view(x[m], g)
            x = augment(x, g, a.legs)
            z = net(x)
            pos = torch.stack([z[:n0][own == i].topk(min(2, int((own == i).sum()))).values.mean() for i in range(64)])
            loss = bce(pos, torch.ones_like(pos)) + bce(z[n0:], torch.zeros_like(z[n0:]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            tot += float(loss.detach())
        pv = score(Xv)
        clip = np.array([pv[Vv == i].max(initial=0) for i in range(len(va))])
        pd = score(Xd)
        # порог: не больше 1 ложного в час на MEVA dev И не больше 5% обычных роликов NTU -> сколько ударов val выше него
        thr = next((t for t in np.r_[np.arange(.3, .99, .02), .99, .995, .999]
                    if sum(len(D.events(Td[Vd == i], Id[Vd == i], pd[Vd == i], t, hold=2)) for i in range(Vd.max() + 1)) <= dev_h), 1.0)
        thr = max(thr, float(np.quantile(clip[~yv], 0.95)))
        rec = float((clip[yv] >= thr).mean())
        fp = float((clip[~yv] >= thr).mean())
        log.append({"ep": ep, "loss": round(tot / a.steps, 4), "auc": round(auc(clip, yv.astype(float)), 4), "thr": round(float(thr), 3),
                    "recall": round(rec, 3), "ntu_fp": round(fp, 4)})
        print(log[-1], f"{time.time() - t0:.0f} с", flush=True)
        if rec >= best[0]:
            best = (rec, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep, float(thr))
    torch.save({"state_dict": best[1], "arch": "StrikeNet", "epoch": best[2], "thr": best[3], "args": vars(a)}, out / "model.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"лучшая эпоха {best[2]}: порог {best[3]:.3f}, найдено на val {best[0]:.3f} -> {out / 'model.pt'}")


if __name__ == "__main__":
    main()
