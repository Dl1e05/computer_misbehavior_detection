"""v8: вторая ступень — классификатор вырезки «ничего / дым / огонь» (ResNet-18, ImageNet) на вырезках build_crops.py.

Вес источника: на эпоху берём поровну трёх классов; внутри класса — поровну источников (корень из размера), чтобы
14 тыс. рамок D-Fire (пожары на улице) не забили маленький огонь в комнатах и ошибки на обычных камерах.

    python training/fire/v8/train_cls.py --name c1 [--arch resnet18] [--epochs 12]
Выход: runs/fire/v8/<name>/{best.pt, val.json}; строка в reports/experiments.csv. Пороги пишет select.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from vision.inference.fire import build_verifier  # noqa: E402

CROPS = ROOT / "data/processed/fire/v8/crops"
SRC_K, SRC = 3.0, 240                                      # вырезка с запасом
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


class Crops:
    """Все вырезки одним массивом jpg в памяти (~несколько сотен МБ), разжатие — на лету."""

    def __init__(self, val: bool, k: float, size: int, train: bool, exposure: bool = False):
        self.exposure = exposure
        self.jpg, self.y, self.src, self.det, self.ref, self.names = [], [], [], [], [], []
        for f in sorted(CROPS.glob("*.npz")):
            if f.name.endswith(".part.npz"):
                continue
            z = np.load(f)
            sel = np.where(z["val"] == val)[0]
            if not len(sel):
                continue
            name = f.stem.replace("_train", "").replace("_val", "")
            if name not in self.names:
                self.names.append(name)
            jpg, off = z["jpg"], z["off"]
            self.jpg += [jpg[off[i]:off[i + 1]].copy() for i in sel]
            self.y += z["y"][sel].tolist()
            self.det += z["det"][sel].tolist()
            self.ref += z["ref"][sel].tolist()
            self.src += [self.names.index(name)] * len(sel)
        self.y, self.src, self.det = np.array(self.y), np.array(self.src), np.array(self.det)
        self.k, self.size, self.train = k, size, train

    def __len__(self):
        return len(self.y)

    def weights(self) -> np.ndarray:
        w = np.zeros(len(self))
        for c in range(3):
            for s in range(len(self.names)):
                m = (self.y == c) & (self.src == s)
                if m.sum():
                    w[m] = 1 / np.sqrt(m.sum())            # сумма по источнику ~ sqrt(размера)
            w[self.y == c] /= w[self.y == c].sum()
        return w / w.sum()

    def get(self, i: int, seed: int) -> np.ndarray:
        im = cv2.imdecode(self.jpg[i], cv2.IMREAD_COLOR)
        k, dx, dy, rng = self.k, 0.0, 0.0, np.random.default_rng(seed)
        if self.train:
            k = self.k * np.exp(rng.uniform(-0.25, 0.25))
            dx, dy = rng.uniform(-0.12, 0.12, 2) * SRC / SRC_K
        side = SRC * min(k / SRC_K, 1.0)
        a = self.size / side
        m = np.float32([[a, 0, self.size / 2 - (SRC / 2 + dx) * a], [0, a, self.size / 2 - (SRC / 2 + dy) * a]])
        im = cv2.warpAffine(im, m, (self.size, self.size), borderMode=cv2.BORDER_CONSTANT, borderValue=(114,) * 3)
        if self.train:
            if rng.random() < 0.5:
                im = im[:, ::-1]
            if rng.random() < 0.3:                          # мутная камера / сильное сжатие
                f = rng.uniform(0.3, 0.8)
                im = cv2.resize(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (self.size,) * 2)
            if rng.random() < 0.3:
                im = cv2.imdecode(cv2.imencode(".jpg", im, [1, int(rng.uniform(25, 80))])[1], 1)
            x = im.astype(np.float32)
            x = x * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
            if self.exposure and rng.random() < 0.25:       # засветка: пламя ночью — белое пятно без цвета
                x = x * rng.uniform(1.5, 3.0)
            if rng.random() < (0.2 if self.exposure else 0.1):   # ночная съёмка без цвета
                x = np.repeat(np.clip(x, 0, 255).mean(2, keepdims=True), 3, 2)
            im = np.clip(x, 0, 255)
        x = (np.ascontiguousarray(im)[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
        return x.transpose(2, 0, 1)


def batches(d: Crops, order: np.ndarray, size: int, pool, seed: int):
    """Батчи в потоках одного процесса: дочерние процессы на Windows копируют весь набор, а памяти мало."""
    import torch

    def make(b):
        idx = order[b:b + size]
        x = np.stack([d.get(int(i), seed * 1_000_003 + b + n) for n, i in enumerate(idx)])
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(d.y[idx].astype(np.int64))
    queue = deque()
    for b in range(0, len(order), size):
        queue.append(pool.submit(make, b))
        if len(queue) >= 4:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


def metrics(p: np.ndarray, d: Crops) -> dict:
    """Доля найденных при 5% и 1% ошибок на «ничего» — по классам; для огня отдельно Home Fire."""
    out = {}
    for c, name in ((1, "smoke"), (2, "fire")):
        neg = np.sort(p[d.y == 0, c])
        pos = p[d.y == c, c]
        hf = p[(d.y == c) & (d.src == d.names.index("homefire")), c]
        for fpr in (0.05, 0.01):
            t = neg[min(int(len(neg) * (1 - fpr)), len(neg) - 1)]
            out[f"{name}_tpr@{fpr}"] = round(float((pos > t).mean()), 4)
            out[f"{name}_homefire@{fpr}"] = round(float((hf > t).mean()), 4)
    out["score"] = round(float(np.mean([v for k, v in out.items() if "homefire" in k] +
                                       [out["smoke_tpr@0.01"], out["fire_tpr@0.01"]])), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4, help="потоков подготовки батчей")
    ap.add_argument("--exposure", action="store_true", help="круг 2: засветка в аугментациях")
    ap.add_argument("--ema", type=float, default=0.0, help="круг 2: сохранять EMA последней эпохи, а не «лучшую»")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    import torch

    cv2.setNumThreads(0)
    torch.manual_seed(0)
    np.random.seed(0)
    tr, va = Crops(False, a.k, a.size, True, a.exposure), Crops(True, a.k, a.size, False)
    for n, d in (("train", tr), ("val", va)):
        print(n, {s: np.bincount(d.y[d.src == i], minlength=3).tolist() for i, s in enumerate(d.names)}, flush=True)
    n_ep = min(len(tr), 40000) // a.batch * a.batch
    w, rng, pool, steps = tr.weights(), np.random.default_rng(0), ThreadPoolExecutor(a.workers), n_ep // a.batch
    net = build_verifier(a.arch, pretrained=True).cuda()
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema),
                                              use_buffers=True) if a.ema else None
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps, pct_start=0.15)
    scaler, out = torch.amp.GradScaler("cuda"), ROOT / "runs/fire/v8" / a.name
    out.mkdir(parents=True, exist_ok=True)
    best, t0 = None, time.time()
    for ep in range(a.epochs):
        net.train()
        tot = 0.0
        for x, y in batches(tr, rng.choice(len(tr), n_ep, p=w), a.batch, pool, ep + 1):
            x, y = x.cuda(), y.cuda()
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(net(x), y, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update_parameters(net)
            tot += loss.item()
        net.eval()
        use = ema.module.eval() if ema else net
        with torch.no_grad(), torch.autocast("cuda"):
            p = np.concatenate([use(x.cuda()).float().softmax(1).cpu().numpy() 
                                for x, _ in batches(va, np.arange(len(va)), 256, pool, 0)])
        m = metrics(p, va)
        print(f"эпоха {ep + 1}: loss {tot / steps:.3f} {m}  {time.time() - t0:.0f} с", flush=True)
        if best is None or ema or m["score"] > best["score"]:
            best = {**m, "epoch": ep + 1}
            torch.save({"arch": a.arch, "state": {k: v.cpu() for k, v in use.state_dict().items()}, "size": a.size,
                        "k": a.k, "thr": {"smoke": 0.5, "fire": 0.5}}, out / "best.pt")
            np.savez(out / "val_probs.npz", p=p, y=va.y, src=np.array(va.names)[va.src], ref=np.array(va.ref), det=va.det)
    (out / "val.json").write_text(json.dumps(best, indent=1))
    with (ROOT / "reports/experiments.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([f"fire-v8-{a.name}", datetime.now().strftime("%Y-%m-%d %H:%M"), a.arch, "v8/crops",
                                 f"{len(tr)}+{len(va)}", json.dumps({k: getattr(a, k) for k in ("epochs", "size", "k", "batch", "lr", "exposure", "ema")}),
                                 best["epoch"], "", "", "", "", json.dumps(best), f"runs/fire/v8/{a.name}/best.pt",
                                 a.note or "вторая ступень: классификатор вырезки ничего/дым/огонь"])
    print("лучшее", best, flush=True)


if __name__ == "__main__":
    main()
