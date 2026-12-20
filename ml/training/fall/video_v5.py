"""FALL_V5, кандидат Б: видео-модель по кропу человека (Swin3D-T Kinetics-400, заморожена, + обучаемая голова).

Окно 2 с (16 кадров, 8 к/с) одного трека; кроп — один неподвижный квадрат вокруг всех рамок трека за окно, чтобы
движение вниз было видно. Полное дообучение не пробуем: в драке оно заучивало обстановку (ml/CLAUDE.md 3.2).
Метки, фолды и правило — те же, что у скелетной модели (data_v5.py, train_v5.py, sim_v5.py): сравнение честное.

    python training/fall/video_v5.py feats --gate v5_a      # признаки: каждый 3-й кадр; MEVA — только окна,
                                                            # где скелетная P(падает) >= 0.2, и редкий фон
    python training/fall/video_v5.py train --name v5_b --gate v5_a
Выход: data/processed/fall/swin_v5/<id>.npz; runs/fall/<name>/oof.npz — как у train_v5.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime

import cv2
import numpy as np

from data_v5 import FALL, ROOT, load_trace, masks, read, segments
from train_v5 import FOLDS, assign_folds

FRAMES = ROOT / "data/processed/fall/frames_v5"
OUT = ROOT / "data/processed/fall/swin_v5"
STEP, T, SIDE = 3, 16, 224


def gate_table(name: str) -> dict[str, dict]:
    z = np.load(ROOT / "runs/fall" / name / "oof.npz")
    ids, out = list(z["video_ids"]), {}
    hot = z["probs"][:, 1] >= 0.2
    for v, f, t in zip(z["vid"][hot], z["fi"][hot], z["tid"][hot]):
        out.setdefault(ids[v], set()).add((int(f), int(t)))
    return out


def windows(tr, pick):
    """[(строка записи, fi, (x1, y1, x2, y2) в долях ширины/высоты)]"""
    w, h = tr["wh"]
    out = []
    for i in pick:
        f, t = tr["fi"][i], tr["tid"][i]
        b = tr["bbox"][(tr["tid"] == t) & (tr["fi"] > f - T) & (tr["fi"] <= f)]
        x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        r = max(x2 - x1, y2 - y1, 24) * 1.15 / 2
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        out.append((i, int(f), ((cx - r) / w, (cy - r) / h, (cx + r) / w, (cy + r) / h)))
    return out


def clip(ims, f, box):
    """16 кадров (до начала ролика — первый кадр), квадрат с полями серого цвета -> (16, 224, 224, 3) RGB."""
    H, W = ims[0].shape[:2]
    x1, y1, x2, y2 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
    side = max(x2 - x1, y2 - y1, 8)
    out = np.full((T, SIDE, SIDE, 3), 114, np.uint8)
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x1 + side, W), min(y1 + side, H)
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return out
    k = SIDE / side
    dx, dy = int((cx1 - x1) * k), int((cy1 - y1) * k)
    for j in range(T):
        c = cv2.resize(ims[max(0, f - T + 1 + j)][cy1:cy2, cx1:cx2], None, fx=k, fy=k)
        c = c[:SIDE - dy, :SIDE - dx]
        out[j, dy:dy + c.shape[0], dx:dx + c.shape[1]] = c[:, :, ::-1]
    return out


def feats(a) -> None:
    import torch
    from torchvision.models.video import Swin3D_T_Weights, swin3d_t
    net = swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1)
    net.head = torch.nn.Identity()
    net = net.cuda().eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    gate = gate_table(a.gate)
    rows = [r for r in read() if r.role in ("dev", "train") and not (OUT / f"{r.video_id}.npz").exists()
            and (FRAMES / f"{r.video_id}.npz").exists()]
    t0, n_win = time.monotonic(), 0
    print(f"роликов {len(rows)}", flush=True)
    for n, r in enumerate(rows):
        tr = load_trace(r.video_id)
        fi = tr["fi"]
        pick = np.flatnonzero(fi % STEP == 0)
        if r.source == "meva":
            g = gate.get(r.video_id, set())
            pick = np.asarray([i for i in pick if (int(fi[i]), int(tr["tid"][i])) in g or (fi[i] % 120 == 0)], np.int64)
        X = np.zeros((len(pick), 768), np.float16)
        if len(pick):
            with np.load(FRAMES / f"{r.video_id}.npz") as z:
                data, off = z["data"], z["off"]
            need = sorted({max(0, f - T + 1 + j) for f in set(fi[pick].tolist()) for j in range(T)})
            ims = {k: cv2.imdecode(data[off[k]:off[k + 1]], 1) for k in need} if r.source != "meva" else None
            win = windows(tr, pick)
            for s in range(0, len(win), a.batch):
                part = win[s:s + a.batch]
                if ims is None:                              # длинные ролики: кадры только под эту пачку
                    ks = {max(0, f - T + 1 + j) for _, f, _ in part for j in range(T)}
                    fr = {k: cv2.imdecode(data[off[k]:off[k + 1]], 1) for k in ks}
                else:
                    fr = ims
                fr = {0: next(iter(fr.values())), **fr}
                x = np.stack([clip(fr, f, b) for _, f, b in part])
                x = torch.from_numpy(x).cuda().permute(0, 4, 1, 2, 3).float().div_(255).sub_(mean).div_(std)
                with torch.no_grad():
                    X[s:s + len(part)] = net(x.half()).float().cpu().numpy()
        np.savez(OUT / f"{r.video_id}.npz", X=X, row=pick)
        n_win += len(pick)
        if n % 100 == 0:
            el = time.monotonic() - t0
            print(f"ход: {n + 1}/{len(rows)}, окон {n_win}, {el / 60:.1f} мин", flush=True)
    print("ГОТОВО", flush=True)


def train(a) -> None:
    import torch
    rows = [r for r in read() if r.role in ("dev", "train") and (OUT / f"{r.video_id}.npz").exists()]
    segs = segments(rows)
    folds = assign_folds([r for r in read() if r.role == "dev" and (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()])
    fold = np.asarray([folds[r.group] if r.role == "dev" else -1 for r in rows])
    X, y, vid, rowi = [], [], [], []
    for n, r in enumerate(rows):
        z = np.load(OUT / f"{r.video_id}.npz")
        tr = load_trace(r.video_id)
        X.append(z["X"]); vid.append(np.full(len(z["X"]), n)); rowi.append(z["row"])
        y.append(masks(r, tr, segs)[tr["fi"][z["row"]]])
    X, y, vid, rowi = np.concatenate(X).astype(np.float32), np.concatenate(y), np.concatenate(vid), np.concatenate(rowi)
    src = np.asarray([r.source for r in rows])[vid]
    mu, sd = X.mean(0), X.std(0) + 1e-3
    X = (X - mu) / sd
    allowed = torch.tensor([[(m >> c) & 1 for c in range(3)] for m in range(8)], dtype=torch.float32, device="cuda")
    Xt, yt = torch.from_numpy(X).cuda(), torch.from_numpy(y.astype(np.int64)).cuda()
    probs, nets = np.zeros((len(X), 3), np.float32), []
    for k in range(FOLDS):
        torch.manual_seed(a.seed + k)
        rng = np.random.default_rng(a.seed + k)
        tr_i = np.flatnonzero((y > 0) & (fold[vid] != k) & ((src != "hare") | (not a.no_hare)))
        net = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(768, 128), torch.nn.ReLU(),
                                  torch.nn.Dropout(0.3), torch.nn.Linear(128, 3)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        key = np.asarray([f"{s}{m}" for s, m in zip(src[tr_i], y[tr_i])])
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        w = (1 / np.sqrt(cnt))[inv]
        w /= w.sum()
        for ep in range(a.epochs):
            net.train()
            order = torch.from_numpy(rng.choice(tr_i, len(tr_i), p=w)).cuda()
            for i in range(0, len(order), 512):
                j = order[i:i + 512]
                p = torch.softmax(net(Xt[j] + 0.1 * torch.randn_like(Xt[j])), 1)
                loss = -torch.log((p * allowed[yt[j]]).sum(1) + 1e-6).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        nets.append(net)
        te = np.flatnonzero(fold[vid] == k)
        with torch.no_grad():
            probs[te] = torch.softmax(net(Xt[te]), 1).cpu().numpy()
    if a.no_hare:
        te = np.flatnonzero((src == "hare") & (fold[vid] >= 0))
        with torch.no_grad():
            probs[te] = np.mean([torch.softmax(n(Xt[te]), 1).cpu().numpy() for n in nets], 0)
    P, V, F, TT = [], [], [], []                              # между оценками держим последнюю (до STEP кадров)
    for n, r in enumerate(rows):
        if r.role != "dev":
            continue
        tr, k = load_trace(r.video_id), np.flatnonzero(vid == n)
        full = np.tile(np.float32([1, 0, 0]), (len(tr["fi"]), 1))
        last = {}
        have = dict(zip(rowi[k].tolist(), k.tolist()))
        for i in range(len(full)):
            t = int(tr["tid"][i])
            if i in have:
                last[t] = (int(tr["fi"][i]), probs[have[i]])
            if t in last and tr["fi"][i] - last[t][0] < STEP + 2:
                full[i] = last[t][1]
        P.append(full); V.append(np.full(len(full), n, np.int32)); F.append(tr["fi"]); TT.append(tr["tid"])
    out = ROOT / "runs/fall" / a.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "oof.npz", probs=np.concatenate(P), vid=np.concatenate(V), fi=np.concatenate(F),
                        tid=np.concatenate(TT), video_ids=np.asarray([r.video_id for r in rows]), repaired=True)
    w = ROOT / "weights/fall" / f"{a.name}.pt"
    cfg = {"name": a.name, "backbone": "swin3d_t K400", "window_s": 2.0, "steps": T, "seed": a.seed, "epochs": a.epochs,
           "no_hare": a.no_hare, "date": datetime.now().isoformat(timespec="seconds"), "model": "video"}
    torch.save({"state_dicts": [{k: v.cpu() for k, v in n.state_dict().items()} for n in nets], "mu": mu, "sd": sd,
                "config": cfg}, w)
    with (ROOT / "reports/experiments_fall.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([a.name, cfg["date"], "FALL_V5 (swin_v5)", json.dumps(cfg, ensure_ascii=False),
                                 w.relative_to(ROOT).as_posix(), (out / "oof.npz").relative_to(ROOT).as_posix()])
    print(f"окон {len(X)}, «падает» {int((y == FALL).sum())} -> {w}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["feats", "train"])
    p.add_argument("--name", default="v5_b")
    p.add_argument("--gate", default="v5_a")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-hare", action="store_true")
    a = p.parse_args()
    feats(a) if a.mode == "feats" else train(a)


if __name__ == "__main__":
    main()
