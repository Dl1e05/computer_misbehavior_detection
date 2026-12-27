"""FALL_V5, кандидат А: скелетная модель FallNet на больших данных (HARE, Le2i, CAUCAFall, GMDCSA24, UR, MEVA).

Отличия от v3 (train_model.py): треки с поиском пропавшего (--raw — без него), метки-наборы (data_v5.py),
роли train (бывший fall_test_v2) — в обучении каждого фолда, но не в оценке.
5 фолдов по группам (человек / сцена / камера MEVA); каждый dev-ролик оценён моделью, которая его группу не видела.

    python training/fall/train_v5.py --name v5_a                    # все данные
    python training/fall/train_v5.py --name v5_a_nohare --no-hare   # «новая комната»: HARE только оцениваем
    python training/fall/train_v5.py --name v5_a_raw --raw          # без поиска пропавшего

Выход: weights/fall/<name>.pt, runs/fall/<name>/oof.npz, строка в reports/experiments_fall.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict, deque
from datetime import datetime

import numpy as np

from data_v5 import FALL, NOT_FALL, ROOT, load_trace, masks, read, segments
from train_model import augment
from vision.rules.fall_model import CLASSES, STEPS, WINDOW_S, make_net, window_features

FEATS = ROOT / "data/processed/fall/feat_v5"
FOLDS = 5


def features(vid: str, repaired: bool):
    """(X float16, fi, tid) всех окон ролика; кэш на диске."""
    f = FEATS / ("rep" if repaired else "raw") / f"{vid}.npy"
    tr = load_trace(vid, repaired)
    if tr is None:
        return None, None
    if f.exists():
        return tr, np.load(f, mmap_mode="r")
    hist: dict[int, deque] = defaultdict(deque)
    X = np.zeros((len(tr["fi"]), STEPS, 2 + 5 + 51), np.float16)
    for i in range(len(tr["fi"])):
        now, kp = float(tr["ts"][tr["fi"][i]]), tr["kp"][i]
        h = hist[int(tr["tid"][i])]
        h.append((now, tuple(tr["bbox"][i].tolist()), None if np.isnan(kp[0, 0]) else kp))
        while now - h[0][0] > WINDOW_S + 0.5:
            h.popleft()
        X[i] = window_features(h, now)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, X)
    return tr, X


def assign_folds(rows) -> dict[str, int]:
    """Группа целиком в одном фолде; внутри источника — жадно по числу роликов с падением, потом по длительности."""
    stat = defaultdict(lambda: [0, 0.0, ""])
    for r in rows:
        s = stat[r.group]
        s[0] += r.label == "positive"
        s[1] += r.duration_s
        s[2] = r.source
    out = {}
    for src in sorted({s[2] for s in stat.values()}):
        load = [[0, 0.0] for _ in range(FOLDS)]
        for g in sorted((g for g, s in stat.items() if s[2] == src), key=lambda g: (-stat[g][0], -stat[g][1], g)):
            k = min(range(FOLDS), key=lambda i: load[i])
            out[g] = k
            load[k][0] += stat[g][0]
            load[k][1] += stat[g][1]
    return out


def collect(rows, segs, repaired, seed=0):
    rng = np.random.default_rng(seed)
    X, y, vid = [], [], []
    for n, r in enumerate(rows):
        tr, x = features(r.video_id, repaired)
        if tr is None or not len(x):
            continue
        m = masks(r, tr, segs)[tr["fi"]]
        stride = {"meva": 8}.get(r.source, 3 if r.source == "hare" and r.cls != "Fall" else 1)
        keep = np.flatnonzero((m > 0) & ((m == FALL) | (rng.integers(0, stride, len(m)) == 0)))
        if len(keep):
            X.append(np.asarray(x[keep]))
            y.append(m[keep])
            vid.append(np.full(len(keep), n, np.int32))
    return np.concatenate(X), np.concatenate(y), np.concatenate(vid)


def train(X, y, src, a, seed, device, boost=None):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net(a.hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    allowed = torch.tensor([[(m >> c) & 1 for c in range(3)] for m in range(8)], dtype=torch.float32, device=device)
    key = np.asarray([f"{s}{m}" for s, m in zip(src, y)])           # баланс по источнику и метке
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w = (1.0 / np.sqrt(cnt))[inv]
    if boost is not None:                                           # train_safer.py: вес отдельных окон
        w = w * boost
    w /= w.sum()
    per_ep = min(len(X), a.per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (per_ep // a.batch))
    for _ in range(a.epochs):
        net.train()
        order = rng.choice(len(X), per_ep, p=w)
        for i in range(0, per_ep - a.batch + 1, a.batch):
            j = order[i:i + a.batch]
            xb = augment(X[j].astype(np.float32), rng)
            nokp = rng.random(len(xb)) < 0.1                         # скелета часто нет — учим и без него
            xb[nokp, :, 1] = 0
            xb[nokp, :, 7:] = 0
            p = torch.softmax(net(torch.from_numpy(xb.astype(np.float32)).to(device)), 1)
            loss = -torch.log((p * allowed[torch.from_numpy(y[j].astype(np.int64)).to(device)]).sum(1) + 1e-6).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def score(nets, x, device) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 8192):
            xb = torch.from_numpy(np.asarray(x[i:i + 8192], np.float32)).to(device)
            out.append((sum(torch.softmax(n(xb), 1) for n in nets) / len(nets)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--no-hare", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--per-epoch", type=int, default=100_000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [r for r in read() if r.role in ("dev", "train")]
    segs, rep, t0 = segments(rows), not a.raw, time.monotonic()
    folds = assign_folds([r for r in rows if r.role == "dev"])
    fold = np.asarray([folds[r.group] if r.role == "dev" else -1 for r in rows])
    X, y, vid = collect(rows, segs, rep)
    src = np.asarray([r.source for r in rows])[vid]
    use = np.ones(len(X), bool) if not a.no_hare else src != "hare"
    print(f"окон {len(X)} ({time.monotonic() - t0:.0f} с): " + ", ".join(
        f"{s}/{m} {int(((src == s) & (y == m)).sum())}" for s in np.unique(src) for m in (1, 2, 4, NOT_FALL)
        if ((src == s) & (y == m)).any()), flush=True)
    nets = []
    for k in range(FOLDS):
        tr = use & (fold[vid] != k)
        nets.append(train(X[tr], y[tr], src[tr], a, a.seed + k, device))
        print(f"  фолд {k}: {int(tr.sum())} окон, {time.monotonic() - t0:.0f} с", flush=True)
    del X
    P, V, F, T = [], [], [], []
    ids = [r.video_id for r in rows]
    for n, r in enumerate(rows):
        if r.role != "dev":
            continue
        tr, x = features(r.video_id, rep)
        if tr is None or not len(x):
            continue
        ens = nets if a.no_hare and r.source == "hare" else [nets[fold[n]]]
        P.append(score(ens, x, device))
        V.append(np.full(len(x), n, np.int32))
        F.append(tr["fi"])
        T.append(tr["tid"])
    out = ROOT / "runs/fall" / a.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "oof.npz", probs=np.concatenate(P), vid=np.concatenate(V), fi=np.concatenate(F),
                        tid=np.concatenate(T), video_ids=np.asarray(ids), repaired=rep)
    cfg = {**vars(a), "window_s": WINDOW_S, "steps": STEPS, "folds": FOLDS, "classes": list(CLASSES), "repair": rep,
           "trained_on": "FALL_V5 dev+train" + (" без HARE" if a.no_hare else ""),
           "date": datetime.now().isoformat(timespec="seconds")}
    w = ROOT / "weights/fall" / f"{a.name}.pt"
    if w.exists():
        raise SystemExit(f"{w} уже есть — другое --name")
    torch.save({"state_dicts": [{k: v.cpu() for k, v in n.state_dict().items()} for n in nets], "config": cfg}, w)
    with (ROOT / "reports/experiments_fall.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([a.name, cfg["date"], "FALL_V5 (trace_v5)", json.dumps(cfg, ensure_ascii=False),
                                 w.relative_to(ROOT).as_posix(), (out / "oof.npz").relative_to(ROOT).as_posix()])
    print(f"-> {w} ({time.monotonic() - t0:.0f} с)")


if __name__ == "__main__":
    main()
