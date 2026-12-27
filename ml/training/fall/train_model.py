"""M4: модель падения по скелету одного трека (FALL_M4.md «Модель M4») — обучение только на dev.

Окна берутся из записи dev (training/fall/trace.py) тем же кодом, что в работе (FallModelRule.observe):
одно окно 2 с на каждый трек в каждом кадре. Метка окна — состояние человека в его последний момент:

  le2i, gmdcsa24  OmniFall по секундам: fall -> «падает»; fallen, lying -> «на полу»; остальное -> «обычное»
  urfall          метки авторов по кадрам: 0 (падает) в роликах падений -> «падает»; 1 (лежит) -> «на полу»
  meva            всё «обычное» (ложные в час)

Окна в пределах 0.25 с от смены метки не учим (граница размыта). 5 фолдов по группам (сцена Le2i, человек
GMDCSA24, запись UR, место MEVA) — жадно по числу окон «падает». Каждый ролик получает оценки модели,
которая его не видела (out-of-fold); по ним training/fall/select_model.py выбирает пороги правила.
Для test — ансамбль 5 моделей фолдов (среднее softmax).

    python training/fall/train_model.py --name m4_v1
    python training/fall/train_model.py --name m4_v2 --window-s 3 --steps 24

Выход: weights/fall/<name>.pt (5 фолдов + config), runs/fall/<name>/oof.npz, строка в reports/experiments_fall.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training" / "fall"))

from simulate import T0, load  # noqa: E402
from vision.eval.datasets import _omnifall_segments, _urfall_labels, read_manifest  # noqa: E402
from vision.rules.base import RuleContext  # noqa: E402
from vision.rules.fall_model import CLASSES, FEAT, STEPS, WINDOW_S, FallModelRule, flip_x, make_net  # noqa: E402

EDGE_S = 0.25
FOLDS = 5


# ---------------- метки ----------------

def omnifall_classes(ml: Path) -> dict[str, list[tuple[float, float, int]]]:
    """video_id -> [(start, end, класс модели)] — ключи как в datasets.le2i / gmdcsa24."""
    m = {1: 1, 2: 2, 6: 2}
    out = {}
    for key, segs in _omnifall_segments(ml, "le2i").items():
        scene, video = key.split("/")
        out[f"le2i-{scene.lower()}-{video.split('_')[1]}"] = [(s, e, m.get(lab, 0)) for s, e, lab in segs]
    for key, segs in _omnifall_segments(ml, "GMDCSA24").items():
        subj, kind, num = key.split("/")
        out[f"gmd-{subj.split('_')[1]}-{kind.lower()}-{num}"] = [(s, e, m.get(lab, 0)) for s, e, lab in segs]
    return out


def urfall_classes(ml: Path, rows) -> dict[str, list[tuple[float, float, int]]]:
    d = ml / "data" / "raw" / "urfall"
    labels = {**_urfall_labels(d / "urfall-cam0-falls.csv"), **_urfall_labels(d / "urfall-cam0-adls.csv")}
    out = {}
    for r in rows:
        if r.source != "urfall":
            continue
        seq = r.video_id.rsplit("-", 1)[0]
        fall = seq.startswith("fall")
        segs = []
        for fr, lab in labels.get(seq, []):
            c = (1 if fall else 0) if lab == 0 else (2 if lab == 1 else 0)
            segs.append(((fr - 1) / r.fps, fr / r.fps, c))
        out[r.video_id] = segs
    return out


def label_at(segs, t: float) -> int:
    """Класс в момент t (после конца разметки — последний: «продолжает лежать»), −1 у границы."""
    if not segs:
        return 0
    if t >= segs[-1][1]:
        return segs[-1][2]
    for i, (s, e, c) in enumerate(segs):
        if s <= t < e:
            near = [segs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(segs)
                    and abs(t - (s if j < i else e)) < EDGE_S and segs[j][2] != c]
            return -1 if near else c
    return 0


# ---------------- окна ----------------

def cache_path(window_s: float, steps: int) -> Path:
    return ROOT / "data" / "processed" / "fall" / f"windows_v1_{window_s:g}s{steps}.npz"


def build(rows, window_s: float = WINDOW_S, steps: int = STEPS) -> dict:
    """Окна всех треков dev тем же кодом, что в правиле. Кэш на диске."""
    CACHE = cache_path(window_s, steps)
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    segs = {**omnifall_classes(ROOT), **urfall_classes(ROOT, rows)}
    X, y, vid, fi, tid = [], [], [], [], []
    t0 = time.monotonic()
    for n, r in enumerate(rows):
        tr = load(r.video_id)
        rule = FallModelRule(r.video_id, {})
        rule.window_s, rule.steps = window_s, steps
        w, h = tr["wh"]
        s = segs.get(r.video_id, [])
        for f, t in enumerate(tr["ts"]):
            items = tr["frames"].get(f, [])
            ctx = RuleContext(r.video_id, T0 + timedelta(seconds=float(t)), w, h, [x[0] for x in items],
                              poses={x[0].track_id: x[1] for x in items if x[1] is not None})
            _, tracks, x = rule.observe(ctx)
            if not len(tracks):
                continue
            c = 0 if r.source == "meva" else label_at(s, float(t))
            X.append(x.astype(np.float16))
            y += [c] * len(tracks)
            vid += [n] * len(tracks)
            fi += [f] * len(tracks)
            tid += [tk.track_id for tk in tracks]
        if (n + 1) % 50 == 0:
            print(f"  окна: {n + 1}/{len(rows)} роликов ({time.monotonic() - t0:.0f} с)", flush=True)
    out = {"X": np.concatenate(X), "y": np.asarray(y, np.int8), "vid": np.asarray(vid, np.int32),
           "fi": np.asarray(fi, np.int32), "tid": np.asarray(tid, np.int64),
           "video_ids": np.asarray([r.video_id for r in rows])}
    np.savez_compressed(CACHE, **out)
    return out


def assign_folds(rows, data) -> np.ndarray:
    """Группа целиком в одном фолде; группы с падениями — жадно по числу окон «падает», без падений — по числу окон."""
    pos, tot = defaultdict(int), defaultdict(int)
    gid = [r.group_id for r in rows]
    for v, c in zip(data["vid"], data["y"]):
        tot[gid[v]] += 1
        pos[gid[v]] += int(c == 1)
    load_p, load_t, fold_of = [0] * FOLDS, [0] * FOLDS, {}
    for g in sorted(set(gid), key=lambda g: (-pos[g], -tot[g], g)):
        k = min(range(FOLDS), key=(lambda i: (load_p[i], load_t[i])) if pos[g] else (lambda i: load_t[i]))
        fold_of[g] = k
        load_p[k] += pos[g]
        load_t[k] += tot[g]
    return np.asarray([fold_of[gid[v]] for v in data["vid"]], np.int8)


# ---------------- обучение ----------------

def augment(xb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    xb = xb.copy()
    flip = rng.random(len(xb)) < 0.5
    xb[flip] = flip_x(xb[flip])
    pres = xb[..., 0:1] > 0
    coords = np.r_[2:4, 7:FEAT:3, 8:FEAT:3]
    xb[..., coords] += rng.normal(0, 0.02, (len(xb), 1, len(coords))).astype(np.float32) * pres   # сдвиг всего окна
    scale = rng.uniform(0.9, 1.1, (len(xb), 1, 1)).astype(np.float32)
    xb[..., np.r_[2:6, 7:FEAT:3, 8:FEAT:3]] *= scale
    drop = (rng.random((len(xb), xb.shape[1], 1)) < 0.05)                                     # пропавшие кадры
    xb = np.where(drop, 0, xb)
    return xb


def train_fold(X, y, Xv, a, seed: int, device: str):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net(a.hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    cnt = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    wts = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=wts / wts.mean())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (len(X) // a.batch + 1))
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(len(X))
        for i in range(0, len(X), a.batch):
            j = order[i:i + a.batch]
            xb = torch.from_numpy(augment(X[j].astype(np.float32), rng)).to(device)
            loss = loss_fn(net(xb), torch.from_numpy(y[j].astype(np.int64)).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xv), 4096):
            out.append(torch.softmax(net(torch.from_numpy(Xv[i:i + 4096].astype(np.float32)).to(device)), 1).cpu().numpy())
    return net, np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--window-s", type=float, default=WINDOW_S)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--meva-stride", type=int, default=4, help="брать в обучение каждое N-е окно MEVA (их 70%%)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(a.seed)

    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv") if r.task == "fall" and r.split == "dev"]
    rows = [r for r in rows if (ROOT / "data" / "processed" / "fall" / "trace" / f"{r.video_id}.npz").exists()]
    data = build(rows, a.window_s, a.steps)
    assert list(data["video_ids"]) == [r.video_id for r in rows], \
        "кэш окон от другого набора — удалите " + str(cache_path(a.window_s, a.steps))
    X, y, vid = data["X"], data["y"].astype(np.int64), data["vid"]
    folds = assign_folds(rows, data)
    src = np.asarray([rows[v].source for v in vid])
    print(f"окон {len(y)}: " + ", ".join(f"{c} {int((y == i).sum())}" for i, c in enumerate(CLASSES))
          + f", у границы (не учим) {int((y == -1).sum())}; устройство {device}", flush=True)
    for k in range(FOLDS):
        m = folds == k
        print(f"  фолд {k}: окон {int(m.sum())}, «падает» {int((y[m] == 1).sum())}, группы "
              f"{sorted({rows[v].group_id for v in np.unique(vid[m]) if rows[v].source != 'urfall'})} + UR "
              f"{len({rows[v].group_id for v in np.unique(vid[m]) if rows[v].source == 'urfall'})}", flush=True)

    oof = np.zeros((len(y), len(CLASSES)), np.float32)
    sds = []
    keep = (y >= 0) & ((src != "meva") | (np.arange(len(y)) % a.meva_stride == 0))
    t0 = time.monotonic()
    for k in range(FOLDS):
        tr = keep & (folds != k)
        net, pv = train_fold(X[tr], y[tr], X[folds == k], a, a.seed + k, device)
        oof[folds == k] = pv
        sds.append({n: t.detach().cpu() for n, t in net.state_dict().items()})
        lab = y[folds == k]
        acc = {c: round(float((pv[lab == i].argmax(1) == i).mean()), 3) if (lab == i).any() else None
               for i, c in enumerate(CLASSES)}
        print(f"  фолд {k}: обучено на {int(tr.sum())} окнах за {time.monotonic() - t0:.0f} с; "
              f"верно по классам (OOF) {acc}", flush=True)

    out = ROOT / "runs" / "fall" / a.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "oof.npz", probs=oof, vid=vid, fi=data["fi"], tid=data["tid"], y=data["y"],
                        fold=folds, video_ids=data["video_ids"])
    cfg = {"name": a.name, "window_s": a.window_s, "steps": a.steps, "hidden": a.hidden, "epochs": a.epochs,
           "lr": a.lr, "batch": a.batch, "meva_stride": a.meva_stride, "seed": a.seed, "folds": FOLDS,
           "classes": list(CLASSES), "trained_on": "fall dev (FALL_M4.md)", "date": datetime.now().isoformat(timespec="seconds")}
    wpath = ROOT / "weights" / "fall" / f"{a.name}.pt"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dicts": sds, "config": cfg}, wpath)
    log = ROOT / "reports" / "experiments_fall.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["id", "date", "data", "params", "weights", "oof"])
        w.writerow([a.name, cfg["date"], "fall dev v1 (trace)", json.dumps(cfg, ensure_ascii=False),
                    wpath.relative_to(ROOT).as_posix(), (out / "oof.npz").relative_to(ROOT).as_posix()])
    print(f"-> {wpath}\n-> {out / 'oof.npz'}\nдальше: python training/fall/select_model.py --name {a.name}")


if __name__ == "__main__":
    main()
