"""M3 J, шаг 2: голова подтверждения на трассах эпизодов M2 (trace_m3.py) + выбор по событиям UBI dev.

Правило записано ДО обучения (reports/eval/FIGHT_UBI.md «M3 J»). Коротко:
- примеры — ровно те вызовы ступени 2, что будут в работе (эпизоды M2 1.0.0, кроп группы, раз в секунду);
- метки по времени окна [t-2, t]: UBI train — наши интервалы («драка» >= 1 с пересечения; «не драка» — окно вне
  [начало-3, конец+3]; между — не берём); обычные UBI, MEVA mine, RWF без драки — «не драка»; RWF драка — «драка»;
- MIL: на один момент видео с дракой несколько групп — «драка» только у лучшей по модели 1-го круга, у остальных
  метки нет (кто дерётся, по интервалу не видно);
- эпоха — по внутреннему val (20% групп камер UBI train + RWF val M2), затем обучение на всём train;
- сетка 4 головы: {линейная, MLP 256} × {признаки Swin3D-T, + оценка M3 1.0.0 (слияние)}; confirm_hits {1, 2};
- порог и вариант — по СОБЫТИЯМ UBI dev (симуляция по трассе, проверена на 1.0.0): ложных подтверждений в час
  <= 1.0.0 (3.28) и на MEVA dev <= 1; из вариантов — больше найденных драк.

    python training/fight/train_j.py            # обучить сетку, выбрать J, записать веса и отчёт
    python training/fight/train_j.py --check    # только проверка симулятора: 1.0.0 по трассе = реальный прогон

Выход: weights/fight_video_m3_j_<вариант>.pt, weights/fight_video_m3_j.pt (выбранный), runs/fight/m3_j/summary.json,
строки в reports/experiments_fight.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vision.analytics.fight_video import build_model, fuse_feature, make_head  # noqa: E402
from vision.eval.datasets import read_intervals, read_manifest  # noqa: E402
from vision.eval.matching import match_video, summarize  # noqa: E402

TRACE = Path(os.environ.get("FIGHT_TRACE_DIR", ROOT / "data" / "processed" / "fight" / "trace_j"))
RUNS = ROOT / "runs" / "fight" / "m3_j"
FUSE_WEIGHTS = "weights/fight/1.0.0/video.pt"
BASE_THR, BASE_FP_H = 0.9266, 3.28          # 1.0.0: confirm_thr и ложных подтверждений в час на UBI dev
MEVA_MAX = 1
WIN_S, POS_OVERLAP, MARGIN_S = 2.0, 1.0, 3.0
VAL_SHARE, NEG_CAP, EPOCHS, SEED = 0.2, 600, 30, 0
VARIANTS = [("lin", 0, False), ("mlp", 256, False), ("lin_fuse", 0, True), ("mlp_fuse", 256, True)]


# ---------- данные ----------

def load_set(name: str) -> dict:
    out = {}
    for f in sorted((TRACE / name).glob("*.npz")):
        d = np.load(f)
        out[f.stem] = {k: d[k] for k in ("t", "ep", "grp", "p0", "x", "ok", "dur")}
    if not out:
        sys.exit(f"нет трассы {name}: python training/fight/trace_m3.py --set {name}")
    return out


def ubi_train_info():
    roles = {r["video_id"]: r for r in csv.DictReader((ROOT / "data/splits/fight_ubi_roles.csv").open(encoding="utf-8"))}
    iv = defaultdict(list)
    for r in csv.DictReader((ROOT / "data/annotations/ubi_fight_intervals.csv").open(encoding="utf-8")):
        iv[r["video_id"]].append((float(r["start_s"]), float(r["end_s"])))
    return roles, iv


def window_label(t: float, intervals) -> int:
    """1 — окно [t-2, t] в драке, 0 — далеко от драки, -1 — у границы (не берём)."""
    a = t - WIN_S
    if any(min(t, e) - max(a, s) >= POS_OVERLAP for s, e in intervals):
        return 1
    if all(t < s - MARGIN_S or a > e + MARGIN_S for s, e in intervals):
        return 0
    return -1


def build_samples(fuse: bool):
    """-> X, y, vid, t (ключ момента для MIL), is_val; только вызовы с кропом (ok)."""
    roles, iv = ubi_train_info()
    rng = random.Random(SEED)
    groups = sorted({r["group72"] for r in roles.values() if r["role"] == "train"})
    rng.shuffle(groups)
    val_groups = set(groups[:round(VAL_SHARE * len(groups))])
    rwf_val = set((ROOT / "data/splits/fight_m2_val.txt").read_text(encoding="utf-8").split())
    rwf_lab = {r.video_id: r.label for r in read_manifest(ROOT / "data/manifest.csv") if r.source.startswith("rwf")}
    X, y, V, T, VAL = [], [], [], [], []
    for name in ("ubi_train", "rwf", "meva_mine"):
        for vid, d in load_set(name).items():
            ok = d["ok"]
            if not ok.any():
                continue
            t, x, p0 = d["t"][ok], d["x"][ok].astype(np.float32), d["p0"][ok]
            if name == "ubi_train":
                lab = (np.array([window_label(float(s), iv[vid]) for s in t]) if vid in iv
                       else np.zeros(len(t), int))
                is_val = roles[vid]["group72"] in val_groups
            elif name == "rwf":
                lab = np.full(len(t), 1 if rwf_lab.get(vid) == "positive" else 0)
                is_val = vid in rwf_val
            else:
                lab, is_val = np.zeros(len(t), int), False
            keep = np.flatnonzero(lab >= 0)
            neg = keep[lab[keep] == 0]
            if len(neg) > NEG_CAP:                                    # одно длинное видео не задавит остальные
                drop = set(np.random.default_rng(SEED).choice(neg, len(neg) - NEG_CAP, replace=False).tolist())
                keep = np.array([i for i in keep if i not in drop], int)
            if fuse:
                x = np.concatenate([x, np.array([fuse_feature(p) for p in p0], np.float32).reshape(-1, 1)], 1)
            X.append(x[keep]); y.append(lab[keep]); V += [vid] * len(keep); T.append(t[keep])
            VAL += [is_val] * len(keep)
    return (np.concatenate(X), np.concatenate(y), np.array(V), np.concatenate(T).round(3), np.array(VAL))


# ---------- обучение ----------

def train_head(X, y, w, hidden: int, epochs: int, Xv=None, yv=None, kv=None, seed: int = SEED):
    """-> (голова, лучшая эпоха по val или epochs). w — вес примера (0 — без метки, MIL)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = make_head(X.shape[1], hidden).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    m = w > 0
    Xt, yt, wt = (torch.from_numpy(X[m]).to(dev), torch.from_numpy(y[m]).long().to(dev),
                  torch.from_numpy(w[m]).float().to(dev))
    cls_w = torch.tensor([1.0, float((yt == 0).sum()) / max(1, int((yt == 1).sum()))], device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.1, reduction="none")
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_ep = None, None, epochs
    for ep in range(1, epochs + 1):
        head.train()
        for idx in torch.randperm(len(Xt), generator=g).split(256):
            idx = idx.to(dev)
            loss = (loss_fn(head(Xt[idx]), yt[idx]) * wt[idx]).sum() / (cls_w[yt[idx]] * wt[idx]).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        if Xv is not None:
            key = moment_metric(predict(head, Xv), yv, kv)
            if best is None or key > best:
                best, best_ep = key, ep
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    return head.eval(), best_ep, best


def predict(head, X) -> np.ndarray:
    import torch

    dev = next(head.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(torch.softmax(head(torch.from_numpy(X[i:i + 8192]).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def moment_metric(p, y, keys, fpr: float = 0.005):
    """Момент видео = max по группам. -> (полнота моментов «драка» при fpr ложных моментов, AUC)."""
    mx, lab = defaultdict(float), {}
    for s, l, k in zip(p, y, keys):
        mx[k] = max(mx[k], float(s))
        lab[k] = max(lab.get(k, 0), int(l))
    s = np.array([mx[k] for k in mx]); l = np.array([lab[k] for k in mx])
    neg = np.sort(s[l == 0])[::-1]
    thr = neg[min(len(neg) - 1, int(fpr * len(neg)))] if len(neg) else 1.0
    pos = s[l == 1]
    rec = float((pos > thr).mean()) if len(pos) else 0.0
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    auc = float((ranks[l == 1].sum() - len(pos) * (len(pos) + 1) / 2) / max(1, len(pos) * len(neg)))
    return round(rec, 4), round(auc, 4)


def mil_weights(p, y, vid, t):
    """Позитивы: в каждый момент (видео, t) — только группа с наибольшей оценкой; остальные без метки."""
    w = np.ones(len(y), np.float32)
    best = {}
    for i in np.flatnonzero(y == 1):
        k = (vid[i], t[i])
        if k not in best or p[i] > p[best[k]]:
            best[k] = i
    keepers = set(best.values())
    for i in np.flatnonzero(y == 1):
        if i not in keepers:
            w[i] = 0.0
    return w


def fit_variant(hidden: int, fuse: bool):
    X, y, vid, t, is_val = build_samples(fuse)
    keys = np.array([f"{v}@{s}" for v, s in zip(vid, t)])
    tr, va = ~is_val, is_val
    info = {"samples": int(len(y)), "pos": int((y == 1).sum()), "val": int(va.sum())}
    w = np.ones(len(y), np.float32)
    for rnd in (1, 2):
        _, ep, val = train_head(X[tr], y[tr], w[tr], hidden, EPOCHS, X[va], y[va], keys[va])
        head, _, _ = train_head(X, y, w, hidden, ep)                     # тот же рецепт на всём train
        info[f"round{rnd}"] = {"epoch": ep, "val_recall@0.5%": val[0], "val_auc": val[1],
                               "pos_used": int(((y == 1) & (w > 0)).sum())}
        if rnd == 1:
            w = mil_weights(predict(head, X), y, vid, t)
    return head, info


# ---------- симуляция событий ----------

def dev_rows(which: str):
    man = [r for r in read_manifest(ROOT / "data/manifest.csv") if r.task == "fight" and r.split == "dev"]
    if which == "ubi_dev":
        keep = set((ROOT / "data/splits/fight_ubi_dev.txt").read_text(encoding="utf-8").split())
        rows = [r for r in man if r.video_id in keep]
    else:
        rows = [r for r in man if r.source.startswith("meva")]
    ivs = defaultdict(list)
    for iv in read_intervals(ROOT / "data/annotations/events.csv"):
        if iv.type == "fight":
            ivs[iv.video_id].append(iv)
    return [(r.video_id, r.duration_s, [(i.start_s, r.duration_s if i.to_end else i.end_s)
                                        for i in ivs.get(r.video_id, [])]) for r in rows]


def episodes(trace: dict, scores: dict) -> dict:
    """{vid: [(t массив, score массив) на эпизод]} в порядке вызовов."""
    out = {}
    for vid, d in trace.items():
        s = scores[vid]
        eps = defaultdict(list)
        for i, e in enumerate(d["ep"]):
            eps[str(e)].append(i)
        out[vid] = [(d["t"][ix], s[ix]) for ix in eps.values()]
    return out


def simulate(eps: dict, rows, thr: float, hits: int) -> dict:
    results = []
    for vid, dur, intervals in rows:
        ev = []
        for t, s in eps.get(vid, []):
            ok = s >= thr
            if hits == 1:
                j = np.flatnonzero(ok)
            else:
                j = np.flatnonzero(ok[1:] & ok[:-1]) + 1
            if len(j):
                ev.append(float(t[j[0]]))
        results.append(match_video(vid, dur, intervals, ev, 1.0, 2.0))
    return summarize(results)


def variant_scores(trace: dict, head, fuse: bool) -> dict:
    out = {}
    for vid, d in trace.items():
        x = d["x"].astype(np.float32)
        if fuse:
            x = np.concatenate([x, np.array([fuse_feature(p) for p in d["p0"]], np.float32).reshape(-1, 1)], 1)
        s = predict(head, x) if len(x) else np.zeros(0)
        out[vid] = np.where(d["ok"], s, 0.0)                   # нет кропа -> 0 (как в работе)
    return out


def pick_threshold(eps_u, rows_u, eps_m, rows_m, hits: int):
    """Самый низкий порог (сверху вниз до первого нарушения), при котором UBI dev <= BASE_FP_H и MEVA <= 1."""
    grid = 1 - np.logspace(-5, np.log10(0.5), 300)            # 0.99999 ... 0.5, гуще у 1
    best = None
    for thr in grid:
        u = simulate(eps_u, rows_u, thr, hits)
        m = simulate(eps_m, rows_m, thr, hits)
        if (u["fp_per_hour"] or 0) > BASE_FP_H or m["fp"] > MEVA_MAX:
            break
        best = (float(thr), u, m)
    return best


def check_base(tr_u, tr_m, rows_u, rows_m):
    sc_u = {v: np.where(d["ok"], d["p0"], 0.0) for v, d in tr_u.items()}
    sc_m = {v: np.where(d["ok"], d["p0"], 0.0) for v, d in tr_m.items()}
    u = simulate(episodes(tr_u, sc_u), rows_u, BASE_THR, 1)
    m = simulate(episodes(tr_m, sc_m), rows_m, BASE_THR, 1)
    print(f"проверка симулятора, 1.0.0 по трассе: UBI dev найдено {u['tp']}/{u['intervals']}, ложных {u['fp']} "
          f"({u['fp_per_hour']}/ч), p95 {u['delay_p95_s']} с; MEVA dev ложных {m['fp']}. "
          f"Реальный прогон: 34/51, 40 (3.28/ч), p95 16.9; MEVA 0.")
    ok = abs(u["tp"] - 34) <= 1 and abs(u["fp"] - 40) <= 3 and m["fp"] <= 1
    print("симулятор совпадает с реальным прогоном" if ok else "НЕ совпадает — выбор J не делаем, разбираться")
    return ok, u, m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    import torch

    rows_u, rows_m = dev_rows("ubi_dev"), dev_rows("meva_dev")
    tr_u, tr_m = load_set("ubi_dev"), load_set("meva_dev")
    missing = {v for v, _, _ in rows_u} - set(tr_u)
    if missing:
        sys.exit(f"в трассе ubi_dev нет {len(missing)} роликов — дождись trace_m3.py --set ubi_dev")
    ok, base_u, base_m = check_base(tr_u, tr_m, rows_u, rows_m)
    if args.check or not ok:
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    table = []
    for name, hidden, fuse in VARIANTS:
        head, info = fit_variant(hidden, fuse)
        sc_u, sc_m = variant_scores(tr_u, head, fuse), variant_scores(tr_m, head, fuse)
        eu, em = episodes(tr_u, sc_u), episodes(tr_m, sc_m)
        path = ROOT / "weights" / f"fight_video_m3_j_{name}.pt"
        save(head, hidden, fuse, path, info)
        for hits in (1, 2):
            best = pick_threshold(eu, rows_u, em, rows_m, hits)
            row = {"variant": name, "hits": hits, "weights": str(path.relative_to(ROOT)), "train": info}
            if best:
                thr, u, m = best
                row.update(thr=round(thr, 5), found=u["tp"], intervals=u["intervals"], fp=u["fp"],
                           fp_h=u["fp_per_hour"], p50=u["delay_p50_s"], p95=u["delay_p95_s"], meva_fp=m["fp"])
            table.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "train"}, ensure_ascii=False), flush=True)
        log_experiment(name, hidden, fuse, info, [r for r in table if r["variant"] == name], path)
    order = {n: i for i, (n, _, _) in enumerate(VARIANTS)}
    cands = [r for r in table if "found" in r]
    cands.sort(key=lambda r: (-r["found"], r["fp_h"], r["p95"] if r["p95"] is not None else 1e9,
                              r["hits"], order[r["variant"]]))
    summary = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "base": {"ubi_dev": base_u, "meva_dev": base_m},
               "table": table, "chosen": cands[0] if cands else None}
    (RUNS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n| вариант | hits | порог | найдено | ложных | в час | p50 / p95, с | MEVA |\n|---|---|---|---|---|---|---|---|")
    print(f"| 1.0.0 | 1 | {BASE_THR} | {base_u['tp']}/{base_u['intervals']} | {base_u['fp']} | {base_u['fp_per_hour']} | "
          f"{base_u['delay_p50_s']} / {base_u['delay_p95_s']} | {base_m['fp']} |")
    for r in table:
        if "found" in r:
            print(f"| {r['variant']} | {r['hits']} | {r['thr']} | {r['found']}/{r['intervals']} | {r['fp']} | "
                  f"{r['fp_h']} | {r['p50']} / {r['p95']} | {r['meva_fp']} |")
        else:
            print(f"| {r['variant']} | {r['hits']} | — | ни один порог не уложился в ограничения | | | | |")
    if not cands:
        print("\nJ: нет варианта в рамках ограничений")
        return
    c = cands[0]
    shutil.copy(ROOT / c["weights"], ROOT / "weights" / "fight_video_m3_j.pt")
    need = base_u["tp"] + 3
    print(f"\nВыбран J = {c['variant']}, confirm_hits {c['hits']}, confirm_thr {c['thr']}: найдено {c['found']} "
          f"(нужно >= {need} для проверочного прогона), ложных {c['fp_h']}/ч, MEVA {c['meva_fp']}.")
    print("ИДЁТ на проверочный прогон" if c["found"] >= need else "НЕ идёт: прирост меньше +3 драк к 1.0.0")
    print(f"Команда: bash scripts/eval_fight_j.sh {c['thr']} {c['hits']}")


def save(head, hidden: int, fuse: bool, path: Path, info: dict) -> None:
    import torch
    from torch import nn

    full = build_model(pretrained=True, arch="swin3d_t", head_hidden=hidden)
    meta = {"arch": "swin3d_t", "input": {"steps": 16, "size": 224}, "head_hidden": hidden, "train": info,
            "data": "trace_j: ubi_train + rwf (M2 train) + meva_mine; эпизоды M2 1.0.0"}
    head = head.cpu()
    if fuse:
        full.head = nn.Identity()
        torch.save({"state_dict": full.state_dict(), "head_state": head.state_dict(), "head_in": 769,
                    "fuse": {"weights": FUSE_WEIGHTS}, **meta}, path)
    else:
        full.head.load_state_dict(head.state_dict())
        torch.save({"state_dict": full.state_dict(), **meta}, path)


def log_experiment(name, hidden, fuse, info, rows, path) -> None:
    f = ROOT / "reports" / "experiments_fight.csv"
    dev = {f"hits{r['hits']}": {k: r.get(k) for k in ("thr", "found", "fp_h", "p95", "meva_fp")} for r in rows}
    with f.open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([
            f"fight-m3_j_{name}", datetime.now().strftime("%Y-%m-%d %H:%M"),
            f"swin3d_t (Kinetics-400, заморожена) + голова {'MLP 256' if hidden else 'линейная'}"
            f"{' + оценка M3 1.0.0' if fuse else ''}, кроп группы 224",
            "трассы эпизодов M2 1.0.0: UBI train (наши интервалы) + RWF M2 train + MEVA mine; MIL по группам",
            json.dumps({"lr": 1e-3, "wd": 1e-4, "label_smoothing": 0.1, "batch": 256, "epochs": EPOCHS, "seed": SEED,
                        "neg_cap": NEG_CAP}),
            info["round2"]["epoch"], json.dumps({"train": info, "ubi_dev_events": dev}, ensure_ascii=False),
            str(path.relative_to(ROOT)), "M3 J: выбор по событиям UBI dev (симуляция по трассе)"])


if __name__ == "__main__":
    main()
