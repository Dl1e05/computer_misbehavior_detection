"""M3 J2: меньше ложных тревог — фолды, ансамбль, трудные негативы, MEVA помещений, порог по ~50+ ч видео.

Правило записано ДО обучения (reports/eval/FIGHT_UBI.md «M3 J2»). Трассы и признаки — те же, что у J (trace_m3.py).

1. 5 фолдов по группам камер (UBI train — group72, MEVA — помещение, RWF — видео); голова учится без своего фолда,
   оценки отложенного фолда — out-of-fold (OOF).
2. В работе — среднее вероятностей 5 голов (head_states).
3. 2-й круг: «не драка» с OOF-оценкой 1-го круга >= 0.5 — вес 3; «драка» — MIL (лучшая группа момента), как в J.
4. meva_mine2 (помещения MEVA, scripts/fetch_meva_indoor.py) — если трасса есть.
5. Порог: события по OOF-трассам UBI train + UBI dev (ансамбль) <= 1.5 ложных/ч; MEVA (mine, mine2 OOF + dev)
   <= 0.5/ч и MEVA dev <= 1 событие; сверху вниз до первого нарушения.
6. Варианты lin_fuse, mlp_fuse; hits 1. Выбор — больше найденных драк на UBI (train OOF + dev).
7. Дальше — если на UBI (train OOF + dev) найдено >= 1.10 x 1.0.0 с порогом, подобранным по тем же ограничениям
   (правило изменено 06.12 до итогового обучения; было «>= 37/51 на dev»).

    python training/fight/train_j2.py

Выход: weights/fight_video_m3_j2_<вариант>.pt, weights/fight_video_m3_j2.pt (выбранный), runs/fight/m3_j2/summary.json,
строки в reports/experiments_fight.csv.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_j as J  # noqa: E402
from train_j import ROOT, TRACE, build_model, fuse_feature, predict, train_head, window_label  # noqa: E402

from vision.eval.matching import match_video, summarize  # noqa: E402

RUNS = ROOT / "runs" / "fight" / "m3_j2"
K, HARD_THR, HARD_W = 5, 0.5, 3.0
UBI_FP_H, MEVA_FP_H, MEVA_DEV_MAX = 1.5, 0.5, 1
GO_GAIN = 1.10                                  # J2 >= 1.10 x 1.0.0 при тех же ограничениях ложных
VARIANTS = [("lin_fuse", 0), ("mlp_fuse", 256)]
LABELED = {"ubi_train"}                          # наборы с интервалами драк (V9/K2 добавляет ucf_train)
EXTRA_GROUP: dict[str, str] = {}                 # V9/K2: видео -> группа фолда для новых наборов (UCF — группы похожих)
MEVA_ROOM = {"g299": "gym", "g330": "gym", "g326": "admin", "g329": "admin", "g508": "bus-corridor",
             "g336": "school-out", "g424": "school-out"}


# ---------- данные ----------

def train_sets() -> list[str]:
    sets = ["ubi_train", "rwf", "meva_mine"]
    if any((TRACE / "meva_mine2").glob("*.npz")):
        sets.append("meva_mine2")
    return sets


def group_of(name: str, vid: str, roles) -> str:
    if vid in EXTRA_GROUP:
        return EXTRA_GROUP[vid]
    if name == "ubi_train":
        return "ubi:" + roles[vid]["group72"]
    if name.startswith("meva"):
        cam = vid.rsplit(".", 1)[-1]
        return "meva:" + MEVA_ROOM.get(cam, cam)
    return "rwf:" + vid


def load_all():
    """-> {set: trace}, {vid: fold}, {vid: (set, dur, intervals)}."""
    roles, iv = J.ubi_train_info()
    traces = {s: J.load_set(s) for s in train_sets()}
    groups = sorted({group_of(s, v, roles) for s, tr in traces.items() for v in tr})
    rng = random.Random(J.SEED)
    rng.shuffle(groups)
    gfold = {g: i % K for i, g in enumerate(groups)}
    fold, rows = {}, {}
    for s, tr in traces.items():
        for v, d in tr.items():
            fold[v] = gfold[group_of(s, v, roles)]
            rows[v] = (s, float(d["dur"]), iv.get(v, []) if s in LABELED else [])
    return traces, fold, rows, roles, iv


def build_samples(traces, fold, roles, iv):
    """Как в J (метки окна, NEG_CAP, внутренний val), плюс фолд каждого примера. Всегда со слиянием (fuse)."""
    rng = random.Random(J.SEED)
    groups = sorted({r["group72"] for r in roles.values() if r["role"] == "train"})
    rng.shuffle(groups)
    val_groups = set(groups[:round(J.VAL_SHARE * len(groups))])
    rwf_val = set((ROOT / "data/splits/fight_m2_val.txt").read_text(encoding="utf-8").split())
    rwf_lab = {r.video_id: r.label for r in J.read_manifest(ROOT / "data/manifest.csv") if r.source.startswith("rwf")}
    X, y, V, T, VAL, F = [], [], [], [], [], []
    for name, tr in traces.items():
        for vid, d in tr.items():
            ok = d["ok"]
            if not ok.any():
                continue
            t, x, p0 = d["t"][ok], d["x"][ok].astype(np.float32), d["p0"][ok]
            if name in LABELED:
                lab = (np.array([window_label(float(s), iv[vid]) for s in t]) if vid in iv
                       else np.zeros(len(t), int))
                is_val = roles[vid]["group72"] in val_groups if name == "ubi_train" else False
            elif name == "rwf":
                lab = np.full(len(t), 1 if rwf_lab.get(vid) == "positive" else 0)
                is_val = vid in rwf_val
            else:
                lab, is_val = np.zeros(len(t), int), False
            keep = np.flatnonzero(lab >= 0)
            neg = keep[lab[keep] == 0]
            if len(neg) > J.NEG_CAP:
                drop = set(np.random.default_rng(J.SEED).choice(neg, len(neg) - J.NEG_CAP, replace=False).tolist())
                keep = np.array([i for i in keep if i not in drop], int)
            x = np.concatenate([x, np.array([fuse_feature(p) for p in p0], np.float32).reshape(-1, 1)], 1)
            X.append(x[keep]); y.append(lab[keep]); V += [vid] * len(keep); T.append(t[keep])
            VAL += [is_val] * len(keep); F += [fold[vid]] * len(keep)
    return (np.concatenate(X), np.concatenate(y), np.array(V), np.concatenate(T).round(3), np.array(VAL),
            np.array(F))


# ---------- обучение ----------

def fit_variant(hidden: int, traces, fold, roles, iv):
    X, y, vid, t, is_val, F = build_samples(traces, fold, roles, iv)
    keys = np.array([f"{v}@{s}" for v, s in zip(vid, t)])
    info = {"samples": int(len(y)), "pos": int((y == 1).sum()), "val": int(is_val.sum()),
            "folds": [int((F == k).sum()) for k in range(K)], "sets": list(traces)}
    w = np.ones(len(y), np.float32)
    heads = []
    for rnd in (1, 2):
        tr, va = ~is_val, is_val
        _, ep, val = train_head(X[tr], y[tr], w[tr], hidden, J.EPOCHS, X[va], y[va], keys[va])
        heads, oof = [], np.zeros(len(y), np.float32)
        for k in range(K):
            m = F != k
            h, _, _ = train_head(X[m], y[m], w[m], hidden, ep, seed=J.SEED + k)
            heads.append(h)
            oof[F == k] = predict(h, X[F == k])
        info[f"round{rnd}"] = {"epoch": ep, "val_recall@0.5%": val[0], "val_auc": val[1],
                               "hard_neg": int(((y == 0) & (w > 1)).sum())}
        if rnd == 1:
            w = J.mil_weights(oof, y, vid, t)
            w[(y == 0) & (oof >= HARD_THR)] = HARD_W
    return heads, info


def scores(trace: dict, heads: list, only=None) -> dict:
    """only: {vid: k} — оценка одной головой k (OOF); иначе среднее всех голов."""
    out = {}
    for v, d in trace.items():
        x = d["x"].astype(np.float32)
        if not len(x):
            out[v] = np.zeros(0)
            continue
        x = np.concatenate([x, np.array([fuse_feature(p) for p in d["p0"]], np.float32).reshape(-1, 1)], 1)
        s = predict(heads[only[v]], x) if only else np.mean([predict(h, x) for h in heads], 0)
        out[v] = np.where(d["ok"], s, 0.0)
    return out


# ---------- события ----------

def episode_curves(trace: dict, sc: dict) -> dict:
    """{vid: [(t, running max)]} — первый вызов >= thr = searchsorted по нарастающему максимуму."""
    out = {}
    for v, d in trace.items():
        eps = defaultdict(list)
        for i, e in enumerate(d["ep"]):
            eps[str(e)].append(i)
        out[v] = [(d["t"][ix], np.maximum.accumulate(sc[v][ix])) for ix in eps.values()]
    return out


def results(curves: dict, rows: list, thr: float) -> list:
    res = []
    for vid, dur, intervals in rows:
        ev = []
        for t, m in curves.get(vid, []):
            j = int(np.searchsorted(m, thr, side="left"))
            if j < len(m):
                ev.append(float(t[j]))
        res.append(match_video(vid, dur, intervals, ev, 1.0, 2.0))
    return res


def evaluate(parts: dict, thr: float) -> dict:
    """parts: {имя: (curves, rows)} -> сводки по частям и вместе (ubi, meva)."""
    r = {n: results(c, rows, thr) for n, (c, rows) in parts.items()}
    out = {n: summarize(x) for n, x in r.items()}
    out["ubi"] = summarize(r["ubi_train_oof"] + r["ubi_dev"])
    out["meva"] = summarize(sum((r[n] for n in r if n.startswith("meva")), []))
    return out


def pick_threshold(parts: dict):
    grid = 1 - np.logspace(-5, np.log10(0.5), 300)
    best = None
    for thr in grid:
        e = evaluate(parts, float(thr))
        if (e["ubi"]["fp_per_hour"] or 0) > UBI_FP_H or (e["meva"]["fp_per_hour"] or 0) > MEVA_FP_H \
                or e["meva_dev"]["fp"] > MEVA_DEV_MAX:
            break
        best = (float(thr), e)
    return best


# ---------- main ----------

def main() -> None:
    traces, fold, rows, roles, iv = load_all()
    tr_u, tr_m = J.load_set("ubi_dev"), J.load_set("meva_dev")
    rows_u, rows_m = J.dev_rows("ubi_dev"), J.dev_rows("meva_dev")
    ok, base_u, base_m = J.check_base(tr_u, tr_m, rows_u, rows_m)
    if not ok:
        return
    print(f"наборы обучения: {list(traces)}; фолды по группам камер: {K}", flush=True)
    bthr, be = pick_threshold(baseline_parts(traces, rows, tr_u, rows_u, tr_m, rows_m))
    print(f"1.0.0 при тех же ограничениях: порог {bthr:.5f}, UBI dev {be['ubi_dev']['tp']}/51, UBI вместе "
          f"{be['ubi']['tp']}/{be['ubi']['intervals']} при {be['ubi']['fp_per_hour']}/ч, "
          f"MEVA {be['meva']['fp_per_hour']}/ч", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    table = []
    for name, hidden in VARIANTS:
        heads, info = fit_variant(hidden, traces, fold, roles, iv)
        parts = {"ubi_dev": (episode_curves(tr_u, scores(tr_u, heads)), rows_u),
                 "meva_dev": (episode_curves(tr_m, scores(tr_m, heads)), rows_m)}
        for s, tr in traces.items():
            if s == "rwf":
                continue                                   # клипы по 5 с — не для «ложных в час»
            oof = scores(tr, heads, only={v: fold[v] for v in tr})
            key = "ubi_train_oof" if s == "ubi_train" else f"{s}_oof"
            parts[key] = (episode_curves(tr, oof), [(v, rows[v][1], rows[v][2]) for v in tr])
        path = ROOT / "weights" / f"fight_video_m3_j2_{name}.pt"
        save(heads, hidden, path, info)
        best = pick_threshold(parts)
        row = {"variant": name, "weights": str(path.relative_to(ROOT)), "train": info}
        if best:
            thr, e = best
            row.update(thr=round(thr, 5), parts={n: {k: e[n][k] for k in ("tp", "intervals", "fp", "fp_per_hour",
                                                                          "calm_hours", "delay_p50_s", "delay_p95_s")}
                                                 for n in e})
        table.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "train"}, ensure_ascii=False), flush=True)
        log_experiment(name, hidden, info, row, path)
    cands = [r for r in table if "thr" in r]
    cands.sort(key=lambda r: (-r["parts"]["ubi"]["tp"], r["parts"]["ubi"]["fp_per_hour"]))
    summary = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "sets": list(traces),
               "base": {"ubi_dev": base_u, "meva_dev": base_m},
               "base_same_limits": {"thr": round(bthr, 5), **be}, "table": table,
               "chosen": cands[0]["variant"] if cands else None}
    (RUNS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n| вариант | порог | UBI dev найдено | UBI dev ложных/ч | UBI train OOF найдено | UBI train OOF ложных/ч "
          "| UBI вместе ложных/ч | MEVA ложных (ч) | p95 dev, с |\n|---|---|---|---|---|---|---|---|---|")
    print(f"| 1.0.0 | {J.BASE_THR} | {base_u['tp']}/{base_u['intervals']} | {base_u['fp_per_hour']} | — | — | — "
          f"| dev {base_m['fp']} | {base_u['delay_p95_s']} |")
    for r in table:
        if "thr" not in r:
            print(f"| {r['variant']} | — | ни один порог не уложился | | | | | | |")
            continue
        p = r["parts"]
        print(f"| {r['variant']} | {r['thr']} | {p['ubi_dev']['tp']}/{p['ubi_dev']['intervals']} | "
              f"{p['ubi_dev']['fp_per_hour']} | {p['ubi_train_oof']['tp']}/{p['ubi_train_oof']['intervals']} | "
              f"{p['ubi_train_oof']['fp_per_hour']} | {p['ubi']['fp_per_hour']} | "
              f"{p['meva']['fp']} ({p['meva']['calm_hours']}) | {p['ubi_dev']['delay_p95_s']} |")
    if not cands:
        print("\nJ2: нет варианта в рамках ограничений")
        return
    c = cands[0]
    shutil.copy(ROOT / c["weights"], ROOT / "weights" / "fight_video_m3_j2.pt")
    found, need = c["parts"]["ubi"]["tp"], GO_GAIN * be["ubi"]["tp"]
    print(f"\nВыбран J2 = {c['variant']}, confirm_thr {c['thr']}: UBI вместе {found}/{c['parts']['ubi']['intervals']} "
          f"(нужно >= {need:.1f} = 1.10 x {be['ubi']['tp']} у 1.0.0), dev {c['parts']['ubi_dev']['tp']}/51, "
          f"UBI {c['parts']['ubi']['fp_per_hour']}/ч, MEVA {c['parts']['meva']['fp_per_hour']}/ч.")
    print("ИДЁТ на проверочный прогон" if found >= need else "НЕ идёт: прирост к 1.0.0 меньше 10%")
    print(f"Команда: bash scripts/eval_fight_j2.sh {c['thr']}")


def baseline_parts(traces, rows, tr_u, rows_u, tr_m, rows_m) -> dict:
    """1.0.0 (оценка p0 в трассе) на тех же частях — для сравнения при одинаковых ограничениях ложных."""
    def p0(tr):
        return {v: np.where(d["ok"], d["p0"], 0.0) for v, d in tr.items()}
    parts = {"ubi_dev": (episode_curves(tr_u, p0(tr_u)), rows_u), "meva_dev": (episode_curves(tr_m, p0(tr_m)), rows_m)}
    for s, tr in traces.items():
        if s != "rwf":
            parts["ubi_train_oof" if s == "ubi_train" else f"{s}_oof"] = (
                episode_curves(tr, p0(tr)), [(v, rows[v][1], rows[v][2]) for v in tr])
    return parts


def save(heads, hidden: int, path: Path, info: dict) -> None:
    import torch
    from torch import nn

    full = build_model(pretrained=True, arch="swin3d_t", head_hidden=hidden)
    full.head = nn.Identity()
    torch.save({"state_dict": full.state_dict(), "head_states": [h.cpu().state_dict() for h in heads],
                "head_in": 769, "fuse": {"weights": J.FUSE_WEIGHTS}, "arch": "swin3d_t",
                "input": {"steps": 16, "size": 224}, "head_hidden": hidden, "train": info,
                "data": f"trace_j: {'+'.join(info['sets'])}; эпизоды M2 1.0.0; ансамбль {K} фолдов"}, path)


def log_experiment(name, hidden, info, row, path) -> None:
    with (ROOT / "reports" / "experiments_fight.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([
            f"fight-m3_j2_{name}", datetime.now().strftime("%Y-%m-%d %H:%M"),
            f"swin3d_t (K400, заморожена) + {K} голов {'MLP 256' if hidden else 'линейных'} + оценка M3 1.0.0, "
            "кроп группы 224, ансамбль",
            f"трассы эпизодов M2 1.0.0: {', '.join(info['sets'])}; MIL; трудные негативы x{HARD_W}",
            json.dumps({"lr": 1e-3, "wd": 1e-4, "label_smoothing": 0.1, "batch": 256, "epochs": J.EPOCHS,
                        "seed": J.SEED, "neg_cap": J.NEG_CAP, "folds": K}),
            info["round2"]["epoch"],
            json.dumps({"train": info, "thr": row.get("thr"), "events": row.get("parts")}, ensure_ascii=False),
            str(path.relative_to(ROOT)), "M3 J2: порог по OOF UBI train + UBI dev <= 1.5/ч, MEVA <= 0.5/ч"])


if __name__ == "__main__":
    main()
