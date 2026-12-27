"""Драка, ступень 2 с нуля, без наших старых весов (reports/eval/FIGHT_CLEAN.md). Только процессор.

    python training/fight/train_clean.py check                                    # части, утечка, время одного обучения
    python training/fight/train_clean.py part old|new_ubi|new_rwf|new_all 0|1|2   # независимы, можно параллельно
    python training/fight/train_clean.py collect                                  # пороги по чужим частям и сравнение

Выход: runs/fight/clean/. Старые веса и трассы только читаются.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import train_j as J  # noqa: E402
import train_j2 as J2  # noqa: E402
from vision.analytics.fight_video import fuse_feature  # noqa: E402
from vision.eval.matching import summarize  # noqa: E402

RUNS = J.ROOT / "runs" / "fight" / "clean"
SIM = J.ROOT / "runs" / "fight" / "rwf_train_vs_ubi.npz"
UBI, MEVA = ("ubi_train", "ubi_dev"), ("meva_mine", "meva_mine2", "meva_dev")
MODELS, SEEDS, K, LINK = ("old", "new_ubi", "new_rwf", "new_all"), (0, 1, 2), 5, 0.72
FP_H, MEVA_H = 1.0, 0.1


# ---------- данные ----------

def meva_room(vid: str) -> str:
    cam = vid.rsplit(".", 1)[-1]
    return J2.MEVA_ROOM.get(cam, cam)


def folds(roles, traces) -> dict:
    """Видео -> часть. Группа камер целиком в одной части; большие группы раскладываем первыми, чтобы части вышли ровнее."""
    g = defaultdict(list)
    for s in UBI:
        for v in traces[s]:
            g["ubi:" + roles[v]["group72"]].append(v)
    for s in MEVA:
        for v in traces[s]:
            g["meva:" + meva_room(v)].append(v)
    out = {}
    for kind in ("ubi:", "meva:"):
        names = sorted(n for n in g if n.startswith(kind))
        random.Random(0).shuffle(names)
        names.sort(key=lambda n: -len(g[n]))
        size = [0] * K
        for n in names:
            k = int(np.argmin(size))
            size[k] += len(g[n])
            out |= {v: k for v in g[n]}
    return out


def load(model: str):
    """Все вызовы с кропом: признаки, метка (-1 — нет), ролик, время, часть (-1 — только обучение), вес, (набор, ролик, номер)."""
    sets = UBI + MEVA + (() if model == "new_ubi" else ("rwf",))
    traces = {s: J.load_set(s) for s in sets}
    roles, iv = J.ubi_train_info()
    fold = folds(roles, traces)
    tr_ids = set((J.ROOT / "data/splits/fight_m2_train.txt").read_text(encoding="utf-8").split())
    lab = {r.video_id: int(r.label == "positive") for r in J.read_manifest(J.ROOT / "data/manifest.csv")
           if r.source.startswith("rwf")}
    X, Y, V, T, F, W, pos = [], [], [], [], [], [], []
    for s, tr in traces.items():
        for vid, d in tr.items():
            if s == "rwf" and vid not in tr_ids:                 # похожесть считали только для RWF train
                continue
            ix = np.flatnonzero(d["ok"])
            if not len(ix):
                continue
            t, x = d["t"][ix].astype(np.float64).round(3), d["x"][ix].astype(np.float32)
            if model == "old":
                x = np.concatenate([x, np.array([fuse_feature(p) for p in d["p0"][ix]], np.float32)[:, None]], 1)
            if s == "rwf":
                y = np.full(len(t), lab[vid])
            elif vid in iv:
                y = np.array([J.window_label(float(q), iv[vid]) for q in t])
            else:
                y = np.zeros(len(t), int)
            w = (y >= 0).astype(np.float32)
            neg = np.flatnonzero(y == 0)
            if len(neg) > J.NEG_CAP:
                w[np.random.default_rng(0).choice(neg, len(neg) - J.NEG_CAP, replace=False)] = 0
            X.append(x)
            Y.append(y)
            T.append(t)
            W.append(w)
            V += [vid] * len(ix)
            F += [fold.get(vid, -1)] * len(ix)
            pos += [(s, vid, int(i)) for i in ix]
    if model == "new_all":                                       # Bus Violence + AIRTLab: кропы групп, метка ролика
        d = np.load(J.ROOT / "data/processed/fight/feats_swin3d_t/m3_clips_v6_extra.npz")
        m = d["kind"] == "group"
        n = int(m.sum())
        X.append(d["x"][m])
        Y.append(d["label"][m])
        T.append(np.arange(n, dtype=float))
        W.append(np.ones(n, np.float32))
        V += d["video_id"][m].tolist()
        F += [-1] * n
        pos += [("extra", "", 0)] * n
    D = {"X": np.concatenate(X), "y": np.concatenate(Y).astype(np.int64), "v": np.array(V), "t": np.concatenate(T),
         "f": np.array(F), "w": np.concatenate(W), "pos": pos}
    return D, traces, roles, iv, fold


def train_mask(D, model, held: set, fold) -> np.ndarray:
    """Что можно показать модели, если части held отложены: без них и (новые) без похожих на них роликов RWF."""
    m = ~np.isin(D["f"], list(held))
    if model in ("new_rwf", "new_all"):
        z = np.load(SIM)
        hv = np.array([fold.get(v, -1) in held for v in z["vids"].tolist()])
        m &= ~np.isin(D["v"], z["rwf"][(z["sim"][hv] >= LINK).any(0)])
    return m


# ---------- обучение ----------

def fit(D, m, w, epochs, seed, va=None):
    kw = {}
    if va is not None:
        kw = dict(Xv=D["X"][va], yv=D["y"][va], kv=[f"{v}@{t}" for v, t in zip(D["v"][va], D["t"][va])])
    i = m & (w > 0)
    return J.train_head(D["X"][i], D["y"][i], w[i], 0, epochs, seed=seed, **kw)


def fit_fold(D, model, k, seed, fold, half):
    """Голова для части k. Эпоха, MIL и трудные негативы — только по остальным частям. -> (голова, маска обучения, справка)."""
    inner = [j for j in range(K) if j != k]
    base = train_mask(D, model, {k}, fold)
    w, eps, v = D["w"].copy(), [], inner[seed % len(inner)]
    va = np.flatnonzero((D["f"] == v) & (D["y"] >= 0))
    for rnd in (1, 2):
        _, ep, _ = fit(D, base & train_mask(D, model, {k, v}, fold), w, J.EPOCHS, 100 * seed + k, va)
        eps.append(ep)
        if rnd == 2:
            break
        s = np.zeros(len(w), np.float32)                         # оценки обучающих примеров — моделью, которая их не видела
        for j in inner:
            i = D["f"] == j
            s[i] = J.predict(fit(D, base & train_mask(D, model, {k, j}, fold), w, ep, 100 * seed + 10 * k + j)[0], D["X"][i])
        for q in (0, 1):                                         # RWF и другие ролики без части: по половинам
            i = base & (D["f"] == -1) & (half == q)
            if i.any():
                s[i] = J.predict(fit(D, base & ~i, w, ep, 100 * seed + 50 + q)[0], D["X"][i])
        use = base & (D["w"] > 0)
        w[use] = J.mil_weights(s[use], D["y"][use], D["v"][use], D["t"][use])
        w[use & (D["y"] == 0) & (s >= J2.HARD_THR)] = J2.HARD_W
    h, _, _ = fit(D, base, w, eps[1], 100 * seed + k)
    use = base & (w > 0)
    return h, base, {"fold": k, "epochs": eps, "train": int(use.sum()), "pos": int((use & (D["y"] == 1)).sum())}


def cmd_part(model: str, seed: int) -> None:
    out = RUNS / f"{model}_{seed}.npz"
    if out.exists():
        return
    torch.set_num_threads(2)
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, _, _, _, fold = load(model)
    half = np.array([zlib.crc32(v.encode()) % 2 for v in D["v"].tolist()])
    oof, info = np.zeros(len(D["y"]), np.float32), []
    for k in range(K):
        h, base, i = fit_fold(D, model, k, seed, fold, half)
        te = D["f"] == k
        assert not set(D["v"][te]) & set(D["v"][base]), "ролик и в обучении, и в проверке"
        oof[te] = J.predict(h, D["X"][te])
        info.append(i)
    np.savez_compressed(out, oof=oof, info=json.dumps(info))
    print(f"{model} seed {seed}: {time.time() - t0:.0f} с {info}", flush=True)


# ---------- события ----------

def tally(res: list) -> dict:
    ubi = [r for r in res if r.video_id.startswith("ubi")]
    meva = [r for r in res if not r.video_id.startswith("ubi")]
    rest = [r for r in meva if meva_room(r.video_id) != "gym"]
    a, n = summarize(ubi), summarize([r for r in ubi if not r.intervals])
    hr = sum(r.calm_s for r in rest) / 3600
    fp = sum(r.fp for r in rest)
    return {"found": a["tp"], "of": a["intervals"], "fp": n["fp"], "hours": n["calm_hours"], "fp_h": n["fp_per_hour"] or 0.0,
            "fp_fightvideo": a["fp"] - n["fp"], "meva": fp, "meva_h": fp / hr if hr else 0.0,
            "gym": sum(r.fp for r in meva) - fp, "p95": a["delay_p95_s"]}


def pick(cur, rows) -> float:
    best = 0.9999
    for thr in 1 - np.logspace(-4, np.log10(0.8), 160):
        c = tally(J2.results(cur, rows, float(thr)))
        if c["fp_h"] > FP_H or c["meva_h"] > MEVA_H:
            break
        best = float(thr)
    return best


def linked() -> set:
    z = np.load(SIM)
    return {v for v, q in zip(z["vids"].tolist(), z["sim"].max(1)) if q >= LINK}


def cmd_collect() -> None:
    link, final, per, roles = linked(), {}, {}, None
    for model in MODELS:
        D, traces, roles, iv, fold = load(model)
        s = np.mean([np.load(RUNS / f"{model}_{q}.npz")["oof"] for q in SEEDS], 0)
        sc = {(n, v): np.zeros(len(d["t"])) for n in UBI + MEVA for v, d in traces[n].items()}
        for (n, v, i), p in zip(D["pos"], s):
            if (n, v) in sc:
                sc[n, v][i] = p
        cur, rows = {}, []
        for n in UBI + MEVA:
            cur |= J2.episode_curves(traces[n], {v: sc[n, v] for v in traces[n]})
            rows += [(v, float(d["dur"]), iv.get(v, []) if n in UBI else []) for v, d in traces[n].items()]
        for part, rw in (("чистая", [r for r in rows if r[0] not in link]), ("вся", rows)):
            res, thrs = [], []
            for k in range(K):
                thr = pick(cur, [r for r in rw if fold[r[0]] != k])      # порог — без проверяемой части
                thrs.append(round(thr, 3))
                res += J2.results(cur, [r for r in rw if fold[r[0]] == k], thr)
            c = final[f"{model}|{part}"] = tally(res) | {"thr": thrs}
            if part == "чистая":
                per[model] = {r.video_id: (r.tp, len(r.intervals)) for r in res if r.intervals}
            print(f"{part:7s}{model:8s} найдено {c['found']}/{c['of']} | обычные {c['fp']} за {c['hours']} ч = {c['fp_h']}/ч | "
                  f"вне драки {c['fp_fightvideo']} | MEVA {c['meva']}, спортзал {c['gym']} | p95 {c['p95']} с | пороги {thrs}",
                  flush=True)
    gs = defaultdict(list)
    for v in per["old"]:
        gs[roles[v]["group72"]].append(v)
    ni = np.array([sum(per["old"][v][1] for v in vs) for vs in gs.values()])
    r = np.random.default_rng(0).integers(0, len(ni), (10000, len(ni)))
    old = final["old|чистая"]
    for model in MODELS[1:]:
        dl = np.array([sum(per[model][v][0] - per["old"][v][0] for v in vs) for vs in gs.values()])
        ci = np.percentile(100 * dl[r].sum(1) / ni[r].sum(1), [5, 95])
        c = final[f"{model}|чистая"]
        ok = (c["found"] >= old["found"] and c["fp_h"] <= old["fp_h"]
              and c["meva"] + c["gym"] <= old["meva"] + old["gym"] and ci[0] >= -4)
        c |= {"diff_pp": 100 * dl.sum() / ni.sum(), "ci": ci.tolist(), "pass": bool(ok)}
        print(f"{model} против old: {c['diff_pp']:+.1f} п.п., 90% [{ci[0]:+.1f}, {ci[1]:+.1f}] -> "
              f"{'ПРОШЛА' if ok else 'не прошла'}")
    (RUNS / "result.json").write_text(json.dumps(final, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def cmd_check() -> None:
    torch.set_num_threads(2)
    t0 = time.time()
    D, _, roles, iv, fold = load("new_all")
    print(f"загрузка {time.time() - t0:.0f} с, примеров {len(D['y'])}, признаков {D['X'].shape[1]}")
    link, ext = linked(), D["f"] == -1
    for k in range(K):
        vs = [v for v in fold if fold[v] == k and v.startswith("ubi")]
        m = train_mask(D, "new_all", {k}, fold)
        print(f"часть {k}: UBI {len(vs)}, драк {sum(len(iv.get(v, [])) for v in vs)}, из них чистых "
              f"{sum(len(iv.get(v, [])) for v in vs if v not in link)}; MEVA {sum(fold[v] == k for v in fold) - len(vs)}; "
              f"роликов RWF убрано {len(set(D['v'][ext & ~m]))}")
    g = defaultdict(set)
    for v in fold:
        g["ubi:" + roles[v]["group72"] if v in roles else "meva:" + meva_room(v)].add(fold[v])
    print("групп камер сразу в двух частях:", sum(len(s) > 1 for s in g.values()))
    test = {v for v, q in roles.items() if q["role"] == "test"}
    print("роликов test в данных:", len(test & set(D["v"].tolist())))
    t0 = time.time()
    fit(D, train_mask(D, "new_all", {0}, fold), D["w"], 5, 0)
    print(f"5 эпох: {time.time() - t0:.1f} с")


if __name__ == "__main__":
    if sys.argv[1] == "part":
        cmd_part(sys.argv[2], int(sys.argv[3]))
    else:
        {"check": cmd_check, "collect": cmd_collect}[sys.argv[1]]()
