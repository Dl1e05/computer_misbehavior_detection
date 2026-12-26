"""Драка, ступень 2: голова с памятью по истории признаков (reports/eval/FIGHT_TEMPORAL.md). Только процессор.

    python training/fight/train_temporal.py check   # история без будущего, время одной эпохи
    python training/fight/train_temporal.py part ctrl|ep|cam 0|1|2   # одна модель, один seed
    python training/fight/train_temporal.py collect # пороги и выбор варианта — ТОЛЬКО по OOF
    python training/fight/train_temporal.py dev     # один раз: выбранный вариант против ctrl на dev

Новые файлы: runs/fight/temporal/ (оценки, веса, выбор). Старые веса и трассы только читаются.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # видеокарта занята другими обучениями
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import train_j as J  # noqa: E402
import train_j2 as J2  # noqa: E402
from vision.analytics.fight_video import fuse_feature  # noqa: E402
from vision.eval.matching import summarize  # noqa: E402

RUNS = J.ROOT / "runs" / "fight" / "temporal"
STEPS, CAM_S, SEEDS, EPOCHS, EXTRA = 8, 20.0, (0, 1, 2), 15, 3
LIMITS = (1.0, 0.5)
VARIANTS = ("ctrl", "ep", "cam", "ep+ctrl", "cam+ctrl")


# ---------- примеры ----------

def flatten(traces: dict, fold=None, roles=None, iv=None) -> dict:
    """Все вызовы с кропом подряд; hist[mode][i] — индексы последних STEPS вызовов до i включительно (-1 — пусто)."""
    if roles is not None:
        groups = sorted({r["group72"] for r in roles.values() if r["role"] == "train"})
        random.Random(J.SEED).shuffle(groups)
        val_groups = set(groups[:round(J.VAL_SHARE * len(groups))])
        rwf_val = set((J.ROOT / "data/splits/fight_m2_val.txt").read_text(encoding="utf-8").split())
        rwf_lab = {r.video_id: r.label for r in J.read_manifest(J.ROOT / "data/manifest.csv")
                   if r.source.startswith("rwf")}
    X, T, G, Y, V, S, F, VAL, W, POS = [], [], [], [], [], [], [], [], [], []
    hist = {"ep": [], "cam": []}
    n = 0
    for name, tr in traces.items():
        for vid, d in tr.items():
            ix = np.flatnonzero(d["ok"])
            if not len(ix):
                continue
            t = d["t"][ix].astype(np.float32)
            order = np.argsort(t, kind="stable")
            ix, t = ix[order], t[order]
            ep = np.array([str(e) for e in d["ep"][ix]])
            p = np.array([fuse_feature(q) for q in d["p0"][ix]], np.float32)[:, None]
            X.append(np.concatenate([d["x"][ix].astype(np.float32), p], 1))
            for i in range(len(ix)):
                past = np.arange(i + 1)
                for mode, m in (("ep", ep[past] == ep[i]), ("cam", t[past] >= t[i] - CAM_S)):
                    h = past[m][-STEPS:] + n
                    hist[mode].append(np.concatenate([np.full(STEPS - len(h), -1), h]))
            T.append(t)
            G += [min(len(str(g).split(",")), 8) / 8 for g in d["grp"][ix]]
            S += [f"{name}|{vid}|{e}" for e in ep]
            V += [vid] * len(ix)
            POS += [(name, vid, int(i)) for i in ix]
            n += len(ix)
            if roles is None:
                continue
            if name == "ubi_train":
                y = np.array([J.window_label(float(s), iv[vid]) for s in t]) if vid in iv else np.zeros(len(t), int)
                val = roles[vid]["group72"] in val_groups
            elif name == "rwf":
                y, val = np.full(len(t), int(rwf_lab.get(vid) == "positive")), vid in rwf_val
            else:
                y, val = np.zeros(len(t), int), False
            neg = np.flatnonzero(y == 0)
            w = (y >= 0).astype(np.float32)
            if len(neg) > J.NEG_CAP:
                w[np.random.default_rng(J.SEED).choice(neg, len(neg) - J.NEG_CAP, replace=False)] = 0
            Y.append(y)
            W.append(w)
            F += [fold[vid]] * len(ix)
            VAL += [val] * len(ix)
    out = {"X": np.concatenate(X), "t": np.concatenate(T), "g": np.array(G, np.float32), "v": np.array(V),
           "ep": np.unique(np.array(S), return_inverse=True)[1], "pos": POS,
           "hist": {k: np.stack(v) for k, v in hist.items()}}
    if roles is not None:
        out |= {"y": np.concatenate(Y).astype(np.int64), "w0": np.concatenate(W), "f": np.array(F), "val": np.array(VAL)}
    return out


# ---------- модель ----------

class Head(nn.Module):
    def __init__(self, mean, std, hid=64):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.proj = nn.Sequential(nn.Dropout(0.3), nn.Linear(len(mean) + EXTRA, hid), nn.ReLU(), nn.Dropout(0.3))
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.out = nn.Linear(2 * hid, 2)

    def forward(self, x, extra, mask):
        z = self.proj(torch.cat([(x - self.mean) / self.std, extra], -1)) * mask[..., None]
        h, _ = self.gru(z)
        return self.out(torch.cat([h[:, -1], z[:, -1]], 1))


def batch(D, mode, idx):
    h = D["hist"][mode][idx]
    m, j = h >= 0, np.maximum(h, 0)
    dt = (D["t"][idx][:, None] - D["t"][j]) / CAM_S
    same = (D["ep"][j] == D["ep"][idx][:, None]).astype(np.float32)
    ex = (np.stack([dt, same, D["g"][j]], -1) * m[..., None]).astype(np.float32)
    return torch.from_numpy(D["X"][j]), torch.from_numpy(ex), torch.from_numpy(m.astype(np.float32))


def predict(net, D, mode, idx) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return np.concatenate([torch.softmax(net(*batch(D, mode, idx[i:i + 2048])), 1)[:, 1].numpy()
                               for i in range(0, len(idx), 2048)] or [np.zeros(0)])


def fit(D, mode, w, idx, epochs, seed, val=None):
    """Как J.train_head: AdamW, веса классов, сглаживание 0.1; val — выбор эпохи по той же метрике моментов."""
    idx = idx[w[idx] > 0]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = D["X"][idx]
    net = Head(torch.from_numpy(x.mean(0)), torch.from_numpy(x.std(0) + 1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    y = D["y"][idx]
    cw = torch.tensor([1.0, float((y == 0).sum() / max(1, (y == 1).sum()))])
    ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1, reduction="none")
    best, best_ep = None, epochs
    for e in range(1, epochs + 1):
        net.train()
        for b in np.array_split(rng.permutation(idx), max(1, len(idx) // 256)):
            yb, wb = torch.from_numpy(D["y"][b]), torch.from_numpy(w[b])
            loss = (ce(net(*batch(D, mode, b)), yb) * wb).sum() / (cw[yb] * wb).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is not None:
            keys = [f"{v}@{t:.3f}" for v, t in zip(D["v"][val], D["t"][val])]
            m = J.moment_metric(predict(net, D, mode, val), D["y"][val], keys)
            if best is None or m > best:
                best, best_ep = m, e
    return net, best_ep, best


def fit_lin(D, w, idx, epochs, seed, val=None):
    kw = {}
    if val is not None:
        kw = dict(Xv=D["X"][val], yv=D["y"][val], kv=[f"{v}@{t:.3f}" for v, t in zip(D["v"][val], D["t"][val])])
    return J.train_head(D["X"][idx], D["y"][idx], w[idx], 0, epochs, seed=seed, **kw)


def run_model(D, E, mode, seed):
    """Два круга, как J2. -> OOF-оценки D, ансамбль 5 голов на dev E, веса, справка."""
    allx, w, info = np.arange(len(D["y"])), D["w0"].copy(), []
    val = np.flatnonzero(D["val"] & (D["y"] >= 0))
    lin = mode == "ctrl"

    def pred(net, Z, idx):
        return J.predict(net, Z["X"][idx]) if lin else predict(net, Z, mode, idx)

    def train(idx, epochs, sd, val=None):
        return fit_lin(D, w, idx, epochs, sd, val) if lin else fit(D, mode, w, idx, epochs, sd, val)

    for rnd in (1, 2):
        _, ep, m = train(allx[~D["val"]], J.EPOCHS if lin else EPOCHS, seed, val)
        nets, oof = [], np.zeros(len(allx), np.float32)
        for k in range(J2.K):
            nets.append(train(allx[D["f"] != k], ep, seed + k)[0])
            h = allx[D["f"] == k]
            oof[h] = pred(nets[-1], D, h)
        info.append({"epoch": ep, "val": m})
        if rnd == 1:
            use = D["w0"] > 0
            w = np.zeros(len(allx), np.float32)
            w[use] = J.mil_weights(oof[use], D["y"][use], D["v"][use], D["t"][use].round(3))
            w[use & (D["y"] == 0) & (oof >= J2.HARD_THR)] = J2.HARD_W
    dev = np.mean([pred(n, E, np.arange(len(E["t"]))) for n in nets], 0)
    return oof, dev, [n.state_dict() for n in nets], info


# ---------- события ----------

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def curves(traces, D, s, sets):
    sc = {n: {v: np.zeros(len(d["t"])) for v, d in traces[n].items()} for n in sets}
    for (n, v, i), p in zip(D["pos"], s):
        if n in sc:
            sc[n][v][i] = p
    return {n: J2.episode_curves(traces[n], sc[n]) for n in sets}


def is_gym(v):
    return J2.MEVA_ROOM.get(v.rsplit(".", 1)[-1]) == "gym"


def counts(cur, rows, thr) -> dict:
    ubi = sum((J2.results(cur[n], rows[n], thr) for n in cur if n.startswith("ubi")), [])
    meva = sum((J2.results(cur[n], rows[n], thr) for n in cur if n.startswith("meva")), [])
    a, nrm = summarize(ubi), summarize([r for r in ubi if not r.intervals])
    rest = summarize([r for r in meva if not is_gym(r.video_id)])
    calm = sum(r.calm_s for r in meva if not is_gym(r.video_id)) / 3600
    return {"thr": round(thr, 5), "found": a["tp"], "of": a["intervals"], "fp_h": nrm["fp_per_hour"] or 0.0,
            "fp_fightvideo": a["fp"] - nrm["fp"], "p50": a["delay_p50_s"], "p95": a["delay_p95_s"],
            "meva": rest["fp"], "meva_h": rest["fp"] / calm if calm else 0.0,
            "gym": sum(r.fp for r in meva if is_gym(r.video_id)), "_res": ubi}


def pick(cur, rows, limit):
    best = None
    for thr in 1 - np.logspace(-4, np.log10(0.7), 160):
        c = counts(cur, rows, float(thr))
        if c["fp_h"] > limit or c["meva_h"] > 0.1:
            break
        best = c
    return best


def show(name, c):
    print(f"  {name:9s} порог {c['thr']:.4f} | найдено {c['found']}/{c['of']} | обычные {c['fp_h']}/ч | видео с дракой, "
          f"вне драки {c['fp_fightvideo']} | MEVA {c['meva']}, спортзал {c['gym']} | p50 {c['p50']} p95 {c['p95']} с",
          flush=True)


def combine(z, part):
    out = {v: z[f"{v}_{part}"] for v in ("ctrl", "ep", "cam")}
    for v in ("ep", "cam"):
        out[v + "+ctrl"] = 1 / (1 + np.exp(-(logit(out[v]) + logit(out["ctrl"])) / 2))
    return out


# ---------- команды ----------

def load_train():
    traces, fold, rows, roles, iv = J2.load_all()
    sets = [s for s in traces if s != "rwf"]                         # клипы по 5 с — не для «ложных в час»
    rw = {s: [(v, rows[v][1], rows[v][2]) for v in traces[s]] for s in sets}
    return traces, flatten(traces, fold, roles, iv), sets, rw, roles


def load_dev():
    dev = {"ubi_dev": J.load_set("ubi_dev"), "meva_dev": J.load_set("meva_dev")}
    return dev, flatten(dev)


def cmd_check() -> None:
    torch.set_num_threads(8)
    t0 = time.time()
    _, D, *_ = load_train()
    print(f"загрузка {time.time() - t0:.0f} с, вызовов {len(D['y'])}")
    for mode in ("ep", "cam"):
        h = D["hist"][mode]
        ok, j = h >= 0, np.maximum(h, 0)
        dt = (D["t"][:, None] - D["t"][j])[ok]
        assert (h[:, -1] == np.arange(len(h))).all() and dt.min() >= 0
        assert (D["v"][j] == D["v"][:, None])[ok].all()
        assert (D["ep"][j] == D["ep"][:, None])[ok].all() if mode == "ep" else dt.max() <= CAM_S + 0.01
        print(f"{mode}: будущего нет, чужих видео нет, средняя история {ok.sum(1).mean():.1f} вызова")
    t0 = time.time()
    fit(D, "cam", D["w0"], np.arange(len(D["y"])), 1, 0)
    print(f"одна эпоха {time.time() - t0:.1f} с")


def cmd_part(mode: str, seed: int) -> None:
    """Одна модель и один seed -> runs/fight/temporal/part_<mode>_<seed>.npz (части независимы, можно параллельно)."""
    out = RUNS / f"part_{mode}_{seed}.npz"
    if out.exists():
        return
    torch.set_num_threads(2)                                         # больше потоков не ускоряет (замер 25.12)
    _, D, *_ = load_train()
    _, E = load_dev()
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    oof, dv, st, info = run_model(D, E, mode, 100 * seed)
    torch.save(st, RUNS / f"{mode}_s{seed}.pt")
    np.savez_compressed(out, oof=oof, dev=dv, info=json.dumps(info, default=float))
    print(f"{mode} seed {seed}: {info} {time.time() - t0:.0f} с", flush=True)      # оценок dev не показываем


def cmd_collect() -> None:
    """Собрать части, пороги и выбор — только по OOF."""
    if (RUNS / "choice.json").exists():
        sys.exit("выбор уже сделан (choice.json): второй раз на этих данных не подбираем")
    traces, D, sets, rw, _ = load_train()
    z, info = {}, {}
    for mode in ("ctrl", "ep", "cam"):
        parts = [np.load(RUNS / f"part_{mode}_{s}.npz") for s in SEEDS]
        for k in ("oof", "dev"):
            z[f"{mode}_{k}"] = np.mean([p[k] for p in parts], 0)
        info |= {f"{mode}_{s}": json.loads(str(p["info"])) for s, p in zip(SEEDS, parts)}
    np.savez_compressed(RUNS / "scores.npz", **z)
    res = {}
    for name, s in combine(z, "oof").items():
        cur = curves(traces, D, s, sets)
        res[name] = {str(L): pick(cur, rw, L) for L in LIMITS}
    for L in LIMITS:
        print(f"OOF (обучающие наборы, вне своего фолда), ложных <= {L}/ч:")
        for name in VARIANTS:
            show(name, res[name][str(L)])
    tot = {n: sum(res[n][str(L)]["found"] for L in LIMITS) for n in VARIANTS if n != "ctrl"}
    chosen = max(tot, key=tot.get)
    clean = {n: {L: {k: v for k, v in c.items() if k != "_res"} for L, c in r.items()} for n, r in res.items()}
    (RUNS / "choice.json").write_text(json.dumps({"chosen": chosen, "oof": clean, "info": info}, ensure_ascii=False,
                                                 indent=1, default=float), encoding="utf-8")
    print("выбран по OOF:", chosen)


def cmd_dev() -> None:
    out = RUNS / "dev.json"
    if out.exists():
        sys.exit("dev уже считали — второй раз не гоняем")
    ch = json.loads((RUNS / "choice.json").read_text(encoding="utf-8"))
    z = np.load(RUNS / "scores.npz")
    traces, D, sets, rw, roles = load_train()
    dev, E = load_dev()
    rd = {s: J.dev_rows(s) for s in dev}
    res, per = {}, {}
    for name in ("ctrl", ch["chosen"]):
        thr = ch["oof"][name]["1.0"]["thr"]
        a = counts(curves(traces, D, combine(z, "oof")[name], sets), rw, thr)
        b = counts(curves(dev, E, combine(z, "dev")[name], list(dev)), rd, thr)
        print("OOF")
        show(name, a)
        print("dev")
        show(name, b)
        res[name] = {"oof": a, "dev": b}
        per[name] = {r.video_id: r.tp for r in a["_res"] + b["_res"] if r.intervals}
    n_iv = {r.video_id: len(r.intervals) for p in ("oof", "dev") for r in res["ctrl"][p]["_res"] if r.intervals}
    gs: dict[str, list] = {}
    for v in n_iv:
        gs.setdefault(roles[v]["group72"] if v in roles else v, []).append(v)
    dl = np.array([sum(per[ch["chosen"]][v] - per["ctrl"][v] for v in vs) for vs in gs.values()])
    ni = np.array([sum(n_iv[v] for v in vs) for vs in gs.values()])
    r = np.random.default_rng(0).integers(0, len(dl), (10000, len(dl)))
    ci = np.percentile(100 * dl[r].sum(1) / ni[r].sum(1), [5, 95])
    c, k = res[ch["chosen"]], res["ctrl"]
    checks = {"1 OOF +4 п.п.": 100 * (c["oof"]["found"] - k["oof"]["found"]) / k["oof"]["of"] >= 4,
              "2 dev не хуже": c["dev"]["found"] >= k["dev"]["found"] and c["dev"]["fp_h"] <= k["dev"]["fp_h"]
              and c["dev"]["meva"] + c["dev"]["gym"] <= k["dev"]["meva"] + k["dev"]["gym"],
              "3 интервал > 0": bool(ci[0] > 0),
              "4 вне драки": sum(c[p]["fp_fightvideo"] for p in c) <= 1.1 * sum(k[p]["fp_fightvideo"] for p in k)}
    print(f"разница найденных {100 * dl.sum() / ni.sum():+.1f} п.п., 90% [{ci[0]:+.1f}, {ci[1]:+.1f}]; групп камер {len(dl)}")
    print(checks, "-> КАНДИДАТ" if all(checks.values()) else "-> не берём")
    for m in res.values():
        for p in m.values():
            p.pop("_res")
    out.write_text(json.dumps({"res": res, "ci": ci.tolist(), "checks": {a: bool(b) for a, b in checks.items()}},
                              ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "part":
        cmd_part(sys.argv[2], int(sys.argv[3]))
    else:
        {"check": cmd_check, "collect": cmd_collect, "dev": cmd_dev}[sys.argv[1]]()
