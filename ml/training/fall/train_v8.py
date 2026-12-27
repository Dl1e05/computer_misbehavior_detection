"""FALL_V8: обучение с нуля на всех светлых данных с проверкой по кругу комнат. Протокол — reports/eval/FALL_V8.md.

    python training/fall/train_v8.py leaks                 # пересечения частей и копии роликов, без видеокарты
    python training/fall/train_v8.py cv --minutes 8        # 3 рецепта x 3 запуска x 5 частей; готовые сети пропускает
    python training/fall/train_v8.py oof                   # каждый ролик оценён сетью, не видевшей его комнату
    python training/fall/train_v8.py eval                  # сравнение и решение по правилу
    python training/fall/train_v8.py final --recipe all --name v8_a   # все данные сразу, только после допуска

Рецепты: old — данные и веса источников как у v5_a; all — все данные, веса те же; rooms — все данные, внутри класса комнаты весят поровну.
Пороги у всех от v5_a. Лабораторию SAFER скрипт не читает.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np

import sim_v5 as sim
from data_v5 import FALL, GROUND, NOT_FALL, OTHER, ROOT, hare_fall_time, load_trace, segments
from safer_prep import PARTS, actions, falls, record_of, unlabelled
from select_model import LookupRule
from train_safer import V5, View, own_lying, safer_masks
from videos_v8 import read_v8
from vision.eval.datasets import read_intervals

RUNS = ROOT / "runs/fall/v8_cv"
RECIPES, SEEDS, K = ("old", "all", "rooms"), (0, 1, 2), 5
CFG = dict(epochs=30, per_epoch=100_000, hidden=128, lr=2e-3, batch=512)      # как у v5_a
LONG_S = 5.0


def home_acts(r):
    return actions(PARTS["home"] / "CSVs" / f"{record_of(r.video_id)}.csv")


# ---------------- данные ----------------

def windows():
    """X, метка, номер ролика — все ролики v8; прореживание как у v5_a и v7."""
    from train_v5 import collect, features
    data = read_v8()
    rows = [r for r, _, _ in data]
    n_home = [n for n, r in enumerate(rows) if r.source == "safer_home"]
    base = [n for n in range(len(rows)) if n not in set(n_home)]
    sub = [rows[n] for n in base]
    X, y, vid = collect(sub, segments(sub), True)
    vid = np.asarray(base)[vid]
    rng, XX, Y, V = np.random.default_rng(0), [X], [y], [vid]
    for n in n_home:
        tr, x = features(rows[n].video_id, True)
        if tr is None:
            raise SystemExit(f"нет скелетов {rows[n].video_id}")
        m, o = safer_masks(home_acts(rows[n]), tr["ts"])
        m, o = m[tr["fi"]], o[tr["fi"]]
        k = np.flatnonzero((m > 0) & ((m == FALL) | o | (rng.integers(0, 3, len(m)) == 0)))
        XX.append(np.asarray(x[k]))
        Y.append(m[k])
        V.append(np.full(len(k), n))
    del X
    return np.concatenate(XX), np.concatenate(Y), np.concatenate(V), data


def boost(recipe, src, group, y):
    """train() берёт окно с весом 1/sqrt(n[источник, класс]). rooms: масса класса та же, но поровну между комнатами."""
    if recipe != "rooms":
        return None
    key = np.asarray([f"{s}|{m}" for s, m in zip(src, y)])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w = (1.0 / np.sqrt(cnt))[inv]
    b = np.zeros(len(y))
    for m in np.unique(y):
        rooms = np.unique(group[y == m])
        for g in rooms:
            k = (y == m) & (group == g)
            b[k] = w[y == m].sum() / len(rooms) / k.sum() / w[k]
    return b


def arrays(recipe, y, vid, data):
    part = np.asarray([p for _, p, _ in data])[vid]
    old = np.asarray([o for _, _, o in data])[vid]
    src = np.asarray([r.source for r, _, _ in data])[vid]
    grp = np.asarray([r.group for r, _, _ in data])[vid]
    return part, (old if recipe == "old" else np.ones(len(y), bool)), src, grp


def fit_one(X, i, y, src, grp, recipe, seed, device):
    from train_v5 import train
    return train(View(X, i), y[i], src[i], SimpleNamespace(**CFG), seed, device, boost(recipe, src[i], grp[i], y[i]))


def cv(a) -> None:
    import torch
    RUNS.mkdir(parents=True, exist_ok=True)
    todo = [(s, q, k) for s in SEEDS for q in RECIPES for k in range(K) if not (RUNS / f"{q}_s{s}_p{k}.pt").exists()]
    print("осталось сетей:", len(todo), flush=True)
    if not todo:
        return
    t0 = time.monotonic()
    X, y, vid, data = windows()
    print(f"окон {len(X)} ({time.monotonic() - t0:.0f} с): " + ", ".join(f"класс {m} {int((y == m).sum())}" for m in (OTHER, FALL, GROUND, NOT_FALL)), flush=True)
    for s, q, k in todo:
        if time.monotonic() - t0 > a.minutes * 60:
            break
        part, use, src, grp = arrays(q, y, vid, data)
        i = np.flatnonzero(use & (part != k))
        assert not {data[v][0].group for v in np.unique(vid[i])} & {r.group for r, p, _ in data if p == k}, "утечка комнаты"
        net = fit_one(X, i, y, src, grp, q, 100 * s + k, "cuda")
        f = RUNS / f"{q}_s{s}_p{k}.pt"
        torch.save({n: v.cpu() for n, v in net.state_dict().items()}, f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
        print(f"  {f.name}: {len(i)} окон, {time.monotonic() - t0:.0f} с", flush=True)
    print("осталось сетей:", sum(not (RUNS / f"{q}_s{s}_p{k}.pt").exists() for s in SEEDS for q in RECIPES for k in range(K)))


def oof(a) -> None:
    import torch
    from train_v5 import features, score
    from vision.rules.fall_model import make_net
    data = read_v8()
    nets = {}
    for q in RECIPES:
        for s in SEEDS:
            for k in range(K):
                n = make_net(CFG["hidden"])
                n.load_state_dict(torch.load(RUNS / f"{q}_s{s}_p{k}.pt", map_location="cpu", weights_only=True))
                nets[q, s, k] = n.to("cuda").eval()
    P, V, F, T = defaultdict(list), [], [], []
    for n, (r, k, _) in enumerate(data):
        tr, x = features(r.video_id, True)
        if tr is None:
            raise SystemExit(f"нет скелетов {r.video_id}")
        if not len(x):
            continue
        for q in RECIPES:
            for s in SEEDS:
                P[q, s].append(score([nets[q, s, k]], x, "cuda").astype(np.float32))
        V.append(np.full(len(x), n, np.int32))
        F.append(tr["fi"])
        T.append(tr["tid"])
    ids = np.asarray([r.video_id for r, _, _ in data])
    for (q, s), p in P.items():
        out = ROOT / f"runs/fall/v8_{q}_s{s}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "oof.npz", probs=np.concatenate(p), vid=np.concatenate(V), fi=np.concatenate(F), tid=np.concatenate(T),
                 video_ids=ids, repaired=True)
    print("готово, роликов", len(V))


# ---------------- проверка ----------------

def fall_list(data) -> dict[str, list[dict]]:
    """Падения ролика: hit — где засчитать тревогу, see — где узнать момент, after — сколько лежит до конца записи."""
    out = defaultdict(list)
    iv = defaultdict(list)
    for x in read_intervals(ROOT / "data/annotations/events.csv"):
        if x.type == "fall":
            iv[x.video_id].append(x)
    for r, _, _ in data:
        d = r.duration_s
        if r.source == "hare" and r.cls == "Fall":
            g = hare_fall_time(load_trace(r.video_id, True))
            if g and g[1] >= 0.5:
                out[r.video_id].append({"hit": (g[0] - 1.5, d), "see": (g[0] - 1.5, g[0] + 1.5), "after": d - g[0]})
        elif r.source == "safer_home":
            for f in falls(home_acts(r)):
                out[r.video_id].append({"hit": (f["start"] - 1, f.get("down", f["up"]) + 3), "see": (f["start"] - 0.5, f["floor"] + 1), "after": f["up"] - f["floor"]})
        elif r.label == "positive":
            for x in iv[r.video_id]:
                e = d if x.to_end else min(x.end_s, d)
                out[r.video_id].append({"hit": (x.start_s - 1, d), "see": (x.start_s - 0.5, x.start_s + 2.5), "after": e - x.start_s})
    return out


def measure(name, data, fl) -> dict:
    from test_safer import place
    rows = [r for r, _, _ in data]
    got = sim.load_scored(name, rows, 0.5)
    res = defaultdict(lambda: np.zeros(4))                           # часть -> [долгих, с тревогой, всех падений, узнан момент]
    neg, meva, home, ngd = np.zeros(2), 0, np.zeros(3), np.zeros(2)
    for r, k, _ in data:
        tr, sel, tb = got.get(r.video_id, (None, None, None))
        ev = [t for t in sim.play(tr, LookupRule("sim", V5, tb), sel) if t <= r.duration_s] if tr else []
        hot = np.asarray([tr["ts"][f] for (f, _), p in tb.items() if p[1] >= V5["fall_thr"]]) if tr else np.zeros(0)
        for f in fl.get(r.video_id, []):
            long = f["after"] >= LONG_S
            res[k] += [long, long and any(f["hit"][0] <= t <= f["hit"][1] for t in ev), 1, bool(((hot >= f["see"][0]) & (hot <= f["see"][1])).any())]
        if r.source == "meva":
            meva += len(ev)
        elif r.source == "safer_home":
            acts = home_acts(r)
            v = {"falls": [{**x, "excluded": "", "tail": False} for x in falls(acts)], "unlabelled": unlabelled(acts, r.duration_s), "actions": acts}
            bad, own = [t for t in ev if place(v, t)[0] == "false"], own_lying(acts)
            home += [len(bad), sum(any(s <= t <= e + 2 for t in bad) for s, e in own), len(own)]
        elif r.label == "negative":
            neg += [bool(ev), 1]
            if r.cls == "NGD":
                ngd += [bool(ev), 1]
    tot = np.sum(list(res.values()), 0)
    rec = {k: v[1] / v[0] for k, v in res.items() if v[0] >= 10}
    return {"long": [int(tot[1]), int(tot[0])], "long_part": {str(k): [int(v[1]), int(v[0])] for k, v in sorted(res.items())},
            "macro": round(float(np.mean(list(rec.values()))), 4), "seen": [int(tot[3]), int(tot[2])],
            "seen_part": {str(k): [int(v[3]), int(v[2])] for k, v in sorted(res.items())}, "meva": int(meva),
            "neg": neg.astype(int).tolist(), "ngd": ngd.astype(int).tolist(), "home_false": int(home[0]), "home_own": home[1:].astype(int).tolist()}


def evaluate(a) -> None:
    data = read_v8()
    fl = fall_list(data)
    runs = [f"{q}_s{s}" for q in RECIPES for s in SEEDS]
    with Pool(3) as pool:
        out = dict(zip(runs, pool.starmap(measure, [(f"v8_{n}", data, fl) for n in runs], chunksize=1)))
    for n, m in out.items():
        print(n, json.dumps(m, ensure_ascii=False), flush=True)
    mean = {q: {"macro": np.mean([out[f"{q}_s{s}"]["macro"] for s in SEEDS]), **{n: np.mean([out[f"{q}_s{s}"][n][0] for s in SEEDS]) for n in ("long", "seen", "neg")},
                **{n: np.mean([out[f"{q}_s{s}"][n] for s in SEEDS]) for n in ("meva", "home_false")}} for q in RECIPES}
    b, n_seen, ok = mean["old"], out["old_s0"]["seen"][1], {}
    for q in ("all", "rooms"):
        m = mean[q]
        ok[q] = {"1 тревоги, среднее по комнатам, больше": m["macro"] > b["macro"],
                 "2 больше хотя бы в 2 запусках из 3": sum(out[f"{q}_s{s}"]["macro"] > out[f"old_s{s}"]["macro"] for s in SEEDS) >= 2,
                 "3 тревоги, всего, не меньше": m["long"] >= b["long"], "4 MEVA не больше": m["meva"] <= b["meva"],
                 "5 ложные на обычных роликах не больше": m["neg"] <= b["neg"], "6 ложные дома SAFER не больше": m["home_false"] <= b["home_false"],
                 "7 момент падения не хуже 1 п.п.": m["seen"] >= b["seen"] - 0.01 * n_seen}
    ok = {q: {k: bool(v) for k, v in c.items()} for q, c in ok.items()}
    mean = {q: {k: round(float(v), 4) for k, v in m.items()} for q, m in mean.items()}
    good = [q for q in ok if all(ok[q].values())]
    win = max(good, key=lambda q: mean[q]["macro"]) if good else None
    print(json.dumps(mean, ensure_ascii=False, indent=1), json.dumps(ok, ensure_ascii=False, indent=1), "ИТОГ:", win or "ОТКАЗ")
    (ROOT / "reports/eval/fall_v8_cv.json").write_text(json.dumps(
        {"runs": out, "mean": mean, "checks": ok, "winner": win}, ensure_ascii=False, indent=1), encoding="utf-8")


def final(a) -> None:
    import torch
    from vision.rules.fall_model import CLASSES, STEPS, WINDOW_S
    win = json.loads((ROOT / "reports/eval/fall_v8_cv.json").read_text(encoding="utf-8"))["winner"]
    w = ROOT / f"weights/fall/{a.name}.pt"
    if a.recipe != win or not a.name.startswith("v8_") or w.exists():
        raise SystemExit(f"рецепт не допущен ({win}), имя не v8_* или файл уже есть")
    X, y, vid, data = windows()
    _, use, src, grp = arrays(a.recipe, y, vid, data)
    i, nets = np.flatnonzero(use), []
    for s in range(K):
        nets.append(fit_one(X, i, y, src, grp, a.recipe, s, "cuda"))
        print("сеть", s, flush=True)
    cfg = {**CFG, "name": a.name, "recipe": a.recipe, "window_s": WINDOW_S, "steps": STEPS, "folds": K, "repair": True, "classes": list(CLASSES),
           "trained_on": "fall_v8_videos.csv, все ролики", "license": "SAFER-Activities, CC BY-NC-SA 4.0: только некоммерческое",
           "date": datetime.now().isoformat(timespec="seconds")}
    torch.save({"state_dicts": [{k: v.cpu() for k, v in n.state_dict().items()} for n in nets], "config": cfg}, w)
    with (ROOT / "reports/experiments_fall.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([a.name, cfg["date"], "FALL_V8", json.dumps(cfg, ensure_ascii=False), w.relative_to(ROOT).as_posix(), ""])
    print("->", w)


# ---------------- утечка ----------------

def leaks(a) -> None:
    import hashlib
    import cv2
    data = read_v8()
    parts, src = defaultdict(set), defaultdict(set)
    for r, p, _ in data:
        parts[r.group].add(p)
        if r.source != "meva":
            src[r.source].add(p)
    print("комнат", len(parts), "| в двух частях:", [g for g, p in parts.items() if len(p) > 1], "| источников в двух частях:", [s for s, p in src.items() if len(p) > 1])
    lab = {r for f in ("safer_lab_records.txt", "safer_train_records.txt") for r in (ROOT / "data/splits" / f).read_text(encoding="utf-8").split()}
    print("записей лаборатории SAFER:", sum(record_of(r.video_id) in lab for r, _, _ in data), "| тёмных:", sum("night" in r.tags.split(";") for r, _, _ in data),
          "| повторов имени:", len(data) - len({r.video_id for r, _, _ in data}))
    size = defaultdict(list)
    for n, (r, p, _) in enumerate(data):
        size[(ROOT / r.file).stat().st_size].append(n)
    h = defaultdict(set)
    for ns in size.values():
        if len(ns) > 1:
            for n in ns:
                h[hashlib.md5((ROOT / data[n][0].file).read_bytes()).hexdigest() + data[n][0].crop].add(n)
    print("одинаковых файлов в разных частях:", sum(len({data[n][1] for n in v}) > 1 for v in h.values()), "| внутри одной части:", sum(len(v) > 1 for v in h.values()))
    E, own = [], []
    for n, (r, p, _) in enumerate(data):
        c = cv2.VideoCapture(str(ROOT / r.file))
        ok, f = c.read()
        c.release()
        if ok:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            g -= g.mean()
            E.append(g / (np.linalg.norm(g) + 1e-6))
            own.append(n)
    E, p, own = np.asarray(E), np.asarray([data[n][1] for n in own]), np.asarray(own)
    S = E @ E.T
    S[p[:, None] == p[None]] = -1
    top = np.dstack(np.unravel_index(np.argsort(-S, axis=None)[:20:2], S.shape))[0]
    print("первые кадры прочитаны:", len(E), "из", len(data), "| пар из разных частей с сходством > 0.95:", int((S > 0.95).sum() // 2))
    for i, j in top:
        print(f"  {S[i, j]:.3f}", data[own[i]][0].video_id, "~", data[own[j]][0].video_id)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["leaks", "cv", "oof", "eval", "final"])
    p.add_argument("--minutes", type=float, default=8)
    p.add_argument("--recipe", default="")
    p.add_argument("--name", default="")
    a = p.parse_args()
    {"leaks": leaks, "cv": cv, "oof": oof, "eval": evaluate, "final": final}[a.what](a)


if __name__ == "__main__":
    main()
