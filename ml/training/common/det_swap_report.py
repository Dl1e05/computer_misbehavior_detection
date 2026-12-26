"""Сравнение детекторов по записям det_swap.py: драка (K) и падение (v5_a), правило — reports/eval/DET_SWAP.md. Процессор."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from det_swap import K_THR, OUT, ROOT, RUNS, fall_rows, fight_lists, leaked


# ---------- драка ----------

def fight(model: str, lst: dict, info: dict) -> dict:
    """{ролик: VideoResult}: оценка J2 так же, как в HISTORY: ubi_dev — все головы, остальное — голова, не видевшая камеру."""
    import torch
    import train_j2 as J2
    from vision.analytics.fight_video import make_head
    ck = torch.load(ROOT / "weights/fight_video_m3_j2.pt", map_location="cpu", weights_only=False)
    heads = []
    for st in ck["head_states"]:
        h = make_head(ck["head_in"], ck["head_hidden"])
        h.load_state_dict(st)
        heads.append(h.eval())
    fold, res, calls = J2.load_all()[1], {}, Counter()
    for s, vids in lst.items():
        tr = {}
        for v in vids:
            f = OUT / model / "fight" / s / f"{v}.npz"
            if f.exists():
                d = np.load(f)
                tr[v] = {k: d[k] for k in ("t", "ep", "p0", "x", "ok", "dur")}
        only = None if s == "ubi_dev" else {v: fold[v] for v in tr}
        cur = J2.episode_curves(tr, J2.scores(tr, heads, only=only))
        rows = [(v, float(d["dur"]), info["iv"].get(v, []) if s.startswith("ubi") else []) for v, d in tr.items()]
        for r in J2.results(cur, rows, K_THR):
            res[r.video_id] = r
        for v, d in tr.items():
            calls["ubi" if s.startswith("ubi") else "gym"] += len(d["t"])
    return {"res": res, "calls": dict(calls)}


def fight_sum(res: list) -> dict:
    from vision.eval.matching import summarize
    ubi = [r for r in res if r.video_id.startswith("ubi")]
    a, n = summarize(ubi), summarize([r for r in ubi if not r.intervals])
    gym = summarize([r for r in res if not r.video_id.startswith("ubi")])
    return {"found": a["tp"], "of": a["intervals"], "fp": n["fp"], "hours": n["calm_hours"], "fp_h": n["fp_per_hour"] or 0.0,
            "fp_fightvideo": a["fp"] - n["fp"], "gym_fp": gym["fp"], "gym_h": gym["calm_hours"],
            "p50": a["delay_p50_s"], "p95": a["delay_p95_s"]}


def cmp_fight(new: str) -> dict:
    lst, info = fight_lists()
    want = {v for q in lst.values() for v in q}
    r = {m: fight(m, lst, info) for m in ("yolo26n", new)}
    both = set(r["yolo26n"]["res"]) & set(r[new]["res"])
    print(f"ДРАКА: роликов с обеими записями {len(both)} из {len(want)}")
    out = {m: fight_sum([x for v, x in r[m]["res"].items() if v in both]) | {"calls": r[m]["calls"]} for m in r}
    gs = defaultdict(list)
    for v in both:
        if v.startswith("ubi") and r[new]["res"][v].intervals:
            gs[info["roles"][v]["group72"]].append(v)
    dl = np.array([sum(r[new]["res"][v].tp - r["yolo26n"]["res"][v].tp for v in q) for q in gs.values()])
    ni = np.array([sum(len(r[new]["res"][v].intervals) for v in q) for q in gs.values()])
    b = np.random.default_rng(0).integers(0, len(ni), (10000, len(ni)))
    ci = np.percentile(100 * dl[b].sum(1) / ni[b].sum(1), [5, 95])
    n, s = out["yolo26n"], out[new]
    chk = {"найдено не меньше": s["found"] >= n["found"], "ложных/ч не больше": s["fp_h"] <= n["fp_h"],
           "спортзал не больше": s["gym_fp"] <= n["gym_fp"], "нижняя граница >= -4": bool(ci[0] >= -4)}
    for m in r:
        print(" ", m, json.dumps(out[m], ensure_ascii=False))
    print(f"  разница {100 * dl.sum() / ni.sum():+.1f} п.п., 90% [{ci[0]:+.1f}, {ci[1]:+.1f}], групп камер {len(ni)};", chk)
    return {"videos": len(both), "of": len(want), **out, "diff_pp": float(100 * dl.sum() / ni.sum()), "ci": ci.tolist(),
            "checks": chk, "pass": all(chk.values())}


# ---------- падение ----------

class Remap:
    """ROOT для sim_search: папка записей — другая, остальные пути прежние."""

    def __init__(self, base):
        self.base = str(base)

    def __truediv__(self, p):
        old = "data/processed/fall/trace_v5/"
        return Path(self.base) / str(p)[len(old):] if str(p).startswith(old) else ROOT / p


def _init(base, prm, weights) -> None:
    import sim_search as ss
    ss._init({**prm, "weights": weights}, {}, weights)
    import torch
    sds = torch.load(ROOT / weights, map_location="cpu", weights_only=False)["state_dicts"]
    ss._W["nets"].append(ss._Ensemble(sds))                      # номер 5 — все сети: для источника, которого модель не видела
    ss.ROOT = Remap(base)


def _one(job):
    import sim_search as ss
    vid, ev, *_ = ss.run_one(job)
    return vid, ev


def play(model: str, rows, weights: str, hare_new: bool) -> dict:
    from train_v5 import assign_folds
    from videos_v5 import read
    folds = assign_folds([r for r in read() if r.role == "dev"])
    prm = json.loads((ROOT / "reports/eval/fall_v5_candidate.json").read_text(encoding="utf-8"))
    jobs = [(r, 5 if hare_new and r.source == "hare" else folds[r.group]) for r in rows]
    jobs.sort(key=lambda j: -j[0].duration_s)
    with Pool(3, initializer=_init, initargs=(OUT / model / "fall", prm, weights)) as pool:
        return dict(pool.imap_unordered(_one, jobs, chunksize=4))


def cmp_fall(new: str) -> dict:
    from sim_a import mcnemar
    all_rows = fall_rows()
    rows = [r for r in all_rows if all((OUT / m / "fall" / f"{r.video_id}.npz").exists() for m in ("yolo26n", new))]
    print(f"ПАДЕНИЕ: роликов с обеими записями {len(rows)} из {len(all_rows)}")
    hare = [r for r in rows if r.source == "hare"]
    ev = {}
    for m in ("yolo26n", new):
        ev[m] = {"v5_a": play(m, rows, "weights/fall/v5_a.pt", False), "nohare": play(m, hare, "weights/fall/v5_a_nohare.pt", True)}

    def hit(m, net, r):
        return any(t <= r.duration_s for t in ev[m][net][r.video_id])
    bad = leaked("fall")
    main = [(r, "nohare") for r in hare] + [(r, "v5_a") for r in rows if r.source == "gmdcsa24"]
    main = [x for x in main if x[0].video_id not in bad]
    pos, neg = [x for x in main if x[0].label == "positive"], [x for x in main if x[0].label == "negative"]
    meva = [r for r in rows if r.source == "meva" and r.video_id not in bad]
    out = {}
    for m in ev:
        cnt = lambda q: [sum(hit(m, n, r) for r, n in q), len(q)]  # noqa: E731
        out[m] = {"found": cnt(pos), "hare_new_room": cnt([x for x in pos if x[0].source == "hare"]),
                  "gmdcsa24": cnt([x for x in pos if x[0].source == "gmdcsa24"]), "adl": cnt(neg),
                  "adl_hare": cnt([x for x in neg if x[0].source == "hare"]),
                  "meva_fp": sum(len(ev[m]["v5_a"][r.video_id]) for r in meva), "meva_h": round(sum(r.duration_s for r in meva) / 3600, 2),
                  "ref_hare_known_room": cnt([(r, "v5_a") for r in hare if r.label == "positive"]),
                  "ref_le2i": cnt([(r, "v5_a") for r in rows if r.source == "le2i" and r.label == "positive"]),
                  "ref_urfall": cnt([(r, "v5_a") for r in rows if r.source == "urfall" and r.label == "positive"])}
    n, s = out["yolo26n"], out[new]
    up, dn, p = mcnemar(*({r.video_id: hit(m, net, r) for r, net in pos} for m in ("yolo26n", new)))
    rate = lambda x: 100 * x[0] / max(x[1], 1)  # noqa: E731
    chk = {"найдено не меньше": s["found"][0] >= n["found"][0], "MEVA не больше": s["meva_fp"] <= n["meva_fp"],
           "обычных с тревогой <= +1 п.п.": rate(s["adl"]) <= rate(n["adl"]) + 1}
    for m in out:
        print(" ", m, json.dumps(out[m], ensure_ascii=False))
    print(f"  новых находок +{up}, потерь -{dn}, p={p:.4f};", chk)
    return {"videos": len(rows), "of": len(all_rows), **out, "gain": up, "loss": dn, "p": p, "checks": chk, "pass": all(chk.values())}


def main(new: str) -> None:
    import torch
    torch.set_num_threads(4)
    res = {}
    for name, f, sub in (("fall", cmp_fall, "fall"), ("fight", cmp_fight, "fight")):
        if (OUT / new / sub).exists():
            res[name] = f(new)
    full = len(res) == 2 and all(r["videos"] == r["of"] for r in res.values())
    print("ИТОГ:", ("ПРОШЛА" if all(r["pass"] for r in res.values()) else "НЕ ПРОШЛА") if full else "записи ещё не полные, решение не принимать")
    if full:
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / f"result_{new}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
