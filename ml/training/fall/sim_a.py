"""FALL_V6, раздел 7: варианты «лежит» и удержания трека без переобучения — только dev.

    python training/fall/sim_a.py --prepare                                 # один раз: треки + честные P, как в узле
    python training/fall/sim_a.py --set hold_iou=0.6 --set recall_s=3       # один вариант поверх v5_a
    python training/fall/sim_a.py --grid                                    # сетка + перекрёстная цифра по 5 фолдам

--prepare гоняет настоящее правило (TrackRepair + модель фолда, не видевшей человека) на записи trace_v5 и запоминает
треки и вероятности; варианты правила после этого считаются без модели. Сетка: вариант для фолда k выбран по остальным
четырём и применён к k — сумма по фолдам и есть честная цифра. Test не читает.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
from collections import defaultdict
from datetime import timedelta
from math import comb
from multiprocessing import Pool

import numpy as np

import sim_search as ss
from data_v5 import HOLD, ROOT, read, truth
from select_model import LookupRule
from sim_v5 import line, metrics
from simulate import T0
from train_v5 import assign_folds
from vision.analytics.tracker import Track
from vision.eval.matching import match_video
from vision.rules.base import RuleContext
from vision.rules.fall_model import FallModelRule

OUT = ROOT / "runs/fall/sim_a"
GRID = {"hold_iou": [0, 0.5, 0.6, 0.7, 0.8], "recall_s": [0, 2, 3, 5], "carry_s": [0, 3, 5], "vanish_s": [None]}
_W: dict = {}


class Recorder(FallModelRule):
    """Правило v5_a, которое по пути записывает, что увидело: (кадр, id, рамка, conf, скелет, P)."""

    log: list = []

    def probs(self, ctx, x):
        p = super().probs(ctx, x)
        for t, q in zip(ctx.tracks, p):
            kp = (ctx.poses or {}).get(t.track_id)
            self.log.append((self.repair.fi, t.track_id, t.bbox, t.conf, kp, q))
        return p


def _record(job):
    r, _ = job
    ss.FallModelRule, Recorder.log = Recorder, []
    _, ev, *_ = ss.run_one(job)
    with np.load(ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz") as z:
        ts, wh = z["ts"], tuple(int(x) for x in z["wh"])
    g = Recorder.log
    return r.video_id, {
        "ts": ts, "wh": wh, "ev": ev, "fi": np.asarray([x[0] for x in g], np.int32), "tid": np.asarray([x[1] for x in g], np.int64),
        "bbox": np.asarray([x[2] for x in g], np.float32).reshape(-1, 4), "conf": np.asarray([x[3] for x in g], np.float32),
        "kp": np.asarray([np.full((17, 3), np.nan) if x[4] is None else x[4] for x in g], np.float32).reshape(-1, 17, 3),
        "p": np.asarray([x[5] for x in g], np.float32).reshape(-1, 3)}


def play(d: dict, prm: dict) -> list[float]:
    """События варианта. Куски, где давно никто не падал, пропускаем: правило там ничего не помнит."""
    if not len(d["fi"]) or d["p"][:, 1].max() < prm["fall_thr"]:
        return []
    ts = d["ts"]
    hot = np.unique(d["fi"][d["p"][:, 1] >= min(prm["fall_thr"], 0.5)])
    use = np.zeros(len(ts), bool)                             # born куска позже настоящего — на ролик это не влияет
    n = int(45 * 8)                                            # хватает на down_s, забывание трека и все памяти правила
    for f in hot:
        use[max(0, f - 40):f + n] = True
    by = defaultdict(list)
    for i in np.flatnonzero(use[d["fi"]]):
        by[int(d["fi"][i])].append(i)
    rule = LookupRule("sim", {k: v for k, v in prm.items() if k not in ("repair", "finder", "device")}, {})
    out, (w, h) = [], d["wh"]
    for fi in np.flatnonzero(use):
        it = by.get(int(fi), [])
        rule.table = {(int(fi), int(d["tid"][i])): tuple(d["p"][i].tolist()) for i in it}
        rule.frame = int(fi) - 1
        ctx = RuleContext("sim", T0 + timedelta(seconds=float(ts[fi])), w, h,
                          [Track(int(d["tid"][i]), tuple(d["bbox"][i].tolist()), float(d["conf"][i]), 0) for i in it],
                          poses={int(d["tid"][i]): d["kp"][i] for i in it if not np.isnan(d["kp"][i, 0, 0])})
        out += [round((e.occurred_at - T0).total_seconds(), 3) for e in rule.update(ctx)]
    return out


def _init() -> None:
    with (OUT / "dev.pkl").open("rb") as fh:
        _W["data"] = pickle.load(fh)


def _job(a):
    vid, prms = a
    return vid, [play(_W["data"][vid], p) for p in prms]


def run(rows, prms, workers) -> list[dict[str, list[float]]]:
    out = [{} for _ in prms]
    with Pool(workers, initializer=_init) as pool:
        for vid, evs in pool.imap_unordered(_job, [(r.video_id, prms) for r in sorted(rows, key=lambda r: -r.duration_s)], chunksize=2):
            for o, e in zip(out, evs):
                o[vid] = e
    return out


def hits(rows, gt, ev) -> dict[str, bool]:
    return {f"{r.video_id}#{i}": ok for r in rows if r.label == "positive"
            for i, ok in enumerate(_matched(r, gt[r.video_id], ev.get(r.video_id, [])))}


def _matched(r, iv, ev):
    return [bool(match_video(r.video_id, r.duration_s + HOLD, [x], ev).tp) for x in iv]


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    """(новых находок, потерь, p двусторонний) — точный биномиальный."""
    up, dn = sum(b[k] and not a[k] for k in a), sum(a[k] and not b[k] for k in a)
    n, k = up + dn, min(up, dn)
    return up, dn, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def better(m, meva: float = 0.5) -> tuple:
    return m["ok"] and m["adl_ngd"] <= 0.10 and m["meva_per_h"] <= meva, m["score"], -m["p95"]


REAL = ("hare", "le2i", "gmdcsa24")


def inside(rows, ev) -> dict[str, dict[str, bool]]:
    """Найдено событием внутри записи: без 5 с повтора последнего кадра, на котором человек неподвижен всегда."""
    return {s: {r.video_id: any(t <= r.duration_s for t in ev[r.video_id]) for r in rows if r.source == s and r.label == "positive"}
            for s in REAL}


def main() -> None:
    import yaml
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--axis", action="append", default=[], help="ось сетки: hold_iou=0,0.6")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--meva", type=float, default=0.5, help="допуск ложных в час на MEVA при выборе (запас к 0.5)")
    p.add_argument("--inside", action="store_true", help="выбирать по событиям внутри записи (попытка 2)")
    p.add_argument("--out", default="")
    a = p.parse_args()
    base = json.loads(ss.CAND.read_text(encoding="utf-8"))
    rows = [r for r in read() if r.role == "dev" and (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()]
    folds = assign_folds([r for r in read() if r.role == "dev"])
    gt = truth(rows)
    if a.prepare:
        OUT.mkdir(parents=True, exist_ok=True)
        with Pool(a.workers, initializer=ss._init, initargs=(base, {}, base["weights"])) as pool:
            jobs = sorted(((r, folds[r.group]) for r in rows), key=lambda j: -j[0].duration_s)
            data = dict(pool.imap_unordered(_record, jobs, chunksize=4))
        with (OUT / "dev.pkl").open("wb") as fh:
            pickle.dump(data, fh, protocol=4)
        print("записано", len(data), line(metrics(rows, gt, {v: d["ev"] for v, d in data.items()})))
        return
    fixed = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    if not a.grid:
        evs = run(rows, [base, {**base, **fixed}], a.workers)
        ms = [metrics(rows, gt, e) for e in evs]
        for n, m in zip(("v5_a", "вариант"), ms):
            print(f"{n:<8}", line(m), json.dumps(m["adl"], ensure_ascii=False))
        for s in ("hare", "le2i", "gmdcsa24", "urfall"):
            x = [hits([r for r in rows if r.source == s], gt, e) for e in evs]
            print(s, "нашёл +%d, потерял -%d, p=%.4f" % mcnemar(*x))
        if a.out:
            (OUT / f"{a.out}.json").write_text(json.dumps({"params": fixed, "metrics": ms[1], "events": evs[1], "base": evs[0]},
                                                          ensure_ascii=False), encoding="utf-8")
        return
    grid = {k: yaml.safe_load(f"[{v}]") for k, v in (s.split("=", 1) for s in a.axis)} or GRID
    prms = [{**base, **fixed, **dict(zip(grid, v))} for v in itertools.product(*grid.values())]
    evs = run(rows, [base, *prms], a.workers)
    old, evs = evs[0], evs[1:]
    ms = [metrics(rows, gt, e) for e in evs]
    if a.inside:
        def rank(rs, i):
            return better(metrics(rs, gt, evs[i]), a.meva)[0], sum(sum(x.values()) for x in inside(rs, evs[i]).values())
    else:
        def rank(rs, i):
            return better(metrics(rs, gt, evs[i]), a.meva)
    order = sorted(range(len(prms)), key=lambda i: rank(rows, i), reverse=True)
    print("v5_a    ", line(metrics(rows, gt, old)))
    for i in order[:a.top]:
        print("OK" if better(ms[i], a.meva)[0] else "--", line(ms[i]), {k: prms[i][k] for k in grid},
              "внутри", [sum(x.values()) for x in inside(rows, evs[i]).values()])
    cross = {}
    for k in range(5):
        rest = [r for r in rows if folds[r.group] != k]
        i = max(range(len(prms)), key=lambda i: rank(rest, i))
        print(f"фолд {k}: по остальным выбран", {q: prms[i][q] for q in grid})
        cross.update({r.video_id: evs[i][r.video_id] for r in rows if folds[r.group] == k})
    m = metrics(rows, gt, cross)
    print("ПЕРЕКРЁСТНО", line(m), json.dumps(m["adl"], ensure_ascii=False))
    for s in ("hare", "le2i", "gmdcsa24", "urfall"):
        x = [hits([r for r in rows if r.source == s], gt, e) for e in (old, cross)]
        print(s, "нашёл +%d, потерял -%d, p=%.4f" % mcnemar(*x))
    u, v = inside(rows, old), inside(rows, cross)
    for s in REAL:
        print("внутри записи", s, sum(u[s].values()), "->", sum(v[s].values()), "из", len(u[s]), "+%d -%d, p=%.4f" % mcnemar(u[s], v[s]))
    print("внутри записи, сумма: +%d -%d, p=%.5f" % mcnemar(*({k: b for s in REAL for k, b in x[s].items()} for x in (u, v))))
    if a.out:
        (OUT / f"{a.out}.json").write_text(json.dumps(
            {"grid": grid, "cross": m, "best": {k: prms[order[0]][k] for k in grid},
             "all": [{"params": {k: q[k] for k in grid}, "metrics": m_} for q, m_ in zip(prms, ms)]}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
