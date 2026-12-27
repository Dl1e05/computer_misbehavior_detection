"""FALL_V5, скорость: как экономия на поиске пропавшего меняет события — НАСТОЯЩЕЕ правило на записи dev.

    python training/fall/sim_search.py                                      # как в кандидате v5
    python training/fall/sim_search.py --set search_delay=true --find find_dt=0.5

Треки детектора — из записи; вместо pose-модели поиска — её же записанные находки (тот же кадр, иначе соседний).
P — честная: каждый ролик считает модель фолда, не видевшая его группу. Поиск, которого в записи не было,
«не находит». Печатает метрики sim_v5 и нагрузку: прогонов поиска на кадр по источникам. Test не читает.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import timedelta
from multiprocessing import Pool

import numpy as np

from data_v5 import ROOT, load_trace, read, truth
from simulate import T0
from sim_v5 import line, metrics
from train_v5 import assign_folds
from vision.analytics.tracker import Track
from vision.rules.base import RuleContext
from vision.rules.fall_model import FallModelRule, _Ensemble
from vision.rules.fall_track import TrackRepair

CAND = ROOT / "reports/eval/fall_v5_candidate.json"
IMG = np.zeros((2, 2, 3), np.uint8)
_W: dict = {}


class Recorded(TrackRepair):
    """TrackRepair, у которого находки — из записи."""

    def load(self, tr) -> None:
        self.rec, self.fi = defaultdict(dict), -1
        for i in np.flatnonzero(tr["raw"] < 0):
            self.rec[int(tr["fi"][i])][int(tr["tid"][i])] = (tuple(tr["bbox"][i].tolist()), float(tr["conf"][i]), tr["kp"][i])

    def update(self, *a, **k):
        self.fi += 1
        return super().update(*a, **k)

    def _search(self, due, image):
        out = []
        for tid in due:
            hit = next((self.rec[f][tid] for f in (self.fi, self.fi - 1, self.fi + 1) if tid in self.rec.get(f, {})), None)
            out.append([hit] if hit else [])
        return out


def _init(prm, find, weights) -> None:
    import torch
    torch.set_num_threads(1)
    sds = torch.load(ROOT / weights, map_location="cpu", weights_only=False)["state_dicts"]
    _W.update(prm=prm, find=find, nets=[_Ensemble([sd]) for sd in sds])


def run_one(job):
    r, fold = job
    with np.load(ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz") as z:
        tr = {k: z[k] for k in z.files}
    tr["raw"] = tr["raw_tid"]
    if not len(tr["fi"]):
        return r.video_id, [], len(tr["ts"]), 0, 0
    rule = FallModelRule("sim", {k: v for k, v in _W["prm"].items() if k not in ("weights", "repair", "finder")})
    rule.scorer = _W["nets"][fold]
    rule.repair = Recorded(lambda *_: [], delay=bool(_W["prm"].get("search_delay")), **_W["find"])
    rule.repair.load(tr)
    by = defaultdict(list)
    for i in np.flatnonzero(tr["raw"] >= 0):
        by[int(tr["fi"][i])].append(i)
    w, h = (int(x) for x in tr["wh"])
    ev = []
    for fi, t in enumerate(tr["ts"]):
        ts, ps = [], {}
        for i in by.get(fi, []):
            tid, kp = int(tr["raw"][i]), tr["kp"][i]
            ts.append(Track(tid, tuple(tr["bbox"][i].tolist()), float(tr["conf"][i]), 0))
            if not np.isnan(kp[0, 0]):
                ps[tid] = kp
        ctx = RuleContext("sim", T0 + timedelta(seconds=float(t)), w, h, ts, poses=ps, image=IMG)
        ev += [round((d.occurred_at - T0).total_seconds(), 3) for d in rule.update(ctx)]
    return r.video_id, ev, len(tr["ts"]), rule.repair.calls, rule.repair.batches


def main() -> None:
    import yaml
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--set", action="append", default=[], help="параметры правила")
    p.add_argument("--find", action="append", default=[], help="параметры TrackRepair")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default="", help="записать события и итог: runs/fall/sim_search/<имя>.json")
    a = p.parse_args()
    def kv(xs):
        return {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in xs)}
    prm = {**json.loads(CAND.read_text(encoding="utf-8")), **kv(a.set)}
    rows = [r for r in read() if r.role == "dev" and (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()]
    folds = assign_folds([r for r in read() if r.role == "dev"])
    jobs = sorted(((r, folds[r.group]) for r in rows), key=lambda j: -j[0].duration_s)
    ev, load = {}, defaultdict(lambda: [0, 0, 0])
    src = {r.video_id: r.source for r in rows}
    with Pool(a.workers, initializer=_init, initargs=(prm, kv(a.find), prm["weights"])) as pool:
        for vid, e, n, c, b in pool.imap_unordered(run_one, jobs, chunksize=4):
            ev[vid] = e
            for i, x in enumerate((n, c, b)):
                load[src[vid]][i] += x
    m = metrics(rows, truth(rows), ev)
    print(line(m))
    print("ADL", json.dumps(m["adl"], ensure_ascii=False))
    print("поиск на кадр (людей / прогонов): " + ", ".join(f"{s} {c / n:.3f}/{b / n:.3f}" for s, (n, c, b) in sorted(load.items())))
    if a.out:
        f = ROOT / "runs/fall/sim_search" / f"{a.out}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"params": prm, "find": kv(a.find), "metrics": m, "load": load, "events": ev}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
