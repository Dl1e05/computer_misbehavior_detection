"""M4: правило падения на записанных треках/скелетах (training/fall/trace.py) — варианты за секунды, только dev.

    python training/fall/simulate.py --check                     # параметры cam-fall: события = настоящему прогону
    python training/fall/simulate.py --set fall.fall_window_s=2 --set fall.drop_ratio=0.25
    python training/fall/simulate.py --grid                      # перебор по правилу выбора FALL_M4.md

Метрики — тем же сопоставлением, что eval_events.py (окно [начало − 1 с, конец + 2 с], ролик + 5 с удержания).
Правило выбора (FALL_M4.md): max recall на падениях Le2i dev при ложных на ADL dev ≤ 10% роликов и
MEVA dev ≤ 0.5/ч; при равенстве — меньше задержка p95.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_events import HOLD_S, rule_params  # noqa: E402
from vision.analytics.tracker import Track  # noqa: E402
from vision.eval.datasets import read_intervals, read_manifest  # noqa: E402
from vision.eval.matching import match_video, summarize  # noqa: E402
from vision.rules.base import RuleContext  # noqa: E402
from vision.rules.fall import FallRule  # noqa: E402

TRACE = ROOT / "data" / "processed" / "fall" / "trace"
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
ADL_MAX = 0.10          # FALL_M4.md: ложные на ADL dev ≤ 10% роликов
MEVA_MAX = 0.5          # и MEVA dev ≤ 0.5 в час


def load(video_id: str) -> dict | None:
    f = TRACE / f"{video_id}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:          # каждый z[key] заново распаковывает массив — читаем по разу
        d = {k: z[k] for k in z.files}
    frames = defaultdict(list)
    for i, (fi, tid, bb, cf) in enumerate(zip(d["fi"].tolist(), d["tid"].tolist(), d["bbox"].tolist(), d["conf"].tolist())):
        kp = d["kp"][i]
        frames[fi].append((Track(tid, tuple(bb), cf, 0), None if np.isnan(kp[0, 0]) else kp.copy()))
    return {"ts": d["ts"], "wh": tuple(int(x) for x in d["wh"]), "frames": frames, "ev": d["ev"].tolist()}


def run_rule(tr: dict, params: dict, cid: str) -> list[float]:
    rule = FallRule(cid, params)
    w, h = tr["wh"]
    out = []
    for fi, t in enumerate(tr["ts"]):
        items = tr["frames"].get(fi, [])
        ctx = RuleContext(cid, T0 + timedelta(seconds=float(t)), w, h, [x[0] for x in items],
                          poses={x[0].track_id: x[1] for x in items if x[1] is not None})
        out += [round((d.occurred_at - T0).total_seconds(), 3) for d in rule.update(ctx)]
    return out


def evaluate(rows, ivs, events: dict[str, list[float]]) -> dict:
    hold = HOLD_S["fall"]
    by = defaultdict(list)
    for iv in ivs:
        if iv.type == "fall":
            by[iv.video_id].append(iv)
    res = {}
    for r in rows:
        dur = r.duration_s + hold
        intervals = [(iv.start_s, dur if iv.to_end else iv.end_s) for iv in by.get(r.video_id, [])]
        res[r.video_id] = match_video(r.video_id, dur, intervals, events.get(r.video_id, []))
    part = lambda f: summarize([res[r.video_id] for r in rows if f(r)])  # noqa: E731
    adl = [r for r in rows if r.label == "negative" and r.source != "meva"]
    adl_fp = sum(1 for r in adl if res[r.video_id].fp) / max(1, len(adl))
    out = {
        "le2i": part(lambda r: r.source == "le2i"),
        "gmdcsa24": part(lambda r: r.source == "gmdcsa24"),
        "urfall_side": part(lambda r: r.source == "urfall" and "side" in r.tags),
        "urfall_overhead": part(lambda r: r.source == "urfall" and "overhead" in r.tags),
        "meva": part(lambda r: r.source == "meva"),
        "adl_fp_rate": round(adl_fp, 3), "adl_n": len(adl),
        "adl_fp_ids": [r.video_id for r in adl if res[r.video_id].fp],
    }
    le = out["le2i"]
    out["ok"] = adl_fp <= ADL_MAX and (out["meva"]["fp_per_hour"] or 0) <= MEVA_MAX
    out["key"] = (le["recall"] or 0, -(le["delay_p95_s"] or 99))
    return out


def line(name: str, m: dict) -> str:
    f = lambda s: f"{m[s]['tp']}/{m[s]['tp'] + m[s]['fn']}"  # noqa: E731
    return (f"{name:<40} Le2i {f('le2i'):>7} p95 {m['le2i']['delay_p95_s']}  GMD {f('gmdcsa24'):>6}  "
            f"UR сбоку {f('urfall_side'):>5} сверху {f('urfall_overhead'):>5}  ADL ложн {m['adl_fp_rate']:.3f}  "
            f"MEVA {m['meva']['fp']} ({m['meva']['fp_per_hour']}/ч)  {'OK' if m['ok'] else '--'}")


_W: dict = {}


def _init() -> None:
    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv") if r.task == "fall" and r.split == "dev"]
    traces = {r.video_id: load(r.video_id) for r in rows}
    _W["rows"] = [r for r in rows if traces[r.video_id] is not None]
    _W["traces"], _W["ivs"] = traces, read_intervals(ROOT / "data/annotations/events.csv")


def _eval(params: dict) -> dict:
    ev = {r.video_id: run_rule(_W["traces"][r.video_id], params, r.video_id) for r in _W["rows"]}
    return evaluate(_W["rows"], _W["ivs"], ev)


GRID = {   # FALL_M4.md: окно падения, опускание, торс/рамка, неподвижность
    "fall_window_s": [1.0, 1.5, 2.0, 2.5],
    "drop_ratio": [0.15, 0.2, 0.25, 0.3],
    "torso_angle_deg": [45, 60],
    "aspect_ratio": [0.8, 1.0, 1.2],
    "still_s": [2.0, 3.0],
    "still_motion": [0.05, 0.08],
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--check", action="store_true", help="сравнить с событиями настоящего прогона")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)))
    a = p.parse_args()

    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv") if r.task == "fall" and r.split == "dev"]
    traces = {r.video_id: load(r.video_id) for r in rows}
    missing = [v for v, t in traces.items() if t is None]
    if missing:
        print(f"нет записи для {len(missing)} роликов (сначала training/fall/trace.py), напр. {missing[:3]}")
        rows = [r for r in rows if traces[r.video_id] is not None]
    ivs = read_intervals(ROOT / "data/annotations/events.csv")
    base = rule_params("fall", None, a.set)

    def run(params):
        return {r.video_id: run_rule(traces[r.video_id], params, r.video_id) for r in rows}

    if a.check:
        ev = run(rule_params("fall", None, []))
        bad = [v for v in ev if [round(x, 3) for x in traces[v]["ev"]] != ev[v]]
        print(f"сверка с прогоном: {len(rows) - len(bad)}/{len(rows)} роликов совпали" + (f"; расхождения {bad[:10]}" if bad else ""))
    if not a.grid:
        print(line(json.dumps({k: v for k, v in base.items()}, ensure_ascii=False)[:40], evaluate(rows, ivs, run(base))))
        return

    keys = list(GRID)
    combos = [dict(base) | dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    print(f"вариантов: {len(combos)}, процессов {a.jobs}", flush=True)
    results = []
    with Pool(a.jobs, initializer=_init) as pool:
        for i, m in enumerate(pool.imap(_eval, combos, chunksize=2), 1):
            results.append((combos[i - 1], m))
            if i % 20 == 0:
                print(f"  {i}/{len(combos)}", flush=True)
    results.sort(key=lambda x: (x[1]["ok"], x[1]["key"]), reverse=True)
    out = ROOT / "reports" / "eval" / f"fall_m4_grid_{datetime.now():%Y%m%d-%H%M}.json"
    out.write_text(json.dumps([{"params": pr, **{k: v for k, v in m.items() if k != 'key'}} for pr, m in results],
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(line("cam-fall (правило 1.0)", evaluate(rows, ivs, run(base))))
    for pr, m in results[:a.top]:
        print(line(",".join(f"{k[:6]}={pr[k]}" for k in keys), m))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
