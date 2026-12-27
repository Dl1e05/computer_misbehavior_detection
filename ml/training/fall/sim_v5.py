"""FALL_V5: правило на записи dev с готовыми оценками модели — метрики по источникам и подбор порогов.

    python training/fall/sim_v5.py --rule                                  # правило 1.0 на той же записи
    python training/fall/sim_v5.py --name v5_a --grid                      # подбор по правилу выбора (раздел 3 отчёта)
    python training/fall/sim_v5.py --name v5_a --set fall_thr=0.8 --set down_s=3

Треки независимы, поэтому считаем только те, где P(падает) хоть раз дошла до порога. Задержка — только там, где
размечено начало (не HARE). «Не встал» — не меньше 3 с (ТЗ: проверка отсутствия подъёма). Выбор: max среднего recall (Le2i, HARE) при ADL <= 10% (отдельно старые
источники и отдельно HARE без ходьбы) и MEVA <= 0.5/ч, затем p95.
"""
from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from collections import defaultdict
from datetime import timedelta

import numpy as np

from data_v5 import HOLD, ROOT, load_trace, read, truth
from select_model import LookupRule
from simulate import T0
from vision.analytics.tracker import Track
from vision.eval.matching import match_video, summarize
from vision.inference.pose import iou
from vision.rules.base import RuleContext
from vision.rules.fall import FallRule

GRID = {"fall_thr": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], "ground_thr": [0.3, 0.5, 0.7], "still_s": [2.0, 3.0],
        "down_s": [None, 3.0, 4.0, 5.0], "vanish_s": [None, 4.0], "still_motion": [0.05], "swap_guard": [True]}
BASE_V3 = {"fall_thr": 0.9, "ground_thr": 0.3, "still_s": 2.0, "still_motion": 0.05, "get_up_s": 0.5}


def play(tr, rule, sel=None) -> list[float]:
    by = defaultdict(list)
    for i in (range(len(tr["fi"])) if sel is None else np.flatnonzero(sel)):
        kp = tr["kp"][i]
        by[int(tr["fi"][i])].append((Track(int(tr["tid"][i]), tuple(tr["bbox"][i].tolist()), float(tr["conf"][i]), 0),
                                     None if np.isnan(kp[0, 0]) else kp))
    out, (w, h) = [], tr["wh"]
    for fi, t in enumerate(tr["ts"]):
        it = by.get(fi, [])
        ctx = RuleContext("sim", T0 + timedelta(seconds=float(t)), w, h, [x[0] for x in it],
                          poses={x[0].track_id: x[1] for x in it if x[1] is not None})
        out += [round((d.occurred_at - T0).total_seconds(), 3) for d in rule.update(ctx)]
    return out


def near_hot(tr, hot) -> np.ndarray:
    """Соседи кандидатов (перекрываются в одном кадре): нужны правилу для swap_guard."""
    out, is_hot = np.zeros(len(tr["fi"]), bool), np.isin(tr["tid"], hot)
    near = set()
    by = defaultdict(list)
    for i in np.flatnonzero(is_hot):
        by[int(tr["fi"][i])].append(tr["bbox"][i])
    for i in np.flatnonzero(~is_hot):
        if int(tr["tid"][i]) not in near and any(iou(tr["bbox"][i], b) > 0.1 for b in by.get(int(tr["fi"][i]), [])):
            near.add(int(tr["tid"][i]))
    return out | np.isin(tr["tid"], list(near)) if near else out


def load_scored(name: str, rows, hot_thr: float = 0.5) -> dict:
    """video_id -> (запись, выбор треков-кандидатов, {(кадр, трек): p}) только для треков, где P(падает) >= 0.5."""
    z = np.load(ROOT / "runs/fall" / name / "oof.npz")
    ids, rep = list(z["video_ids"]), bool(z["repaired"]) if "repaired" in z.files else False
    vid, fi, tid, pr = z["vid"], z["fi"], z["tid"], z["probs"]
    out, want = {}, {r.video_id for r in rows}
    order = np.argsort(vid, kind="stable")
    cuts = np.flatnonzero(np.diff(vid[order])) + 1
    for part in np.split(order, cuts):
        v = ids[vid[part[0]]]
        if v not in want:
            continue
        hot = np.unique(tid[part][pr[part, 1] >= hot_thr])
        if not len(hot):
            out[v] = (None, None, None)
            continue
        tr = load_trace(v, rep)
        k = part[np.isin(tid[part], hot)]
        out[v] = (tr, np.isin(tr["tid"], hot) | near_hot(tr, hot),
                  {(int(f), int(t)): tuple(map(float, q)) for f, t, q in zip(fi[k], tid[k], pr[k])})
    return out


_W: dict = {}


def _init(name, rows, gt, hot_thr=0.5) -> None:
    _W.update(rows=rows, gt=gt, data=load_scored(name, rows, hot_thr))
    _W["top"] = {v: max(p[1] for p in tb.values()) if tr else 0.0 for v, (tr, _, tb) in _W["data"].items()}


def _run(prm) -> dict:
    ev = {v: play(tr, LookupRule("sim", prm, tb), sel) if _W["top"][v] >= prm["fall_thr"] else []
          for v, (tr, sel, tb) in _W["data"].items()}
    return metrics(_W["rows"], _W["gt"], ev)


def metrics(rows, gt, events) -> dict:
    res = {r.video_id: match_video(r.video_id, r.duration_s + HOLD, gt[r.video_id], events.get(r.video_id, []))
           for r in rows}
    out = {}
    for s in ("le2i", "hare", "gmdcsa24", "urfall"):
        pos = [res[r.video_id] for r in rows if r.source == s and r.label == "positive"]
        if pos:
            m = summarize(pos)
            out[s] = {"tp": m["tp"], "n": m["intervals"], "recall": m["recall"],
                      "p95": None if s == "hare" else m["delay_p95_s"], "p50": None if s == "hare" else m["delay_p50_s"]}
    adl = defaultdict(list)
    for r in rows:
        if r.label == "negative" and r.source != "meva":
            adl[r.source + (":" + r.cls if r.cls else "")].append(bool(res[r.video_id].fp))
    out["adl"] = {k: [sum(v), len(v)] for k, v in sorted(adl.items())}
    def rate(f):
        v = [x for k, vs in adl.items() if f(k) for x in vs]
        return round(sum(v) / max(1, len(v)), 4)
    out["adl_all"] = rate(lambda k: True)
    out["adl_old"] = rate(lambda k: not k.startswith("hare"))
    out["adl_hare"] = rate(lambda k: k.startswith("hare") and k != "hare:WALK")     # ходьба размывает долю
    out["adl_ngd"] = rate(lambda k: k == "hare:NGD")                                # «лёг сам»
    out["adl_rate"] = max(out["adl_old"], out["adl_hare"])
    mv = summarize([res[r.video_id] for r in rows if r.source == "meva"])
    out["meva_fp"], out["meva_h"], out["meva_per_h"] = mv["fp"], round(mv["calm_hours"], 2), mv["fp_per_hour"] or 0.0
    main_ = [out[s]["recall"] or 0 for s in ("le2i", "hare") if s in out]
    out["score"] = round(float(np.mean(main_)), 4) if main_ else 0.0
    out["p95"] = max([out[s]["p95"] or 99 for s in ("le2i",) if s in out], default=99)
    out["ok"] = out["adl_rate"] <= 0.10 and out["meva_per_h"] <= 0.5
    return out


def line(m) -> str:
    rec = "  ".join(f"{s} {m[s]['tp']}/{m[s]['n']}" + (f" p95 {m[s]['p95']}" if m[s]["p95"] else "")
                    for s in ("le2i", "hare", "gmdcsa24", "urfall") if s in m)
    return (f"{m['score']:.3f} {'OK' if m['ok'] else '--'} {rec}  ADL старые {m['adl_old']:.3f} HARE {m['adl_hare']:.3f} лёг сам {m['adl_ngd']:.3f}  "
            f"MEVA {m['meva_fp']} ({m['meva_per_h']}/ч на {m['meva_h']} ч)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name")
    p.add_argument("--rule", action="store_true")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--source", default="")
    p.add_argument("--fall-thr", default="", help="другие пороги P(падает) для --grid через запятую")
    p.add_argument("--suffix", default="", help="добавка к имени файла с сеткой")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    import yaml
    src = [s for s in a.source.split(",") if s]
    rows = [r for r in read() if r.role == "dev" and (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()
            and (not src or r.source in src)]
    gt = truth(rows)
    if a.rule:
        from eval_events import rule_params
        prm = rule_params("fall", None, [])
        for rep in (False, True):
            ev = {r.video_id: play(load_trace(r.video_id, rep), FallRule("sim", prm)) for r in rows}
            print("правило 1.0" + (" + поиск пропавшего" if rep else ""), line(metrics(rows, gt, ev)), flush=True)
        return
    z = np.load(ROOT / "runs/fall" / a.name / "oof.npz")
    scored = set(z["video_ids"][np.unique(z["vid"])].tolist())
    scored |= {r.video_id for r in rows if r.video_id not in scored and not len(load_trace(r.video_id)["fi"])}  # пустая сцена
    skipped = [r for r in rows if r.video_id not in scored]
    if skipped:                                  # без оценок модели ролик выглядел бы «без событий» и занижал ложные
        print(f"модель не считала {len(skipped)} роликов — в замер не входят", flush=True)
    rows = [r for r in rows if r.video_id in scored]
    grid = {**GRID, **({"fall_thr": [float(x) for x in a.fall_thr.split(",")]} if a.fall_thr else {})}
    lo = min(0.5, *grid["fall_thr"])
    _init(a.name, rows, gt, lo)
    run = _run
    print("пороги v3   ", line(run(BASE_V3)), flush=True)
    if not a.grid:
        m = run({**BASE_V3, **{k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}})
        print(line(m), json.dumps(m["adl"], ensure_ascii=False), sep="\n")
        return
    prms = [{**BASE_V3, **dict(zip(GRID, vals))} for vals in itertools.product(*grid.values())]
    _W.clear()                                                  # память: данные держат только рабочие процессы
    with Pool(a.workers, initializer=_init, initargs=(a.name, rows, gt, lo)) as pool:
        res = list(zip(pool.imap(_run, prms, chunksize=4), prms))
    res.sort(key=lambda x: (x[0]["ok"], x[0]["score"], -x[0]["p95"]), reverse=True)
    for m, prm in res[:a.top]:
        print(line(m), {k: prm[k] for k in GRID})
    print("ADL лучшего:", json.dumps(res[0][0]["adl"], ensure_ascii=False))
    out = ROOT / "reports/eval" / f"fall_v5_select_{a.name}{a.suffix}.json"
    out.write_text(json.dumps([{"params": q, **m} for m, q in res], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
