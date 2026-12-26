"""Правило «лежит на полу» на записанных скелетах: протокол — reports/eval/FALL_FLOOR.md, раздел 2. Видеокарта не нужна.

    python training/fall/check_floor.py            # -> reports/eval/fall_floor.json

Ответы модели — сети рецепта old из FALL_V8 (комнату ролика не видели) и v5_a на людях SAFER из части выбора.
Скамеек здесь нет: кадров в записи скелетов нет, поэтому ложных на скамейках может быть только больше, чем в работе.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import timedelta
from multiprocessing import Pool

import numpy as np

from data_v5 import ROOT, load_trace
from select_model import LookupRule
from sim_v5 import T0, near_hot
from train_safer import V5, acts_of, safer_rows
from train_v8 import fall_list, read_v8
from vision.analytics.tracker import Track
from vision.rules.base import RuleContext

SEEDS, AFTER = (0, 1, 2), (5.0, 8.0)
BED = "adl_lying"


def play(tr, probs, sel, after) -> list[tuple[str, float]]:
    rule = LookupRule("sim", {**V5, "floor": {"after_s": after, "benches": False}}, probs)
    by = defaultdict(list)
    for i in np.flatnonzero(sel):
        kp = tr["kp"][i]
        by[int(tr["fi"][i])].append((Track(int(tr["tid"][i]), tuple(tr["bbox"][i].tolist()), float(tr["conf"][i]), 0), None if np.isnan(kp[0, 0]) else kp))
    out = []
    for fi, t in enumerate(tr["ts"]):
        it = by.get(fi, [])
        ctx = RuleContext("sim", T0 + timedelta(seconds=float(t)), *tr["wh"], [x[0] for x in it], poses={x[0].track_id: x[1] for x in it if x[1] is not None})
        out += [(d.incident_type, round((d.occurred_at - T0).total_seconds(), 2)) for d in rule.update(ctx)]
    return out


def events(name, rows) -> dict:
    """video_id -> {after: [(тип, секунда)]} внутри записи; треки, где модель хоть раз сказала «падает» или «на полу»."""
    z = np.load(ROOT / f"runs/fall/{name}/oof.npz")
    ids, vid, fi, tid, pr = list(z["video_ids"]), z["vid"], z["fi"], z["tid"], z["probs"]
    dur, out = {r.video_id: r.duration_s for r in rows}, {}
    order = np.argsort(vid, kind="stable")
    for part in np.split(order, np.flatnonzero(np.diff(vid[order])) + 1):
        v = ids[vid[part[0]]]
        if v not in dur:
            continue
        hot = np.unique(tid[part][(pr[part, 1] >= 0.5) | (pr[part, 2] >= V5["ground_thr"])])
        if not len(hot):
            continue
        tr = load_trace(v, True)
        k = part[np.isin(tid[part], hot)]
        tb = {(int(f), int(t)): tuple(map(float, q)) for f, t, q in zip(fi[k], tid[k], pr[k])}
        sel = np.isin(tr["tid"], hot) | near_hot(tr, hot)
        out[v] = {a: [e for e in play(tr, tb, sel, a) if e[1] <= dur[v]] for a in AFTER}
    return out


def one(seed) -> dict:
    data = read_v8()
    rows = [r for r, _, _ in data]
    ev, fl, res = events(f"v8_old_s{seed}", rows), fall_list(data), {}
    hours = sum(r.duration_s for r in rows if r.source == "meva") / 3600
    for a in AFTER:
        n = {t: np.zeros(3) for t in (5, 8)}
        calm, bed, mv, mv_fall, bad, delay = np.zeros(2), np.zeros(2), [], 0, [], []
        for r in rows:
            e = ev.get(r.video_id, {}).get(a, [])
            lie, fall = [t for k, t in e if k == "lying_motionless"], [t for k, t in e if k == "fall"]
            for f in fl.get(r.video_id, []):
                for t in n:
                    if f["after"] >= t:
                        x, y = (any(f["hit"][0] <= q <= f["hit"][1] for q in s) for s in (fall, lie))
                        n[t] += [1, x, x or y]
                        if t == 8 and y and not x:
                            delay.append(min(q for q in lie if f["hit"][0] <= q) - f["hit"][0] - 1)
            if r.source == "meva":
                mv += [(r.video_id, t) for t in lie]
                mv_fall += len(fall)
            elif r.label == "negative":
                tags = r.tags.split(";")
                if BED in tags or r.cls in ("NGD", "NGU"):
                    bed += [bool(lie), 1]
                else:
                    calm += [bool(lie), 1]
                    bad += [(r.video_id, lie[0])] if lie else []
        res[a] = {"falls": {str(t): v.astype(int).tolist() for t, v in n.items()}, "meva_lying": mv, "meva_fall": mv_fall, "meva_h": round(hours, 2),
                  "calm": calm.astype(int).tolist(), "calm_list": bad, "bed": bed.astype(int).tolist(), "delay": [round(float(x), 1) for x in delay]}
    return res


def sitting(_=None) -> dict:
    rows = safer_rows(["select"])
    ev, res = events("v7_base", rows), {}
    for a in AFTER:
        s, long, other = np.zeros(2), np.zeros(2), 0
        for r in rows:
            lie = [t for k, t in ev.get(r.video_id, {}).get(a, []) if k == "lying_motionless"]
            for act, b, e in acts_of(r):
                if act == "sit_floor":
                    hit = any(b <= t <= e + 1 for t in lie)
                    s += [hit, 1]
                    long += [hit and e - b >= a, e - b >= a]
            other += len(lie)
        res[a] = {"sit_floor": s.astype(int).tolist(), "sit_floor_long": long.astype(int).tolist(), "all_lying": other}
    return res


def main() -> None:
    with Pool(3) as pool:
        sit = pool.apply_async(sitting)
        runs = pool.map(one, SEEDS, chunksize=1)
        sit = sit.get()
    out = {"runs": runs, "sitting": sit, "checks": {}}
    for a in AFTER:
        q = [r[a] for r in runs]
        m = lambda f: float(np.mean([f(x) for x in q]))                                                # noqa: E731
        n8, base, both = (m(lambda x, i=i: x["falls"]["8"][i]) for i in range(3))
        h, add, fall = q[0]["meva_h"], m(lambda x: len(x["meva_lying"])), m(lambda x: x["meva_fall"])
        calm, s = m(lambda x: x["calm"][0]) / q[0]["calm"][1], sit[a]["sit_floor_long"]
        ok = {"1 польза": both / n8 - base / n8 >= 0.05, "2 MEVA": add / h <= 0.2 and (add + fall) / h <= 0.5,
              "3 обычные": calm <= 0.01, "4 сидят на полу": s[1] > 0 and s[0] <= 0.1 * s[1]}
        out["checks"][a] = {k: bool(v) for k, v in ok.items()}
        print(f"\nafter_s {a}: лежит >= 8 с: v5_a {base:.1f}, вместе {both:.1f} из {n8:.0f}; >= 5 с: "
              f"{m(lambda x: x['falls']['5'][1]):.1f} -> {m(lambda x: x['falls']['5'][2]):.1f} из {q[0]['falls']['5'][0]}")
        print(f"  MEVA {h} ч: новых {add:.1f} ({add / h:.2f}/ч), v5_a {fall:.1f}; обычные ролики {m(lambda x: x['calm'][0]):.1f} из {q[0]['calm'][1]}; "
              f"лежат на кровати/ложатся/встают {m(lambda x: x['bed'][0]):.1f} из {q[0]['bed'][1]}")
        print("  сидят на полу", sit[a], "\n ", out["checks"][a])
        for i, x in enumerate(q):
            print("  запуск", i, "MEVA:", x["meva_lying"], "обычные:", x["calm_list"][:8])
    (ROOT / "reports/eval/fall_floor.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
