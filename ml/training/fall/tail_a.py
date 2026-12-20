"""FALL_V6, раздел 7: сколько находок держится на «хвосте» — последнем кадре, который оценка повторяет 5 с после конца записи.

    python training/fall/tail_a.py

Человек на хвосте неподвижен идеально, в жизни так не бывает. «Внутри записи» — событие не позже конца ролика.
Только dev; это проверка честности прироста, по ней ничего не выбираем.
"""
import json

import sim_a
import sim_search as ss
from data_v5 import ROOT, read
from sim_a import mcnemar, run

BASE = json.loads(ss.CAND.read_text(encoding="utf-8"))
V6A = json.loads((ROOT / "reports/eval/fall_v6a_candidate.json").read_text(encoding="utf-8"))
LOW = {k: V6A[k] for k in ("need_low", "low_ratio")}
VARS = {"v5_a": BASE, "только need_low": {**BASE, **LOW}, "только recall_s": {**BASE, "recall_s": 1.5, "low_ratio": 0.7},
        "только carry_s": {**BASE, "carry_s": 3.0, "low_ratio": 0.7}, "только hold_iou": {**BASE, "hold_iou": 0.7, "low_ratio": 0.7},
        "А без need_low": {**V6A, "need_low": 0}, "А без hold_iou": {**V6A, "hold_iou": 0}, "А": V6A}


def main() -> None:
    rows = [r for r in read() if r.role == "dev" and (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()]
    evs = dict(zip(VARS, run(rows, list(VARS.values()), 5)))
    cuts = {"с хвостом": lambda r, e: bool(e), "внутри записи": lambda r, e: any(t <= r.duration_s for t in e)}
    sets = {s: [r for r in rows if r.source == s and r.label == "positive"] for s in ("hare", "le2i", "gmdcsa24", "urfall")}
    sets["hare >= 5 с"] = [r for r in sets["hare"] if r.duration_s >= 5]
    for cut, f in cuts.items():
        print(f"== {cut}")
        for n, ev in evs.items():
            s = "  ".join(f"{k} {sum(f(r, ev[r.video_id]) for r in q)}/{len(q)}" for k, q in sets.items())
            print(f"  {n:<17}{s}  ложных MEVA {sum(len(ev[r.video_id]) for r in rows if r.source == 'meva')}, "
                  f"роликов ADL {sum(f(r, ev[r.video_id]) for r in rows if r.label == 'negative' and r.source != 'meva')}")
    for cut, f in cuts.items():
        for k, q in sets.items():
            a, b = ({r.video_id: f(r, evs[n][r.video_id]) for r in q} for n in ("v5_a", "А"))
            print(cut, k, "v5_a -> А: +%d -%d, p=%.3f" % mcnemar(a, b))


if __name__ == "__main__":
    main()
