"""FALL_V6, раздел 7: ложные v5_a и новой версии на новых часах MEVA — один прогон по записи трекера.

    python training/fall/trace_v5.py --role fp_check --list data/splits/fall_v6_meva_check.csv --no-frames
    python training/fall/fp_a.py А          # попытка 1: check.csv, fall_v6a
    python training/fall/fp_a.py Б          # попытка 2: check2.csv, fall_v6b

Модель — ансамбль из 5 фолдов, как в работе: ни один фолд этих камер не видел. Падений в роликах нет, любое событие — ложное.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import sim_a
import sim_search as ss
from data_v5 import ROOT
from trace_v5 import read_list
from vision.rules.fall_model import _Ensemble

NEW = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in "АБ" else "Б"
LIST, TAG = {"А": ("data/splits/fall_v6_meva_check.csv", "fall_v6a"), "Б": ("data/splits/fall_v6_meva_check2.csv", "fall_v6b")}[NEW]
OLD = {"v5_a": (3, 6.78), NEW: (4, 6.78)}                      # dev: v5_a — как есть, новая — перекрёстно (FALL_V6.md)


def _init(prm) -> None:
    import torch
    torch.set_num_threads(1)
    sds = torch.load(ROOT / prm["weights"], map_location="cpu", weights_only=False)["state_dicts"]
    ss._W.update(prm=prm, find={}, nets=[_Ensemble(sds)])


def _job(r):
    vid, d = sim_a._record((r, 0))
    return vid, d, [sim_a.play(d, p) for p in PRMS]


BASE = json.loads(ss.CAND.read_text(encoding="utf-8"))
PRMS = [BASE, json.loads((ROOT / f"reports/eval/{TAG}_candidate.json").read_text(encoding="utf-8"))]


def main() -> None:
    rows = read_list(LIST)
    miss = [r.video_id for r in rows if not (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()]
    if miss:
        raise SystemExit(f"не записано {len(miss)} роликов: {miss[:3]}")
    res, people = {}, 0.0
    with Pool(4, initializer=_init, initargs=(BASE,)) as pool:
        for vid, d, evs in pool.imap_unordered(_job, rows):
            assert evs[0] == d["ev"], (vid, evs[0], d["ev"])          # повтор v5_a = настоящее правило
            res[vid] = evs
            people += len(d["fi"]) / 8 / 3600
    hours = sum(r.duration_s for r in rows) / 3600
    out = {"hours": round(hours, 2), "person_hours": round(people, 2), "params": PRMS, "events": {}}
    for i, n in enumerate(("v5_a", NEW)):
        ev = {v: e[i] for v, e in sorted(res.items()) if e[i]}
        k = sum(map(len, ev.values()))
        ok, oh = OLD[n]
        out["events"][n] = ev
        out[n] = {"fp": k, "per_h": round(k / hours, 2), "with_dev_per_h": round((k + ok) / (hours + oh), 2),
                  "by_cam": {g: sum(len(res[r.video_id][i]) for r in rows if r.group == g) for g in sorted({r.group for r in rows})}}
        print(n, out[n], ev)
    (ROOT / f"reports/eval/{TAG}_meva_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
