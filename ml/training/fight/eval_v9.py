"""Драка V9: события 1.0.0 и кандидата по трассе одного набора роликов (UCF test v5 / UCF train / демо; FIGHT_V9.md).

Трасса — training/fight/trace_m3.py --files ... --name <set>: конвейер 1.0.0 (M2 -> эпизоды), на каждом вызове
ступени 2 — оценка M3 1.0.0 и признаки Swin3D-T. Подтверждение = первый вызов эпизода с оценкой >= порога (при
confirm_hits 1 это точно повторяет конвейер: J — 12/12, J2 — dev совпал 1:1, FIGHT_UBI.md). Подозрение кандидата —
первый вызов эпизода с оценкой J2 >= suspect2_thr.

    python training/fight/eval_v9.py --set ucf_test --list data/splits/fight_test_v5.txt        # гейт (один раз)
    python training/fight/eval_v9.py --set demo                                                  # демо-ролики
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ML / "training" / "fight"), str(ML / "src")]

from vision.eval.matching import match_video, summarize  # noqa: E402

BASE_THR = 0.9266
CAND = {"name": "K (J2)", "thr": 0.85, "suspect2": 0.6}


def intervals() -> dict[str, list[tuple[float, float]]]:
    iv = defaultdict(list)
    for r in csv.DictReader((ML / "data/annotations/ucf_fight_intervals.csv").open(encoding="utf-8")):
        iv[r["video_id"]].append((float(r["start_s"]), float(r["end_s"])))
    return iv


def j2_heads():
    import torch

    from vision.analytics.fight_video import make_head

    ck = torch.load(ML / "weights/fight_video_m3_j2.pt", map_location="cpu", weights_only=False)
    heads = []
    for st in ck["head_states"]:
        h = make_head(ck["head_in"], ck["head_hidden"])
        h.load_state_dict(st)
        heads.append(h.eval())
    return heads


def first_calls(d, sc, thr) -> list[float]:
    first = {}
    for i in np.flatnonzero(sc >= thr):
        first.setdefault(str(d["ep"][i]), float(d["t"][i]))
    return sorted(first.values())


def evaluate(set_name: str, videos: list[str] | None) -> dict:
    import train_j as J
    import train_j2 as J2

    tr = J.load_set(set_name)
    if videos:
        missing = [v for v in videos if v not in tr]
        if missing:
            sys.exit(f"нет трассы для {len(missing)} роликов: {missing[:5]}")
        tr = {v: tr[v] for v in videos}
    iv = intervals()
    j2 = J2.scores(tr, j2_heads())
    out = {}
    for name, sc_of, thr in (("1.0.0", lambda v: np.where(tr[v]["ok"], tr[v]["p0"], 0.0), BASE_THR),
                             (CAND["name"], lambda v: j2[v], CAND["thr"])):
        res, susp = [], 0
        for v, d in tr.items():
            ev = first_calls(d, sc_of(v), thr) if len(d["t"]) else []
            res.append(match_video(v, float(d["dur"]), iv.get(v, []), ev, 1.0, 2.0))
            if name == "1.0.0":
                susp += len({str(e) for e in d["ep"]})
            else:
                susp += len(first_calls(d, j2[v], CAND["suspect2"])) if len(d["t"]) else 0
        fights = [r for r in res if r.intervals]
        normal = [r for r in res if not r.intervals]
        s_all, s_f, s_n = summarize(res), summarize(fights), summarize(normal)
        out[name] = {"found": s_f["tp"], "intervals": s_f["intervals"],
                     "fp_normal": s_n["fp"], "normal_hours": round(s_n["calm_hours"], 2),
                     "fp_per_hour_normal": s_n["fp_per_hour"],
                     "fp_fight_videos_outside": s_f["fp"], "fp_per_hour_all": s_all["fp_per_hour"],
                     "delay_p50": s_f["delay_p50_s"], "delay_p95": s_f["delay_p95_s"],
                     "suspicions": susp, "_res": res}
    # задержка на драках, найденных обоими
    a, b = out["1.0.0"]["_res"], out[CAND["name"]]["_res"]
    da, db = [], []
    for ra, rb in zip(a, b):
        hit_a = {i: t for i, t in _first_hits(ra)}
        hit_b = {i: t for i, t in _first_hits(rb)}
        for i in hit_a.keys() & hit_b.keys():
            da.append(hit_a[i])
            db.append(hit_b[i])
    for k, d in (("1.0.0", da), (CAND["name"], db)):
        out[k]["common_found"] = len(d)
        out[k]["delay_p95_common"] = round(float(np.percentile(d, 95)), 1) if d else None
        out[k].pop("_res")
    return out


def _first_hits(r):
    """[(индекс интервала, задержка первого события)] одного VideoResult."""
    out = []
    for i, (s, e) in enumerate(r.intervals):
        ts = [t for t in r.events if s - 1.0 <= t <= e + 2.0]
        if ts:
            out.append((i, max(0.0, min(ts) - s)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--list", help="файл со списком video_id (иначе все ролики трассы)")
    ap.add_argument("--out", help="json с итогом")
    a = ap.parse_args()
    vids = (Path(a.list).read_text(encoding="utf-8").split() if a.list else None)
    res = evaluate(a.set, vids)
    for k, v in res.items():
        print(k, json.dumps(v, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
