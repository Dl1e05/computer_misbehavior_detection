"""R1: test — ОДИН раз для выбранной головы (THEFT_R1.md, «Test — один раз»). Повторный запуск отказывается.

1. AUC по кадрам на UCF test: ролики классов задачи + 150 обычных (и отдельно по каждому классу + обычные).
   Оценка кадра = максимум окон (2 с), которые его покрывают.
2. События при θ (из train.py): найдено интервалов (допуск 2 с до и после), ложных в час на обычных test, задержка.
3. Ложных в час на MEVA dev (2.7 ч, наши здания) при том же θ.
4. MEVA theft: найдено краж из 5 (для «вандализма» все события там — ложные).

    python training/theft/evaluate.py --task theft
    python training/theft/evaluate.py --task vandalism

Выход: reports/eval/theft_r1_<task>_test.{json,events.csv}; метка runs/theft/<task>/TEST_USED.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from common import RUNS, WEIGHTS, ROOT, WIN_S, events, load, make_head, scores  # noqa: E402
from sets import TASKS, all_videos  # noqa: E402
from vision.eval.matching import match_video, summarize  # noqa: E402

TOL_S = 2.0
FRAME_FPS = 30.0


def frame_scores(p: np.ndarray, t: np.ndarray, dur: float) -> np.ndarray:
    n = max(1, int(round(dur * FRAME_FPS)))
    out = np.full(n, -1.0, np.float32)
    for pi, ti in zip(p, t):
        a, b = int((ti - WIN_S) * FRAME_FPS), int(ti * FRAME_FPS)
        seg = out[max(0, a):min(n, b)]
        np.maximum(seg, pi, out=seg)
    if (out < 0).all():
        return np.zeros(n, np.float32)
    idx = np.where(out >= 0)[0]                         # непокрытые кадры (хвост < 1 с) — ближайшее окно
    return out[idx[np.searchsorted(idx, np.arange(n)).clip(0, len(idx) - 1)]]


def frame_labels(intervals, n: int) -> np.ndarray:
    y = np.zeros(n, np.int8)
    for s, e in intervals:
        y[int(s * FRAME_FPS):int(e * FRAME_FPS) + 1] = 1
    return y


def main() -> None:
    import torch
    from sklearn.metrics import roc_auc_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    args = ap.parse_args()

    run = RUNS / args.task
    mark = run / "TEST_USED"
    if mark.exists():
        sys.exit(f"test для {args.task} уже использован ({mark.read_text(encoding='utf-8').strip()}): повторно нельзя. "
                 f"Результат — reports/eval/theft_r1_{args.task}_test.json")
    summ = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ck = torch.load(WEIGHTS / f"{args.task}_{summ['selected']}.pt", map_location="cuda")
    head = make_head(ck["hidden"]).cuda()
    head.load_state_dict(ck["head"])
    head.eval()
    thr = ck["thr"]
    run.mkdir(parents=True, exist_ok=True)
    mark.write_text(f"{datetime.now():%Y-%m-%d %H:%M} {summ['selected']} thr={thr}", encoding="utf-8")

    classes = TASKS[args.task]
    res: dict = {"task": args.task, "selected": summ["selected"], "thr": thr, "date": f"{datetime.now():%Y-%m-%d %H:%M}"}
    rows, groups = [], {"ucf_pos": [], "ucf_normal": [], "meva_dev": [], "meva_theft": []}
    per_cls: dict = {c: [] for c in classes}
    frames: dict = {c: ([], []) for c in classes + ("Normal",)}
    for v in all_videos():
        if v["role"] == "test" and v["cls"] in classes + ("Normal",):
            g = "ucf_normal" if v["cls"] == "Normal" else "ucf_pos"
            ivs = v["intervals"]
        elif v["role"] in ("meva_dev", "meva_theft"):
            g = v["role"]
            ivs = v["intervals"] if (v["role"] == "meva_theft" and args.task == "theft") else []
        else:
            continue
        d = load(v)
        p = scores(head, d["x"])
        ev = events(p, d["t"], thr)
        m = match_video(v["id"], d["dur"], ivs, ev, before_s=TOL_S, after_s=TOL_S)
        groups[g].append(m)
        if g == "ucf_pos":
            per_cls[v["cls"]].append(m)
        if g.startswith("ucf"):
            fs = frame_scores(p, d["t"], d["dur"])
            frames[v["cls"]][0].append(fs)
            frames[v["cls"]][1].append(frame_labels(ivs, len(fs)))
        rows.append({"group": g, "id": v["id"], "cls": v["cls"], "dur_s": round(d["dur"], 1),
                     "intervals": ";".join(f"{s:.1f}-{e:.1f}" for s, e in ivs), "max_score": round(float(p.max()), 4)
                     if len(p) else 0, "events": ";".join(f"{t:.0f}" for t in ev), "tp": m.tp, "fn": m.fn, "fp": m.fp})

    def frame_auc(cls_list):
        s = np.concatenate([x for c in cls_list for x in frames[c][0]])
        y = np.concatenate([x for c in cls_list for x in frames[c][1]])
        return round(float(roc_auc_score(y, s)), 4)

    res["frame_auc"] = {"all": frame_auc(classes + ("Normal",)),
                        **{c: frame_auc((c, "Normal")) for c in classes if frames[c][0]}}
    res["ucf_events"] = summarize(groups["ucf_pos"])
    res["ucf_per_class"] = {c: summarize(per_cls[c]) for c in classes}
    res["ucf_normal"] = summarize(groups["ucf_normal"])
    res["meva_dev"] = summarize(groups["meva_dev"])
    res["meva_theft"] = summarize(groups["meva_theft"])
    out = ROOT / "reports" / "eval" / f"theft_r1_{args.task}_test"
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with out.with_suffix(".events.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    e, n, md, mt = res["ucf_events"], res["ucf_normal"], res["meva_dev"], res["meva_theft"]
    print(f"{args.task} ({summ['selected']}, порог {thr:.4f})")
    print(f"  AUC по кадрам: {res['frame_auc']}")
    print(f"  UCF test: найдено {e['tp']}/{e['intervals']} интервалов, задержка p50 {e['delay_p50_s']} с; "
          + ", ".join(f"{c} {s['tp']}/{s['intervals']}" for c, s in res["ucf_per_class"].items()))
    print(f"  ложных в час: UCF обычные {n['fp_per_hour']} ({n['fp']} за {n['calm_hours']} ч), "
          f"MEVA dev {md['fp_per_hour']} ({md['fp']} за {md['calm_hours']} ч)")
    print(f"  MEVA theft: найдено {mt['tp']}/{mt['intervals']}, ложных {mt['fp']}")
    print(f"-> {out.with_suffix('.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
