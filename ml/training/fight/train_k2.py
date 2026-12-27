"""Драка V9: K2 = рецепт J2 + трасса UCF train (помещения), правило выбора — FIGHT_V9.md «K2» (записано до трассировки).

Нужно: трассы J2 (trace_j/*), трасса UCF train (trace_m3.py --files ... --name ucf_train), кэш оценок J2
(analyze_v9.py scores — после трассы UCF train, чтобы в нём была и UCF train), разметка UCF (data/annotations/ucf_*).

    python training/fight/train_k2.py

Выход: weights/fight_video_m3_k2.pt, runs/fight/v9/k2_summary.json, строка в reports/experiments_fight.csv; в конце —
решение по правилу: K2 или K идёт на fight_test_v5.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ML / "training" / "fight"), str(ML / "src")]

import analyze_v9 as A  # noqa: E402
import train_j as J  # noqa: E402
import train_j2 as J2  # noqa: E402

K_THR = 0.85
OUT = ML / "runs" / "fight" / "v9"


def patch() -> None:
    """J2 + ucf_train: размеченный набор, фолд = группа похожих роликов UCF."""
    J2.LABELED.add("ucf_train")
    for r in csv.DictReader((OUT / "ucf_leaks.csv").open(encoding="utf-8")):
        J2.EXTRA_GROUP[r["video_id"]] = "ucf:" + r["ucf_group"]
    base_sets = J2.train_sets
    J2.train_sets = lambda: base_sets() + ["ucf_train"]
    base_info = J.ubi_train_info

    def info():
        roles, iv = base_info()
        for v, ivs in A.ucf_intervals().items():
            iv[v] = ivs
        return roles, iv

    J.ubi_train_info = info


def main() -> None:
    patch()
    traces, fold, rows, roles, iv = J2.load_all()
    assert "ucf_train" in traces, "нет трассы ucf_train"
    print(f"наборы: {list(traces)}; роликов UCF train {len(traces['ucf_train'])}", flush=True)
    heads, info = J2.fit_variant(0, traces, fold, roles, iv)              # lin_fuse, как у J2
    meta_tr, meta_rows, scores, room = A.load_meta()
    for s in meta_rows:
        tr = J.load_set(s)
        only = None if s in ("ubi_dev", "meva_dev") else {v: fold[v] for v in tr}
        sc = J2.scores(tr, heads, only=only)
        for v in tr:
            scores[(s, v, "k2")] = sc[v]
    best = A.rule_threshold(meta_tr, meta_rows, scores, "k2")
    res_k, _ = A.run(meta_tr, meta_rows, scores, "j2", K_THR)
    k = A.rule_summary(res_k, room)
    path = ML / "weights" / "fight_video_m3_k2.pt"
    J2.save(heads, 0, path, info)
    summary = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "K": {"thr": K_THR, **k},
               "K2": {"thr": best[0], **best[1]} if best else None, "train": info}
    if best:
        k2 = best[1]
        c1 = k2.get("ucf_found", 0) >= k.get("ucf_found", 0) + 2
        c2 = k2["ubi_found"] >= k["ubi_found"] - 3
        c3 = k2["ubi_fp_h_normal"] <= k["ubi_fp_h_normal"] and k2["meva_fp"] <= k["meva_fp"]
        summary["rule"] = {"ucf_+2": c1, "ubi_-3": c2, "fp_not_more": c3}
        summary["goes_to_test"] = "K2" if (c1 and c2 and c3) else "K"
    else:
        summary["goes_to_test"] = "K"
    (OUT / "k2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with (ML / "reports" / "experiments_fight.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([
            "fight-m3_k2_lin_fuse", summary["created"],
            "swin3d_t (K400, заморожена) + 5 линейных голов + оценка M3 1.0.0, кроп группы 224, ансамбль",
            "трассы эпизодов M2 1.0.0: " + ", ".join(traces) + "; MIL; трудные негативы x3",
            json.dumps({"lr": 1e-3, "wd": 1e-4, "label_smoothing": 0.1, "batch": 256, "epochs": J.EPOCHS,
                        "seed": J.SEED, "folds": J2.K}),
            info["round2"]["epoch"], json.dumps({k: v for k, v in summary.items() if k != "train"}, ensure_ascii=False),
            str(path.relative_to(ML)), "V9 K2: порог — обычные UBI <= 1/ч, MEVA вне зала <= 0.1/ч; правило FIGHT_V9.md"])
    print(json.dumps({k: v for k, v in summary.items() if k != "train"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
