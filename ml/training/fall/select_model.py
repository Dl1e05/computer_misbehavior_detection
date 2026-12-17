"""M4: выбор порогов правила fall_model по out-of-fold оценкам модели на dev (FALL_M4.md).

Правило fall_model прогоняется по записи dev (trace/), но вероятности берутся готовые — из oof.npz
(каждый ролик оценён моделью фолда, которая его не видела). Метрики — тем же сопоставлением, что
simulate.py / eval_events.py. Правило выбора то же: max recall Le2i dev при ложных на ADL dev ≤ 10% роликов
и MEVA dev ≤ 0.5/ч; при равенстве — меньше задержка p95.

    python training/fall/select_model.py --name m4_v1

Выход: таблица лучших вариантов, сравнение с правилом 1.1 и reports/eval/fall_m4_select_<name>.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training" / "fall"))

from simulate import T0, evaluate, line, load, run_rule  # noqa: E402
from vision.eval.datasets import read_intervals, read_manifest  # noqa: E402
from vision.rules.base import RuleContext  # noqa: E402
from vision.rules.fall_model import FallModelRule, _State  # noqa: E402

RULE_11 = {"fall_window_s": 2.5, "drop_ratio": 0.15, "torso_angle_deg": 60, "aspect_ratio": 1.2, "still_s": 3.0,
           "still_motion": 0.05, "get_up_s": 0.5, "kpt_conf": 0.5, "bbox_fallback": True, "pose_memory_s": 2.0}
GRID = {
    "fall_thr": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "ground_thr": [0.3, 0.5, 0.7],
    "still_s": [2.0, 3.0],
    "still_motion": [0.05, 0.08],
}


class LookupRule(FallModelRule):
    """fall_model с готовыми вероятностями {(кадр, трек): p} вместо модели; признаки не считаем."""

    def __init__(self, camera_id, params, probs: dict):
        super().__init__(camera_id, {k: v for k, v in params.items() if k != "weights"})
        self.table, self.frame = probs, -1

    def observe(self, ctx):
        self.frame += 1
        self._t0 = self._t0 or ctx.ts
        now = (ctx.ts - self._t0).total_seconds()
        for t in ctx.tracks:
            self._state.setdefault(t.track_id, _State()).last_seen = now
        return now, list(ctx.tracks), None

    def probs(self, ctx, x):
        return np.asarray([self.table.get((self.frame, t.track_id), (1.0, 0.0, 0.0)) for t in ctx.tracks],
                          np.float32).reshape(-1, 3)


def run_lookup(tr: dict, params: dict, cid: str, probs: dict) -> list[float]:
    rule = LookupRule(cid, params, probs)
    w, h = tr["wh"]
    out = []
    for fi, t in enumerate(tr["ts"]):
        items = tr["frames"].get(fi, [])
        ctx = RuleContext(cid, T0 + timedelta(seconds=float(t)), w, h, [x[0] for x in items],
                          poses={x[0].track_id: x[1] for x in items if x[1] is not None})
        out += [round((d.occurred_at - T0).total_seconds(), 3) for d in rule.update(ctx)]
    return out


_W: dict = {}


def _init(name: str) -> None:
    z = np.load(ROOT / "runs" / "fall" / name / "oof.npz")
    vids = list(z["video_ids"])
    table: dict[str, dict] = {v: {} for v in vids}
    for v, f, t, pr in zip(z["vid"], z["fi"], z["tid"], z["probs"]):
        table[vids[v]][(int(f), int(t))] = tuple(float(x) for x in pr)
    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv")
            if r.task == "fall" and r.split == "dev" and r.video_id in table]
    _W.update(table=table, rows=rows, traces={r.video_id: load(r.video_id) for r in rows},
              ivs=read_intervals(ROOT / "data/annotations/events.csv"))


def _eval(prm: dict) -> dict:
    rows, tr, tb = _W["rows"], _W["traces"], _W["table"]
    if prm is None:                                    # правило 1.1 на тех же роликах
        return evaluate(rows, _W["ivs"], {r.video_id: run_rule(tr[r.video_id], RULE_11, r.video_id) for r in rows})
    return evaluate(rows, _W["ivs"], {r.video_id: run_lookup(tr[r.video_id], prm, r.video_id, tb[r.video_id])
                                      for r in rows})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)))
    a = p.parse_args()

    keys = list(GRID)
    combos = [None] + [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    print(f"вариантов {len(combos) - 1}, процессов {a.jobs}", flush=True)
    res = []
    with Pool(a.jobs, initializer=_init, initargs=(a.name,)) as pool:
        for i, m in enumerate(pool.imap(_eval, combos), 1):
            res.append(m)
            if i % 20 == 0:
                print(f"  {i}/{len(combos)}", flush=True)
    base = res[0]
    results = sorted(zip(combos[1:], res[1:]), key=lambda x: (x[1]["ok"], x[1]["key"]), reverse=True)

    print(line("правило 1.1", base))
    for prm, m in results[:a.top]:
        print(line(",".join(f"{k[:6]}={prm[k]}" for k in keys), m))
    best_prm, best = results[0]
    print(f"\nвыбрано: {best_prm}" if best["ok"] else "\nни один вариант не проходит условия (ADL ≤ 10%, MEVA ≤ 0.5/ч)")
    print(f"recall Le2i dev: модель {best['le2i']['recall']} против правила 1.1 {base['le2i']['recall']}; "
          f"ложные ADL {best['adl_fp_ids']}")
    out = ROOT / "reports" / "eval" / f"fall_m4_select_{a.name}.json"
    out.write_text(json.dumps({"rule_1_1": {k: v for k, v in base.items() if k != "key"},
                               "grid": [{"params": pr, **{k: v for k, v in m.items() if k != "key"}}
                                        for pr, m in results]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
