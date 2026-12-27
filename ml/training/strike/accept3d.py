"""STRIKE_V1 §9: приёмка рецепта 3 против рецептов 1 и 2 на одних и тех же данных. Каждый кадр, как в работе.

    python training/strike/accept3d.py
Порог каждой модели — наименьший с <= 1 ложным в час на MEVA dev (69 роликов). Выход: reports/eval/strike_accept3d.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/strike")]

import data as D  # noqa: E402
from evaluate import REAL, scorer  # noqa: E402
from train import cached  # noqa: E402
from train3d import listed  # noqa: E402

MODELS = {"рецепт 1": ("s1", "s2", "s3"), "рецепт 2": ("v1", "v2", "v3"), "рецепт 3": ("n1", "n2", "n3")}


def split(V, *cols):
    """Окна по роликам: номера роликов в кэше идут по порядку."""
    b = np.searchsorted(V, np.arange(V.max() + 2))
    return [[c[b[i]:b[i + 1]] for c in cols] for i in range(V.max() + 1)]


def main() -> None:
    mf, rf = listed("strike_meva_dev"), listed("strike_rwf_dev")
    fight = {r["video_id"] for r in csv.DictReader((ROOT / "data/annotations/events.csv").open(encoding="utf-8")) if r["type"] == "fight"}
    y = np.array([p.stem in fight for p in rf])
    Xm, Vm, Tm, Im = cached("meva_dev3_all", mf, 1)
    Xr, Vr, Tr, Ir = cached("rwf_all", rf, 1)
    seg = list(csv.DictReader((ROOT / "data/annotations/strike_dev.csv").open(encoding="utf-8")))
    yt = {p.stem: D.windows(p) for d in REAL for p in sorted(d.glob("*.npz"))}
    hours, res = len(mf) / 12, {}
    print(f"MEVA dev {hours:.2f} ч; RWF: {y.sum()} с дракой, {(~y).sum()} без; роликов порчи {len(yt)}")
    for name, runs in MODELS.items():
        f = scorer(runs)
        pm, pr, py = f(Xm), f(Xr), {c: f(x) for c, (x, _, _) in yt.items()}
        meva, rwf = split(Vm, Tm, Im, pm), split(Vr, Tr, Ir, pr)
        res[name] = {}
        for want in (0.5, 1.0, 2.0, 4.0):
            lo, hi = float(np.quantile(pm, .5)), float(pm.max()) + 1e-3
            for _ in range(30):
                mid = (lo + hi) / 2
                n = sum(len(D.events(t, i, p, mid)) for t, i, p in meva)
                lo, hi = (mid, hi) if n / hours > want else (lo, mid)
            hit = np.zeros(len(rf), bool)
            for k, (t, i, p) in enumerate(rwf):
                hit[k] = bool(D.events(t, i, p, hi))
            ep = {}
            for r in seg:
                _, t, i = yt[r["clip_id"]]
                ev = D.events(t, i, py[r["clip_id"]], hi, merge_s=2.0)
                ep[f"{r['clip_id']} {r['start_s']} {r['kind']}", r["sure"]] = any(float(r["start_s"]) - 2 <= e <= float(r["end_s"]) + 2 for e in ev)
            sure = {k: v for (k, s), v in ep.items() if s == "1"}
            maybe = [v for (_, s), v in ep.items() if s != "1"]
            res[name][want] = {"thr": round(hi, 3), "rwf_fight": round(float(hit[y].mean()), 4), "rwf_normal": round(float(hit[~y].mean()), 4),
                               "sure": sure, "sure_n": sum(sure.values()), "maybe": f"{sum(maybe)}/{len(maybe)}"}
            q = res[name][want]
            print(f"{name}  <= {want}/ч  порог {hi:6.2f}  RWF драка {q['rwf_fight']:.1%}, обычные {q['rwf_normal']:.1%}  "
                  f"удары по вещам {q['sure_n']}/{len(sure)}, сомнительные {q['maybe']}", flush=True)
    old = max((res[m][1.0] for m in ("рецепт 1", "рецепт 2")), key=lambda q: q["rwf_fight"])
    new = res["рецепт 3"][1.0]
    ok = [new["rwf_fight"] >= old["rwf_fight"] + .10, new["rwf_normal"] <= old["rwf_normal"] + .05, new["sure_n"] >= 4]
    print("условия приёмки 1, 2, 3:", ok, "->", "на финальный test" if all(ok) else "не берём")
    print({k: v for k, v in new["sure"].items()})
    (ROOT / "reports/eval/strike_accept3d.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
