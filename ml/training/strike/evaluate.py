"""STRIKE_V1: проверка на dev — MEVA (ложные в час), YouTube (настоящие удары), val NTU. Каждый кадр, как в работе.

    python training/strike/evaluate.py s1 s2 s3        # несколько имён = среднее оценок (ансамбль)
    python training/strike/evaluate.py --rule          # для сравнения: простое правило без обучения
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/strike")]

import data as D  # noqa: E402
from train import cached, make_net  # noqa: E402

REAL = [ROOT / "data/processed/strike" / d for d in ("yt", "ucf")]          # настоящие камеры, dev


def scorer(names):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = []
    for n in names:
        net = make_net()
        net.load_state_dict(torch.load(ROOT / "runs/strike" / n / "model.pt", map_location="cpu", weights_only=True)["state_dict"])
        nets.append(net.to(dev).eval())

    def f(X):                                                     # -> логит (у порогов возле 1.0 точности вероятности мало)
        out = []
        with torch.inference_mode():
            for i in range(0, len(X), 4096):
                x = torch.from_numpy(X[i:i + 4096].astype(np.float32)).to(dev)
                out.append(torch.stack([n(x) for n in nets]).mean(0).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)
    return f


def rule(X):
    """Скорость ступни относительно таза (ростов за кадр), если ступня поднялась выше колена другой ноги."""
    k = X.astype(np.float32)[..., 7:].reshape(len(X), 16, 17, 3)
    best = np.zeros(len(X))
    for foot, knee in ((15, 14), (16, 13)):
        ok = (k[..., foot, 2] > .3) & (k[..., knee, 2] > .3) & (k[..., 11, 2] > .3)
        rel = k[..., foot, :2] - k[..., 11, :2]
        v = np.zeros(ok.shape)
        v[:, 1:] = np.linalg.norm(np.diff(rel, axis=1), axis=-1) * ok[:, 1:] * ok[:, :-1]
        best = np.maximum(best, (v * (k[..., foot, 1] < k[..., knee, 1] + .05)).max(1))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--rule", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    f = rule if a.rule else scorer(a.names)

    files = sorted(D.POSES.glob("*.npz"))
    val_p = D.val_people()
    va = [p for p in files if D.person(p.stem) in val_p]
    Xv, Vv, _, _ = cached("ntu_val", va, 1)
    act = np.array([D.action(p.stem) for p in va])
    pv = f(Xv)
    clip = np.array([pv[Vv == i].max(initial=-99) for i in range(len(va))])

    mf = D.meva(D.DEV_CAMS)
    X, V, T, I = cached("meva_dev_all", mf, 1)
    pm = f(X)
    hours = len(mf) / 12
    seg = [r for r in csv.DictReader((ROOT / "data/annotations/strike_dev.csv").open(encoding="utf-8"))]
    yt = {p.stem: D.windows(p) for d in REAL for p in sorted(d.glob("*.npz"))}
    real_min = sum(float(np.ptp(t)) for _, t, _ in yt.values() if len(t)) / 60
    py = {c: f(x) for c, (x, _, _) in yt.items()}

    res = []
    print("ложных/ч  порог   val NTU: удары  обычные   настоящие dev: уверенные удары, сомнительные, событий вне ударов")
    for want in (0.25, 0.5, 1.0, 2.0, 4.0):
        lo, hi = float(np.quantile(pm, .5)), float(pm.max()) + 1e-3
        for _ in range(30):                                       # наименьший порог с <= want ложных в час
            mid = (lo + hi) / 2
            n = sum(len(D.events(T[V == i], I[V == i], pm[V == i], mid)) for i in range(len(mf)))
            lo, hi = (mid, hi) if n / hours > want else (lo, mid)
        thr = hi
        hit, extra = {}, 0
        for c, (_, t, i) in yt.items():
            ev = D.events(t, i, py[c], thr, merge_s=2.0)
            mine = [(float(r["start_s"]) - 2, float(r["end_s"]) + 2, r["sure"] == "1", r["start_s"]) for r in seg if r["clip_id"] == c]
            for s, e, sure, k in mine:
                hit[(c, k, sure)] = any(s <= x <= e for x in ev)
            extra += sum(not any(s <= x <= e for s, e, _, _ in mine) for x in ev)
        sure = [v for (_, _, s), v in hit.items() if s]
        maybe = [v for (_, _, s), v in hit.items() if not s]
        fp = Counter(act[(clip >= thr) & (act != 24)].tolist())
        r = {"fa_h": want, "thr": round(thr, 3), "ntu_recall": round(float((clip[act == 24] >= thr).mean()), 3),
             "ntu_fp": round(float((clip[act != 24] >= thr).mean()), 3), "yt_sure": f"{sum(sure)}/{len(sure)}",
             "yt_maybe": f"{sum(maybe)}/{len(maybe)}", "yt_extra": extra, "ntu_fp_by_action": dict(fp.most_common(4))}
        res.append(r)
        print(f"{want:6.2f}  {thr:7.2f}   {r['ntu_recall']:.1%}  {r['ntu_fp']:.1%}   {r['yt_sure']}, {r['yt_maybe']}, {extra}   "
              f"ошибки NTU по классам {r['ntu_fp_by_action']}")
    print(f"MEVA dev {hours:.1f} ч; настоящие ролики порчи: {len(yt)}, {real_min:.0f} мин с людьми")
    for r in seg:
        x, t, i = yt[r["clip_id"]]
        k = (t >= float(r["start_s"]) - 2) & (t <= float(r["end_s"]) + 2)
        print(f"  {r['clip_id']} {r['start_s']}-{r['end_s']} {r['kind']} sure={r['sure']}: окон {k.sum()}, "
              f"макс. оценка {py[r['clip_id']][k].max(initial=-99):.2f}")
    if a.json:
        (ROOT / a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
