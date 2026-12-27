"""Эталон для обучения на решениях оператора: признаки НАСТОЯЩИХ тревог dev-роликов + все тревоги dev для имитации.

    python training/feedback/reference.py          # ~1 мин; видео не читает, нужны трассы FALL_V5 и M3 J

Выход: weights/feedback/ref_fall.npz, ref_fight.npz (space — модель, для которой они годятся; сменили веса — собрать заново);
data/processed/feedback/{fall_new_room,fall_other,fight}.npz — для simulate.py. Test-наборы не используются.
"""
from __future__ import annotations

import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ML / "training/fall"), str(ML / "training/fight"), str(ML / "src"), str(ML / "scripts")]
OUT, REF = ML / "data/processed/feedback", ML / "weights/feedback"


def fall_params() -> dict:
    """Пороги рабочего узла; поиск уже в трассе, пауза после тревоги здесь не нужна."""
    import yaml
    p = yaml.safe_load((ML / "configs/cameras.yaml").read_text(encoding="utf-8"))["backend_rules"]["fall_model"]
    return {k: v for k, v in p.items() if k not in ("weights", "repair", "repeat_s")}


def fall_chunk(job) -> list:
    """Тревоги части роликов: (ролик, группа, настоящая ли, окно падения, окно тревоги)."""
    import sim_v5 as S
    name, rows = job
    prm, out = fall_params(), []
    data = S.load_scored(name, rows, prm["fall_thr"])
    for r in rows:
        tr, sel, table = data.get(r.video_id, (None, None, None))
        if tr is None:
            continue
        rule, got = S.LookupRule("sim", prm, table), []
        make = rule._event

        def event(ctx, t, conf, *a, **k):
            got.append((t.track_id, rule._state[t.track_id].fall_t, (ctx.ts - S.T0).total_seconds()))
            return make(ctx, t, conf, *a, **k)
        rule._event = event
        S.play(tr, rule, sel)
        X, ts = np.load(ML / f"data/processed/fall/feat_v5/rep/{r.video_id}.npy", mmap_mode="r"), tr["ts"][tr["fi"]]
        for tid, fell, at in got:
            k = np.flatnonzero(tr["tid"] == tid)
            i, j = (k[np.abs(ts[k] - s).argmin()] for s in (fell, at))
            out.append((r.video_id, r.group, r.label == "positive", np.array(X[i], np.float32), np.array(X[j], np.float32)))
    return out


def fall(pool, name: str, rows) -> dict:
    from vision.rules.fall_model import FallScorer
    got = [e for part in pool.map(fall_chunk, [(name, rows[i::4]) for i in range(4)]) for e in part]
    s = FallScorer(f"weights/fall/{name}.pt")
    return {"video": np.array([e[0] for e in got]), "group": np.array([e[1] for e in got]), "real": np.array([e[2] for e in got]),
            "x": np.stack([s.learn(e[3], e[4]).x for e in got]).astype(np.float16), "space": name}


def fight() -> dict:
    import analyze_v9 as A
    import train_j as J
    from vision.analytics.fight_video import fuse_feature
    traces, rows, scores, _ = A.load_meta()
    roles, _ = J.ubi_train_info()
    out = []
    for s, rw in rows.items():
        for vid, _dur, ivs in rw:
            ev = A.simulate(d, scores[(s, vid, "j2")], 0.85) if (d := traces[s].get(vid)) is not None and len(d["t"]) else []
            if ev:
                z = np.load(J.TRACE / s / f"{vid}.npz")
                x, p0 = z["x"], z["p0"]
                out += [(vid, roles[vid]["group72"] if vid in roles else vid, any(a - 1 <= t <= b + 2 for a, b in ivs),
                         np.append(x[i], fuse_feature(p0[i]))) for t, i in ev]
    return {"video": np.array([e[0] for e in out]), "group": np.array([e[1] for e in out]), "real": np.array([e[2] for e in out]),
            "x": np.stack([e[3] for e in out]).astype(np.float16), "space": "fight_video_m3_j2"}


def main() -> None:
    from data_v5 import read
    for d in (OUT, REF):
        d.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read() if r.role == "dev"]
    hare, other = ([r for r in rows if (r.source == "hare") == h and r.source != "meva"] for h in (True, False))
    with Pool(4) as pool:
        sets = {"fall_new_room": fall(pool, "v5_a_nohare", hare), "fall_other": fall(pool, "v5_a_nohare", other),
                "fight": fight()}
        work = fall(pool, "v5_a", hare + other)
    for name, d in sets.items():
        np.savez_compressed(OUT / f"{name}.npz", **d)
    for name, d in (("fall", work), ("fight", sets["fight"])):
        np.savez_compressed(REF / f"ref_{name}.npz", x=d["x"][d["real"]], space=d["space"])
    for name, d in {**sets, "эталон fall": work}.items():
        print(name, d["space"], "настоящих / ложных:", *(Counter(d["real"].tolist())[k] for k in (True, False)))


if __name__ == "__main__":
    main()
