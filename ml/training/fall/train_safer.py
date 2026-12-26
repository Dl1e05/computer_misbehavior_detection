"""Новая модель падения: рецепт v5_a + люди SAFER, которых нет в лабораторном тесте. Протокол — FALL_V6.md, раздел 9.

    python training/fall/train_safer.py list                                   # data/splits/safer_train_videos.csv для trace_v5.py
    python training/fall/trace_v5.py --role train --list data/splits/safer_train_videos.csv --no-frames
    python training/fall/train_safer.py fit --name v7_s1                       # S1: все люди обучения
    python training/fall/train_safer.py fit --name v7_s2 --boost 3             # S2: «лёг сам» весит втрое больше
    python training/fall/train_safer.py fit --name v7_half1 --people train_1   # половина людей
    python training/fall/train_safer.py base --name v7_base                    # v5_a на той же части выбора, без обучения
    python training/fall/train_safer.py compare                                # помогают ли новые люди (пороги v5_a)
    python training/fall/train_safer.py fit --name v7_nohare --no-hare         # как S1, но без HARE: HARE — новая комната
    python training/fall/train_safer.py room                                   # решение по протоколу 9.6: новая комната, пороги v5_a

SAFER снят в одной комнате, поэтому compare — только справка «новые люди, знакомая комната»: версию по нему не выбираем.

Люди части выбора не входят ни в один фолд. Лабораторный тест этот скрипт не читает.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime

import numpy as np

import sim_v5 as sim
from data_v5 import FALL, GROUND, NOT_FALL, OTHER, ROOT, read, segments, truth
from safer_prep import DOWN, FLOOR, GAP_S, PARTS, actions, falls, probe, record_of, unlabelled
from select_model import LookupRule
from train_model import EDGE_S
from videos_v5 import COLS, Row

SPLIT = ROOT / "data/splits/safer_train_people.csv"
LIST = ROOT / "data/splits/safer_train_videos.csv"
PROXY = ROOT / "data/processed/fall/safer/train"
NOT_FALLING = FLOOR | {"sit_floor", "sitting_down", "getting_up", "bend"}
CAND = json.loads((ROOT / "reports/eval/fall_v5_candidate.json").read_text(encoding="utf-8"))
V5 = {k: CAND.get(k) for k in ("fall_thr", "ground_thr", "still_s", "still_motion", "get_up_s", "down_s", "vanish_s", "swap_guard")}


# ---------------- разметка ----------------

def after_fall(acts) -> list[tuple[float, float]]:
    return [(f["floor"], f.get("down", f["up"])) for f in falls(acts)]


def is_own(act, chains) -> bool:
    """Лёг сам: лежание не в цепочке после падения."""
    return act[0] in FLOOR and not any(a - 0.01 <= act[1] and act[2] <= b + 0.01 for a, b in chains)


def own_lying(acts) -> list[tuple[float, float]]:
    """Эпизоды «лёг сам»: соседние строки (перерыв <= 2 с) — один эпизод."""
    out, chains = [], after_fall(acts)
    for x in acts:
        if is_own(x, chains):
            if out and x[1] - out[-1][1] <= GAP_S:
                out[-1] = (out[-1][0], x[2])
            else:
                out.append((x[1], x[2]))
    return out


def safer_masks(acts, ts) -> tuple[np.ndarray, np.ndarray]:
    """(маска допустимых классов, «лёг сам») на каждый момент; у границ разных меток ±0.25 с и без разметки — 0."""
    chains, segs = after_fall(acts), []
    for x in acts:
        own = is_own(x, chains)
        segs.append((x[1], x[2], FALL if x[0] == "fall" else NOT_FALL if own or x[0] in NOT_FALLING - FLOOR
                     else GROUND if x[0] in FLOOR else OTHER, own))
    m, own = np.zeros(len(ts), np.int8), np.zeros(len(ts), bool)
    for s, e, c, o in segs:
        k = (ts >= s) & (ts < e)
        m[k], own[k] = c, o
    for (_, e, c, _), (s, _, d, _) in zip(segs, segs[1:]):
        if c != d:
            m[(ts > min(e, s) - EDGE_S) & (ts < max(e, s) + EDGE_S)] = 0
    return m, own & (m > 0)


def people() -> dict[str, str]:
    with SPLIT.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    test = {r.split("_")[-1] for r in (ROOT / "data/splits/safer_lab_records.txt").read_text(encoding="utf-8").split()}
    out = {r["person"]: r["role"] for r in rows}
    assert not test & set(out), "люди лабораторного теста в обучении"
    return {r["record"]: r["role"] for r in rows}


def safer_rows(roles) -> list[Row]:
    rec = people()
    with LIST.open(encoding="utf-8", newline="") as fh:
        rows = [Row(**{**r, "duration_s": float(r["duration_s"]), "fps": float(r["fps"])}) for r in csv.DictReader(fh)]
    return [r for r in rows if rec.get(record_of(r.video_id)) in roles]


def acts_of(r: Row):
    return actions(PARTS["train"] / "CSVs" / f"{record_of(r.video_id)}.csv")


def make_list() -> None:
    rec, out = people(), []
    for f in sorted(PROXY.glob("*.mp4")):
        if record_of(f.stem) in rec and ".part" not in f.name:
            p = probe(f)
            out.append(Row(f.stem, f.relative_to(ROOT).as_posix(), "safer", "train", "", "", record_of(f.stem).split("_")[-1],
                           round(float(p["duration"]), 3), 25.0, "", rec[record_of(f.stem)]))
    with LIST.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(asdict(r) for r in out)
    print(f"{LIST.name}: {len(out)} роликов, {sum(r.duration_s for r in out) / 3600:.2f} ч")


# ---------------- обучение ----------------

class View:
    """X[idx] без копии в памяти."""

    def __init__(self, X, idx):
        self.X, self.idx = X, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        return self.X[self.idx[j]]


def collect_safer(rows, seed=0):
    from train_v5 import features
    rng, X, y, own = np.random.default_rng(seed), [], [], []
    for r in rows:
        tr, x = features(r.video_id, True)
        if tr is None:
            raise SystemExit(f"нет записи скелетов {r.video_id}")
        if not len(x):
            continue
        m, o = safer_masks(acts_of(r), tr["ts"])
        m, o = m[tr["fi"]], o[tr["fi"]]
        keep = np.flatnonzero((m > 0) & ((m == FALL) | o | (rng.integers(0, 3, len(m)) == 0)))      # прореживание как у HARE
        X.append(np.asarray(x[keep]))
        y.append(m[keep])
        own.append(o[keep])
    return np.concatenate(X), np.concatenate(y), np.concatenate(own)


def oof(name, nets, rows, fold, sel, device, no_hare=False) -> None:
    from train_v5 import features, score
    P, V, F, T = [], [], [], []
    todo = [(n, r, nets if no_hare and r.source == "hare" else [nets[fold[n]]]) for n, r in enumerate(rows) if r.role == "dev"] if rows else []
    todo += [(len(rows) + n, r, nets) for n, r in enumerate(sel)]
    for n, r, ens in todo:
        tr, x = features(r.video_id, True)
        if tr is None or not len(x):
            continue
        P.append(score(ens, x, device))
        V.append(np.full(len(x), n, np.int32))
        F.append(tr["fi"])
        T.append(tr["tid"])
    out = ROOT / "runs/fall" / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "oof.npz", probs=np.concatenate(P), vid=np.concatenate(V), fi=np.concatenate(F),
                        tid=np.concatenate(T), video_ids=np.asarray([r.video_id for r in [*rows, *sel]]), repaired=True)


def fit(a) -> None:
    import torch
    from train_v5 import CLASSES, FOLDS, STEPS, WINDOW_S, assign_folds, collect, train
    w_out = ROOT / "weights/fall" / f"{a.name}.pt"
    if w_out.exists() or not a.name.startswith("v7_"):
        raise SystemExit(f"{w_out}: уже есть или имя не v7_* — старые веса не трогаем")
    device, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.monotonic()
    rows = [r for r in read() if r.role in ("dev", "train")]
    folds = assign_folds([r for r in rows if r.role == "dev"])
    fold = np.asarray([folds[r.group] if r.role == "dev" else -1 for r in rows])
    roles = a.people.split(",")
    assert "select" not in roles
    new, sel = safer_rows(roles), safer_rows(["select"])
    assert not {r.group for r in new} & {r.group for r in sel}
    X, y, vid = collect(rows, segments(rows), True)
    src = np.asarray([r.source for r in rows])[vid]
    Xs, ys, own = collect_safer(new)
    if a.no_hare:                                                    # как train_v5.py --no-hare: окна HARE убираем после отбора
        k = src != "hare"
        X, y, vid, src = X[k], y[k], vid[k], src[k]
        assert "hare" not in set(src)
    n_old = len(X)
    X = np.concatenate([X, Xs])
    del Xs
    y, src = np.concatenate([y, ys]), np.concatenate([src, np.full(len(ys), "safer")])
    f = np.concatenate([fold[vid], np.full(len(ys), -1)])
    boost = np.concatenate([np.ones(n_old), np.where(own, a.boost, 1.0)])
    print(f"окон {len(X)} ({time.monotonic() - t0:.0f} с), SAFER: людей {len({r.group for r in new})}, " +
          ", ".join(f"метка {m} {int((ys == m).sum())}" for m in (OTHER, FALL, GROUND, NOT_FALL)) + f", лёг сам {int(own.sum())}", flush=True)
    nets = []
    for k in range(FOLDS):
        i = np.flatnonzero(f != k)
        nets.append(train(View(X, i), y[i], src[i], a, a.seed + k, device, boost[i]))
        print(f"  фолд {k}: {len(i)} окон, {time.monotonic() - t0:.0f} с", flush=True)
    del X
    cfg = {**{k: v for k, v in vars(a).items() if k != "what"}, "window_s": WINDOW_S, "steps": STEPS, "folds": FOLDS, "repair": True,
           "classes": list(CLASSES), "trained_on": "FALL_V5 dev+train" + (" без HARE" if a.no_hare else "") + " + SAFER " + a.people,
           "people": sorted({r.group for r in new}), "license": "SAFER-Activities, CC BY-NC-SA 4.0: только некоммерческое",
           "date": datetime.now().isoformat(timespec="seconds")}
    torch.save({"state_dicts": [{k: v.cpu() for k, v in n.state_dict().items()} for n in nets], "config": cfg}, w_out)
    oof(a.name, nets, rows, fold, sel, device, a.no_hare)
    with (ROOT / "reports/experiments_fall.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([a.name, cfg["date"], "FALL_V5 + SAFER (раздел 9)", json.dumps(cfg, ensure_ascii=False),
                                 w_out.relative_to(ROOT).as_posix(), f"runs/fall/{a.name}/oof.npz"])
    print(f"-> {w_out} ({time.monotonic() - t0:.0f} с)")


def base(a) -> None:
    """v5_a: её готовые оценки dev + оценка части выбора всеми пятью сетями (этих людей она не видела)."""
    import torch
    from vision.rules.fall_model import make_net
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / "weights/fall/v5_a.pt", map_location="cpu", weights_only=False)
    nets = []
    for sd in ck["state_dicts"]:
        n = make_net(ck["config"]["hidden"])
        n.load_state_dict(sd)
        nets.append(n.to(device).eval())
    sel = safer_rows(["select"])
    oof(a.name, nets, [], None, sel, device)
    new = np.load(ROOT / "runs/fall" / a.name / "oof.npz")
    old = np.load(ROOT / "runs/fall/v5_a/oof.npz")
    n = len(old["video_ids"])
    np.savez_compressed(ROOT / "runs/fall" / a.name / "oof.npz", repaired=True,
                        video_ids=np.concatenate([old["video_ids"], new["video_ids"]]), vid=np.concatenate([old["vid"], new["vid"] + n]),
                        **{k: np.concatenate([old[k], new[k]]) for k in ("probs", "fi", "tid")})
    print("готово", a.name)


# ---------------- выбор ----------------

_S: dict = {}


def _init(name, dev, gt, sel) -> None:
    data = sim.load_scored(name, dev + sel, 0.5)
    sim._W.update(rows=dev, gt=gt, data={k: v for k, v in data.items() if k in gt})
    sim._W["top"] = {v: max(p[1] for p in tb.values()) if tr else 0.0 for v, (tr, _, tb) in sim._W["data"].items()}
    sim._W["dur"] = {r.video_id: r.duration_s for r in dev}
    _S.update(name=name, sel=sel, data={r.video_id: data.get(r.video_id, (None, None, None)) for r in sel})


def _safer(prm) -> dict:
    """Часть выбора: по каждому человеку [эпизодов «лёг сам», с тревогой, остальных ложных, часов, падений, узнано падений]."""
    from test_safer import place
    by = defaultdict(lambda: np.zeros(6))
    for r in _S["sel"]:
        tr, s, tb = _S["data"][r.video_id]
        acts = acts_of(r)
        fs = [{**x, "excluded": "", "tail": False} for x in falls(acts)]
        v = {"falls": fs, "unlabelled": unlabelled(acts, r.duration_s), "actions": acts}
        ev = [t for t in sim.play(tr, LookupRule("sim", prm, tb), s) if t <= r.duration_s] if tr else []
        bad, own = [t for t in ev if place(v, t)[0] == "false"], own_lying(acts)
        hit = [[t for t in bad if a <= t <= b + 2.0] for a, b in own]
        busy = sum(f.get("down", f["up"]) - f["start"] for f in fs) + sum(b - a for a, b in v["unlabelled"])
        hot = np.asarray([tr["ts"][f] for (f, _), p in tb.items() if p[1] >= prm["fall_thr"]]) if tr else np.zeros(0)
        by[r.group] += [len(own), sum(map(bool, hit)), len(set(bad) - {t for h in hit for t in h}), (r.duration_s - busy) / 3600, len(fs),
                        sum(bool(((hot >= f["start"] - 0.5) & (hot <= f["floor"] + 1.0)).any()) for f in fs)]
    return {k: v.tolist() for k, v in sorted(by.items())}


def total(by) -> dict:
    n, al, oth, h, fl, seen = np.sum(list(by.values()), 0)
    return {"own_alarm": round(al / n, 4), "own": [int(al), int(n)], "other_per_h": round(oth / h, 2), "other": int(oth), "hours": round(h, 2),
            "seen_falls": round(seen / fl, 4), "seen": [int(seen), int(fl)]}


def dev_rows():
    dev = [r for r in read() if r.role == "dev" and (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()]
    return dev, truth(dev)


def compare(a) -> None:
    dev, gt = dev_rows()
    sel, res = safer_rows(["select"]), {}
    for n in ("v7_base", "v7_half1", "v7_half2", "v7_s1", "v7_s2"):
        if (ROOT / f"runs/fall/{n}/oof.npz").exists():
            _init(n, [], {}, sel)
            res[n] = _safer(V5)
            print(f"{n:9}", total(res[n]), flush=True)
    if {"v7_half1", "v7_half2", "v7_s1"} <= set(res):
        ppl, rng = sorted(res["v7_s1"]), np.random.default_rng(0)
        A = {n: np.asarray([res[n][p] for p in ppl]) for n in res}
        i = rng.integers(0, len(ppl), (10000, len(ppl)))
        f = lambda n: A[n][i][..., 1].sum(1) / A[n][i][..., 0].sum(1)                               # noqa: E731
        d = f("v7_s1") - (f("v7_half1") + f("v7_half2")) / 2
        print("«лёг сам»: все 8 минус среднее половин, 95% по людям:", np.round(np.nanpercentile(d, [2.5, 50, 97.5]), 3).tolist())
    (ROOT / "reports/eval/fall_v7_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def room(a) -> None:
    """Протокол 9.6. Пара без HARE на HARE dev (новая комната для обеих) и S1 против v5_a на всём dev; пороги v5_a, внутри записи."""
    dev, gt = dev_rows()
    got, out = {}, {}
    for n in ("v5_a_nohare", "v7_nohare", "v7_base", "v7_s1"):
        if not (ROOT / f"runs/fall/{n}/oof.npz").exists():
            print(n, "— нет оценок")
            continue
        _init(n, dev, gt, [])
        ev = {v: sim.play(tr, LookupRule("sim", V5, tb), s) if sim._W["top"][v] >= V5["fall_thr"] else []
              for v, (tr, s, tb) in sim._W["data"].items()}
        ev = {v: [t for t in e if t <= sim._W["dur"][v]] for v, e in ev.items()}
        got[n] = ev
        hit = {r.video_id: bool(ev.get(r.video_id)) for r in dev}
        out[n] = {"inside": {s: [sum(hit[r.video_id] for r in dev if r.source == s and r.label == "positive"),
                                 sum(r.source == s and r.label == "positive" for r in dev)] for s in ("hare", "le2i", "gmdcsa24", "urfall")},
                  "ngd": [sum(hit[r.video_id] for r in dev if r.source == "hare" and r.cls == "NGD"),
                          sum(r.source == "hare" and r.cls == "NGD" for r in dev)],
                  "hare_other": [sum(hit[r.video_id] for r in dev if r.source == "hare" and r.label == "negative" and r.cls != "NGD"),
                                 sum(r.source == "hare" and r.label == "negative" and r.cls != "NGD" for r in dev)],
                  "meva": sum(len(ev.get(r.video_id, [])) for r in dev if r.source == "meva"),
                  "meva_h": round(sum(r.duration_s for r in dev if r.source == "meva") / 3600, 2)}
        print(f"{n:12}", json.dumps(out[n], ensure_ascii=False), flush=True)
    if {"v5_a_nohare", "v7_nohare"} <= set(got):
        old, new = out["v5_a_nohare"], out["v7_nohare"]
        grp = sorted({r.group for r in dev if r.source == "hare"})
        cell = {n: np.asarray([[[bool(got[n].get(r.video_id)) for r in dev if r.group == g and r.cls == c] for c in ("Fall", "NGD")]
                               for g in grp], dtype=object) for n in ("v5_a_nohare", "v7_nohare")}
        i = np.random.default_rng(0).integers(0, len(grp), (10000, len(grp)))
        for c, name in enumerate(("падения", "лёг сам")):
            d, m = (np.asarray([sum(x[c]) for x in cell["v7_nohare"]]) - [sum(x[c]) for x in cell["v5_a_nohare"]]), \
                np.asarray([len(x[c]) for x in cell["v7_nohare"]])
            out[f"ci_{('fall', 'ngd')[c]}"] = np.round(np.nanpercentile(d[i].sum(1) / m[i].sum(1), [2.5, 97.5]), 3).tolist()
            print(f"HARE, {name}: с SAFER минус без, 95% по группам людей ({len(grp)}):", out[f"ci_{('fall', 'ngd')[c]}"])
        out["checks"] = {"1 падения HARE не меньше": new["inside"]["hare"][0] >= old["inside"]["hare"][0],
                         "2 «лёг сам» HARE не больше": new["ngd"][0] <= old["ngd"][0], "3 MEVA не больше": new["meva"] <= old["meva"]}
    if {"v7_base", "v7_s1"} <= set(got) and "checks" in out:
        f = lambda n: sum(out[n]["inside"][s][0] for s in ("hare", "le2i", "gmdcsa24"))              # noqa: E731
        out["checks"].update({"4 S1: внутри записи на dev не меньше v5_a": f("v7_s1") >= f("v7_base"),
                              "5 S1: MEVA не больше v5_a": out["v7_s1"]["meva"] <= out["v7_base"]["meva"]})
        print(json.dumps(out["checks"], ensure_ascii=False), "->", "КАНДИДАТ" if all(out["checks"].values()) else "ОТКАЗ")
    (ROOT / "reports/eval/fall_v7_room.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["list", "fit", "base", "compare", "room"])
    p.add_argument("--name", default="")
    p.add_argument("--people", default="train_1,train_2")
    p.add_argument("--boost", type=float, default=1.0)
    p.add_argument("--no-hare", action="store_true")
    for k, v in (("epochs", 30), ("per-epoch", 100_000), ("hidden", 128), ("batch", 512), ("seed", 0)):      # как у v5_a
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--lr", type=float, default=2e-3)
    a = p.parse_args()
    {"list": lambda a: make_list(), "fit": fit, "base": base, "compare": compare, "room": room}[a.what](a)


if __name__ == "__main__":
    main()
