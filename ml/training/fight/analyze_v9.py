"""Драка V9: точная симуляция событий по трассам с фильтрами правил (FIGHT_V9.md). Только dev + OOF, НЕ test.

Трасса (trace_m3.py) хранит каждый вызов ступени 2 на эпизодах M2 1.0.0; при confirm_hits 1 жизнь эпизода от
ступени 2 не зависит, поэтому подтверждение = первый РАЗРЕШЁННЫЙ вызов эпизода с оценкой >= порога. Фильтр вызова
(например «группа не больше 5 человек») симулируется точно, без новых прогонов видео.

    python training/fight/analyze_v9.py scores            # один раз: оценки J2 (OOF / ансамбль) и 1.0.0 -> кэш
    python training/fight/analyze_v9.py groups            # TP / FP по размеру группы, подозрения одиночек в час
    python training/fight/analyze_v9.py sweep             # фильтры x пороги
    python training/fight/analyze_v9.py susp              # подозрение только при оценке ступени 2 >= s
    python training/fight/analyze_v9.py split             # ложные J2: обычные видео / видео с дракой вне драки
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ML / "training" / "fight"), str(ML / "src")]

from vision.eval.matching import match_video, summarize  # noqa: E402

CACHE = ML / "runs" / "fight" / "v9" / "scores.npz"
J2_WEIGHTS = ML / "weights" / "fight_video_m3_j2.pt"
BEFORE_S, AFTER_S = 1.0, 2.0


def build_cache() -> None:
    """Оценки каждого вызова: p0 (1.0.0), j2 (UBI dev / MEVA dev — ансамбль 5 голов; train-наборы — OOF)."""
    import torch

    import train_j as J
    import train_j2 as J2
    from vision.analytics.fight_video import make_head

    traces, fold, rows, _roles, _iv = J2.load_all()
    traces["ubi_dev"], traces["meva_dev"] = J.load_set("ubi_dev"), J.load_set("meva_dev")
    if any((J.TRACE / "ucf_train").glob("*.npz")):
        traces["ucf_train"] = J.load_set("ucf_train")             # J2 UCF не видел: ансамбль
    ck = torch.load(J2_WEIGHTS, map_location="cpu", weights_only=False)
    heads = []
    for st in ck["head_states"]:
        h = make_head(ck["head_in"], ck["head_hidden"])
        h.load_state_dict(st)
        heads.append(h.eval())
    out = {}
    for s, tr in traces.items():
        if s == "rwf":
            continue
        oof = None if s in ("ubi_dev", "meva_dev", "ucf_train") else {v: fold[v] for v in tr}
        sc = J2.scores(tr, heads, only=oof)
        for v, d in tr.items():
            out[f"{s}|{v}|j2"] = sc[v].astype(np.float32)
            out[f"{s}|{v}|p0"] = np.where(d["ok"], d["p0"], 0.0).astype(np.float32)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    print(f"-> {CACHE}: {len(out) // 2} роликов")


def load_meta():
    """-> {set: {vid: trace без x}}, {set: [(vid, dur, intervals)]}, scores {(set, vid, model): array}."""
    import train_j as J
    import train_j2 as J2

    roles, iv = J.ubi_train_info()
    sets = [s for s in ("ubi_dev", "meva_dev", "ubi_train", "meva_mine", "meva_mine2", "ucf_train")
            if any((J.TRACE / s).glob("*.npz"))]
    ucf_iv = ucf_intervals()
    traces, rows = {}, {}
    for s in sets:
        tr = {}
        for f in sorted((J.TRACE / s).glob("*.npz")):
            d = np.load(f)
            tr[f.stem] = {k: d[k] for k in ("t", "ep", "grp", "ok", "dur")}
        traces[s] = tr
        if s in ("ubi_dev", "meva_dev"):
            rows[s] = J.dev_rows(s)
        elif s == "ucf_train":
            rows[s] = [(v, float(d["dur"]), ucf_iv.get(v, [])) for v, d in tr.items()]
        else:
            rows[s] = [(v, float(d["dur"]), iv.get(v, []) if s == "ubi_train" else []) for v, d in tr.items()]
    z = np.load(CACHE)
    scores = {}
    for k in z.files:
        s, v, m = k.split("|")
        scores[(s, v, m)] = z[k]
    return traces, rows, scores, J2.MEVA_ROOM


def ucf_intervals() -> dict:
    import csv

    out = defaultdict(list)
    f = ML / "data/annotations/ucf_fight_intervals.csv"
    if f.exists():
        for r in csv.DictReader(f.open(encoding="utf-8")):
            out[r["video_id"]].append((float(r["start_s"]), float(r["end_s"])))
    return out


def rule_summary(res: dict, room: dict) -> dict:
    """Числа правила порога V9: ложные на обычных видео UBI, MEVA вне спортзала, найдено UBI и UCF train."""
    ubi = res["ubi_dev"] + res["ubi_train"]
    norm = summarize([r for r in ubi if not r.intervals])
    meva = [r for s in res if s.startswith("meva") for r in res[s]
            if room.get(r.video_id.rsplit(".", 1)[-1]) != "gym"]
    m = summarize(meva)
    out = {"ubi_found": summarize(ubi)["tp"], "ubi_fp_h_normal": norm["fp_per_hour"] or 0.0,
           "meva_fp": m["fp"], "meva_hours": round(m["calm_hours"], 1),
           "meva_fp_h": (m["fp"] / m["calm_hours"]) if m["calm_hours"] else 0.0}
    if "ucf_train" in res:
        out["ucf_found"] = summarize(res["ucf_train"])["tp"]
    return out


def rule_threshold(traces, rows, scores, model: str, ubi_max=1.0, meva_max=0.1):
    """Порог V9: идём сверху вниз, последний порог до первого нарушения (обычные UBI <= 1/ч, MEVA вне зала <= 0.1/ч)."""
    import train_j2

    room, best = train_j2.MEVA_ROOM, None
    for thr in np.round(np.arange(0.99, 0.499, -0.005), 3):
        res, _ = run(traces, rows, scores, model, float(thr))
        r = rule_summary(res, room)
        if r["ubi_fp_h_normal"] > ubi_max or r["meva_fp_h"] > meva_max:
            break
        best = (float(thr), r)
    return best


def gsize(d) -> np.ndarray:
    return np.array([len(str(g).split(",")) if str(g) else 0 for g in d["grp"]])


def simulate(d, sc: np.ndarray, thr: float, allow: np.ndarray | None = None) -> list[tuple[float, int]]:
    """События подтверждения одного ролика: [(t, индекс вызова)]. allow — маска разрешённых вызовов."""
    ok = sc >= thr
    if allow is not None:
        ok &= allow
    first: dict[str, int] = {}
    for i in np.flatnonzero(ok):
        first.setdefault(str(d["ep"][i]), int(i))
    return sorted((float(d["t"][i]), i) for i in first.values())


def run(traces, rows, scores, model: str, thr: float, allow_fn=None) -> dict:
    """-> {set: [VideoResult]} + события с индексами для разбора."""
    res, evs = {}, {}
    for s, rw in rows.items():
        out = []
        for vid, dur, ivs in rw:
            d = traces[s].get(vid)
            if d is None or not len(d["t"]):
                out.append(match_video(vid, dur, ivs, [], BEFORE_S, AFTER_S))
                continue
            allow = allow_fn(d) if allow_fn else None
            e = simulate(d, scores[(s, vid, model)], thr, allow)
            evs[(s, vid)] = e
            out.append(match_video(vid, dur, ivs, [t for t, _ in e], BEFORE_S, AFTER_S))
        res[s] = out
    return res, evs


def short(res: dict, room: dict) -> str:
    ubi = summarize(res["ubi_dev"] + res["ubi_train"])
    meva = defaultdict(list)
    for s in res:
        if s.startswith("meva"):
            for r in res[s]:
                meva[room.get(r.video_id.rsplit(".", 1)[-1], "other")].append(r)
    gym = summarize(meva.get("gym", []))
    rest = summarize(sum((v for k, v in meva.items() if k != "gym"), []))
    return (f"UBI {ubi['tp']}/{ubi['intervals']} ({ubi['tp'] / ubi['intervals']:.0%}) {ubi['fp_per_hour']}/ч "
            f"p95 {ubi['delay_p95_s']} | спортзал {gym['fp']}/{gym['calm_hours']:.1f}ч | "
            f"остальная MEVA {rest['fp']}/{rest['calm_hours']:.1f}ч")


def cmd_groups() -> None:
    traces, rows, scores, room = load_meta()
    for model, thr in (("p0", 0.9266), ("j2", 0.91197), ("j2", 0.85)):
        res, evs = run(traces, rows, scores, model, thr)
        tp, fp = defaultdict(int), defaultdict(int)
        for (s, vid), e in evs.items():
            d = traces[s][vid]
            ivs = next(iv for v, _, iv in rows[s] if v == vid)
            g = gsize(d)
            for t, i in e:
                b = min(int(g[i]), 6)
                hit = any(a - BEFORE_S <= t <= z + AFTER_S for a, z in ivs)
                (tp if hit else fp)[(s.split("_")[0], b)] += 1
        print(f"\n{model} {thr}: {short(res, room)}")
        print("  размер группы при подтверждении: UBI TP / UBI FP / MEVA FP")
        for b in range(1, 7):
            print(f"    {b if b < 6 else '6+'}: {tp[('ubi', b)]:4d} / {fp[('ubi', b)]:4d} / {fp[('meva', b)]:4d}")
    # подозрения (эпизоды M2) в час «спокойного» видео: одиночки и группы
    for s in rows:
        n1 = n2 = 0
        calm = 0.0
        for vid, dur, ivs in rows[s]:
            d = traces[s].get(vid)
            calm += max(0.0, dur - sum(b - a for a, b in ivs))
            if d is None:
                continue
            first = {}
            for i, e in enumerate(d["ep"]):
                first.setdefault(str(e), i)
            for i in first.values():
                t = d["t"][i]
                if any(a - 1 <= t <= b + 2 for a, b in ivs):
                    continue
                if len(str(d["grp"][i]).split(",")) == 1:
                    n1 += 1
                else:
                    n2 += 1
        print(f"  подозрения вне драк, {s}: одиночки {n1} ({n1 / calm * 3600:.1f}/ч), группы {n2} "
              f"({n2 / calm * 3600:.1f}/ч), {calm / 3600:.1f} ч")


def cmd_sweep() -> None:
    traces, rows, scores, room = load_meta()
    filters = {"нет": None}
    for g in (3, 4, 5, 6):
        filters[f"группа <= {g}"] = (lambda gg: (lambda d: gsize(d) <= gg))(g)
    for name, fn in filters.items():
        for model, thrs in (("p0", (0.9266, 0.95, 0.975)), ("j2", (0.91197, 0.88, 0.85, 0.82, 0.80))):
            for thr in thrs:
                res, _ = run(traces, rows, scores, model, thr, fn)
                print(f"{name:12s} {'1.0.0' if model == 'p0' else 'J2':5s} {thr:.4f} | {short(res, room)}")


def cmd_susp() -> None:
    """Подозрение = первый вызов эпизода с оценкой J2 >= s (s 0 — как сейчас: каждый эпизод M2).
    only_solo: порог s только для одиночек, у групп подозрение как сейчас."""
    traces, rows, scores, room = load_meta()
    for s_thr, only_solo in ((0.0, False), (0.5, True), (0.3, False), (0.4, False), (0.5, False), (0.55, False), (0.6, False), (0.65, False), (0.7, False)):
        found = n_iv = 0
        fp = defaultdict(int)
        calm = defaultdict(float)
        delays = []
        for st, rw in rows.items():
            part = "ubi" if st.startswith("ubi") else "meva"
            for vid, dur, ivs in rw:
                n_iv += len(ivs) if part == "ubi" else 0
                calm[part] += max(0.0, dur - sum(b - a for a, b in ivs))
                d = traces[st].get(vid)
                if d is None or not len(d["t"]):
                    continue
                sc = scores[(st, vid, "j2")]
                solo = gsize(d) == 1
                allow = sc >= s_thr
                if only_solo:
                    allow |= ~solo
                ev = simulate(d, np.ones(len(sc)), 0.5, allow)
                res = match_video(vid, dur, ivs, [t for t, _ in ev], BEFORE_S, AFTER_S)
                if part == "ubi":
                    found += res.tp
                    delays += res.delays
                fp[part] += res.fp
        print(f"s {s_thr} {'одиночки' if only_solo else 'все    '} | подозрение найдено UBI {found}/{n_iv} "
              f"p50 {np.median(delays):.1f} с | ложных подозрений UBI {fp['ubi'] / calm['ubi'] * 3600:.1f}/ч, "
              f"MEVA {fp['meva'] / calm['meva'] * 3600:.1f}/ч")


def cmd_split() -> None:
    traces, rows, scores, room = load_meta()
    for model, thr in (("p0", 0.9266), ("j2", 0.91197), ("j2", 0.88), ("j2", 0.85)):
        res, _ = run(traces, rows, scores, model, thr)
        allr = res["ubi_dev"] + res["ubi_train"]
        norm = [r for r in allr if not r.intervals]
        fv = [r for r in allr if r.intervals]
        sn, sf = summarize(norm), summarize(fv)
        near = sum(1 for r in fv for t in r.fp_times if min(min(abs(t - a), abs(t - b)) for a, b in r.intervals) <= 30)
        print(f"{model} {thr}: обычные видео {sn['fp']} ложных / {sn['calm_hours']:.1f} ч = {sn['fp_per_hour']}/ч; "
              f"видео с дракой вне драки {sf['fp']} / {sf['calm_hours']:.1f} ч, из них ближе 30 с к драке {near}")


def cmd_rule() -> None:
    traces, rows, scores, room = load_meta()
    print("J2 по правилу V9:", rule_threshold(traces, rows, scores, "j2"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "groups"
    {"scores": build_cache, "groups": cmd_groups, "sweep": cmd_sweep, "susp": cmd_susp, "split": cmd_split, "rule": cmd_rule}[cmd]()
