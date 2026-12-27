"""Драка: раз в секунду спрашивать ступень 2 о близких парах, даже если ступень 1 молчит (reports/eval/FIGHT_SCAN_PAIRS.md).

Обучения нет, рабочий код не меняется. Один проход: вызовы ступени 2 на эпизодах (kind 0, как trace_m3.py) и вызовы сканирования
(kind 1: группы из 2+ близких людей, до 2 на кадр, с большей оценкой ступени 1). События считаются потом на процессоре.

    python training/fight/scan_pairs.py guard
    python training/fight/scan_pairs.py trace --part fights          # потом --part normal
    python training/fight/scan_pairs.py report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import lowfps as L
from lowfps import ROOT

OUT = ROOT / "data/processed/fight_scan"
EVERY_S, GROUPS, GAP_S, DEDUP_S, THR = 1.0, 2, 3.0, 15.0, 0.85


class Recorder:
    """Вместо ступени 2: пишет вызов, возвращает 0 (не подтверждает)."""
    needs_images = True

    def __init__(self, base, swin, rule, sink):
        self.base, self.swin, self.rule, self.sink = base, swin, rule, sink

    def put(self, kind, window, group, window_s):
        ep = self.rule._episode_for(group)
        clip = self.swin.clip(window, group)
        self.sink.append((window[-1].ts, kind, ep.episode_id if ep and not kind else "", ",".join(map(str, group)),
                          self.base.score(window, group, window_s),
                          None if clip is None else self.swin.features(clip).astype(np.float16)))

    def score(self, window, group, window_s=None) -> float:
        self.put(0, window, group, window_s)
        return 0.0


def cmd_trace(part: str, limit: int, chunk_n: int, reverse: bool = False) -> None:
    import trace_m3 as M
    from det_swap import fight_lists
    from vision.analytics.fight_scorer import find_groups
    from vision.rules.fight import FightRule
    from vision.runtime.bus import FrameBus
    from vision.runtime.pipeline import Pipeline
    lst, info = fight_lists()
    todo = []
    for s, q in lst.items():
        files = {r.video_id: r for r in M.rows_for(s)}
        todo += [(s, files[v]) for v in q if (part == "all" or bool(info["iv"].get(v)) == (part == "fights"))
                 and not (OUT / s / f"{v}.npz").exists()]
    todo = todo[::-1] if reverse else todo              # второй процесс идёт навстречу первому
    todo = todo[:limit] if limit else todo
    params = M.rule_params("fight", None, [])
    app, swin, shared, t0 = M.load_yaml("app.yaml"), M.swin_backbone(), None, time.monotonic()
    print(f"{part}: осталось роликов {len(todo)}; правило {params}", flush=True)
    for i in range(0, len(todo), chunk_n):
        chunk = [(s, r) for s, r in todo[i:i + chunk_n] if not (OUT / s / f"{r.video_id}.npz").exists()]
        if not chunk:
            continue
        cams = [{"id": r.video_id, "source": r.file, "process_fps": 8.0, "realtime": False, "hold_last_s": 0.0,
                 "crop": [float(x) for x in r.crop.split(",")] if r.crop else None, "rules": {"fight": params}} for _, r in chunk]
        node = Pipeline(app, cams, {}, ROOT, fast=True, faces=False, mqtt=False, shared=shared)
        shared = shared or node
        sinks, recs = defaultdict(list), {}
        for cid, rs in node.rules.items():
            rule = next(r for r in rs if isinstance(r, FightRule))
            rule.confirm_scorer = recs[cid] = Recorder(rule.confirm_scorer, swin, rule, sinks[cid])
        first, last, asked = {}, {}, {}
        bus = FrameBus(node.sources, drop_old=False).start()
        try:
            while not bus.done:
                for o in node.process(bus.next_batch(timeout=1.0)):
                    c, now = o.frame.camera_id, o.frame.ts
                    last[c] = (now - first.setdefault(c, now)).total_seconds()
                    if c in asked and (now - asked[c]).total_seconds() < EVERY_S:
                        continue
                    asked[c] = now
                    rule = recs[c].rule
                    w = list(rule._window)
                    gs = find_groups(w[-1].boxes, rule.close_k) if w else []
                    # пару, чей эпизод уже открыт, ступень 2 и так проверяет
                    gs = [g for g in gs if rule._episode_for(g) is None]
                    if len(gs) > GROUPS:
                        p1 = rule.scorer.score_many(w, gs, rule.window_s)
                        gs = [g for _, g in sorted(zip(p1, gs), key=lambda x: -x[0])[:GROUPS]]
                    for g in gs:
                        recs[c].put(1, w, g, rule.window_s)
        finally:
            bus.stop()
            node.close()
        for s, r in chunk:
            v, q = r.video_id, sinks[r.video_id]
            x, ok = np.zeros((len(q), 768), np.float16), np.zeros(len(q), bool)
            for j, a in enumerate(q):
                if a[5] is not None:
                    x[j], ok[j] = a[5], True
            f = OUT / s / f"{v}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f"{f.stem}.{'b' if reverse else 'a'}.tmp")
            with tmp.open("wb") as fh:
                np.savez(fh, t=np.array([(a[0] - first[v]).total_seconds() for a in q], np.float32), kind=np.array([a[1] for a in q], np.int8),
                     ep=np.array([a[2] for a in q], str), grp=np.array([a[3] for a in q], str),
                     p0=np.array([a[4] for a in q], np.float32), x=x, ok=ok, dur=np.float32(last.get(v, 0.0)))
            tmp.replace(f)
        print(f"{min(i + chunk_n, len(todo))}/{len(todo)}, {(time.monotonic() - t0) / 60:.1f} мин", flush=True)


def events(d: dict, s: np.ndarray, hits: int) -> list[float]:
    """Моменты тревог одного ролика. hits 0 — только эпизоды (K как есть); 1, 2 — ещё и сканирование, столько оценок >= THR подряд.
    Сканирование: вызовы с общим человеком не реже GAP_S — один эпизод, тревога одна. Тревоги двух видов с общим человеком в
    пределах DEDUP_S — одна драка (в правиле это был бы один эпизод)."""
    raw, done, eps = [], set(), []                        # eps: [люди, последний вызов, подряд, была тревога]
    for t, k, e, g, p in zip(d["t"], d["kind"], d["ep"], d["grp"], s):
        m = set(g.split(","))
        if not k:
            if p >= THR and e not in done:
                done.add(e)
                raw.append((float(t), 0, m))
        elif hits:
            ep = next((x for x in eps if x[0] & m and t - x[1] <= GAP_S), None)
            if ep is None:
                ep = [set(), t, 0, False]
                eps.append(ep)
            ep[0] |= m
            ep[1], ep[2] = t, ep[2] + 1 if p >= THR else 0
            if ep[2] >= hits and not ep[3]:
                ep[3] = True
                raw.append((float(t), 1, m))
    out = []
    for t, k, m in sorted(raw, key=lambda x: x[0]):
        if not any(k != k2 and m & m2 and t - t2 <= DEDUP_S for t2, k2, m2 in out):
            out.append((t, k, m))
    return [t for t, _, _ in out]


def cmd_report() -> None:
    import det_swap_report as R
    import torch
    import train_j2 as J2
    from vision.analytics.fight_video import make_head
    from vision.eval.matching import match_video
    ck = torch.load(ROOT / "weights/fight_video_m3_j2.pt", map_location="cpu", weights_only=False)
    heads = []
    for st in ck["head_states"]:
        h = make_head(ck["head_in"], ck["head_hidden"])
        h.load_state_dict(st)
        heads.append(h.eval())
    (lst, info), fold = R.fight_lists(), J2.load_all()[1]
    runs, calls, secs = {h: {} for h in (0, 1, 2)}, np.zeros(2, int), 0.0
    for s, vids in lst.items():
        tr = {v: dict(np.load(OUT / s / f"{v}.npz")) for v in vids if (OUT / s / f"{v}.npz").exists()}
        sc = J2.scores(tr, heads, only=None if s == "ubi_dev" else {v: fold[v] for v in tr})
        for v, d in tr.items():
            iv = info["iv"].get(v, []) if s.startswith("ubi") else []
            calls += np.bincount(d["kind"], minlength=2)
            secs += float(d["dur"])
            for h in runs:
                runs[h][v] = match_video(v, float(d["dur"]), iv, events(d, sc[v], h), 1.0, 2.0)
    print(f"роликов {len(runs[0])} из {sum(map(len, lst.values()))}; вызовов ступени 2: на эпизодах {calls[0]}, сканирование {calls[1]} "
          f"({calls.sum() / secs:.2f} в секунду видео)")
    base = R.fight_sum(list(runs[0].values()))
    print("  K как есть", json.dumps(base, ensure_ascii=False))
    gs = defaultdict(list)
    for v, r in runs[0].items():
        if v.startswith("ubi") and r.intervals:
            gs[info["roles"][v]["group72"]].append(v)
    ni = np.array([sum(len(runs[0][v].intervals) for v in q) for q in gs.values()])
    b = np.random.default_rng(0).integers(0, len(ni), (10000, len(ni)))
    for h in (1, 2):
        a = R.fight_sum(list(runs[h].values()))
        d = np.array([sum(runs[h][v].tp - runs[0][v].tp for v in q) for q in gs.values()])
        ci = np.percentile(100 * d[b].sum(1) / ni[b].sum(1), [5, 95])
        chk = {"+3 драки": a["found"] >= base["found"] + 3, "граница > 0": bool(ci[0] > 0), "ложных/ч <= +10%": a["fp_h"] <= 1.1 * base["fp_h"],
               "спортзал <= +1": a["gym_fp"] <= base["gym_fp"] + 1}
        print(f"  + пары, подряд {h}:", json.dumps(a, ensure_ascii=False))
        print(f"    {100 * d.sum() / ni.sum():+.1f} п.п., 90% [{ci[0]:+.1f}, {ci[1]:+.1f}];", chk, "ПРОШЁЛ" if all(chk.values()) else "НЕ ПРОШЁЛ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["guard", "trace", "report"])
    p.add_argument("--part", choices=["fights", "normal", "all"], default="all")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.cmd == "guard":
        L.cmd_guard("fight-scan")
    elif a.cmd == "trace":
        cmd_trace(a.part, a.limit, a.chunk, a.reverse)
    else:
        cmd_report()
