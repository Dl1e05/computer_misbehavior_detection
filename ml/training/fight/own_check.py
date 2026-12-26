"""Разбор своих записей (data/own/fight): почему ступень 2 не подтверждает. Правило — рабочее (backend_rules.fight), веса и пороги те же.

Каждый ролик идёт с разной частотой кадров, вариант old — как сейчас, s2 — ровные по времени кадры в ступени 2 (lowfps.even).
Печатает лучшие оценки ступеней 1 и 2 внутри и вне драки и события. Это разбор, а не точность: драк всего две.

    python training/fight/own_check.py --fps 8 6 4 3 [--calls]
"""
from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict

from lowfps import ROOT, even

LIST = ROOT / "data/splits/own_fight_dev.csv"              # video_id, file, start, end (драка, с; пусто — драки нет)


class Even:
    needs_images = True

    def __init__(self, base):
        self.base = base

    def score(self, window, group, window_s=None):
        return self.base.score(even(window), group, window_s)


class Log:
    """Пропускает оценку через себя и записывает её: (секунда, оценка, группа)."""

    def __init__(self, base, t0, out):
        self.base, self.t0, self.out, self.needs_images = base, t0, out, base.needs_images

    def _put(self, window, group, s):
        self.out.append(((window[-1].ts - self.t0.setdefault("t", window[0].ts)).total_seconds(), s, list(group)))

    def score(self, window, group, window_s=None):
        s = self.base.score(window, group, window_s)
        self._put(window, group, s)
        return s

    def score_many(self, window, groups, window_s=None):
        r = self.base.score_many(window, groups, window_s)
        for g, s in zip(groups, r):
            self._put(window, g, s)
        return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=float, nargs="+", default=[8, 6, 4, 3])
    ap.add_argument("--calls", action="store_true", help="все вызовы ступени 2")
    ap.add_argument("--force", action="store_true", help="раз в секунду спросить ступень 2 о каждой группе, даже если ступень 1 молчит (на события не влияет)")
    a = ap.parse_args()
    import yaml
    from vision.analytics.fight_scorer import candidate_groups
    from vision.rules.fight import FightRule
    from vision.runtime.bus import FrameBus
    from vision.runtime.pipeline import Pipeline
    logging.disable(logging.WARNING)
    app = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))
    params = yaml.safe_load((ROOT / "configs/cameras.yaml").read_text(encoding="utf-8"))["backend_rules"]["fight"]
    rows = list(csv.DictReader(LIST.open(encoding="utf-8")))
    shared = None
    print("suspect_thr", params["suspect_thr"], "suspect2_thr", params["suspect2_thr"], "confirm_thr", params["confirm_thr"])
    for fps in a.fps:
        ids = {f"{r['video_id']}.{v}": (r, v) for r in rows for v in ("old", "s2")}
        cams = [{"id": c, "source": r["file"], "process_fps": fps, "realtime": False, "hold_last_s": 0.0, "rules": {"fight": params}}
                for c, (r, _) in ids.items()]
        node = Pipeline(app, cams, {}, ROOT, fast=True, faces=False, mqtt=False, shared=shared)
        shared = shared or node
        asked = {}
        s1, s2, ev, seen, t0 = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(dict)
        for c, (_, v) in ids.items():
            rule = next(x for x in node.rules[c] if isinstance(x, FightRule))
            rule.scorer = Log(rule.scorer, t0[c], s1[c])
            base = rule.confirm_scorer
            asked[c] = (rule, Even(base) if v == "s2" else base)
            rule.confirm_scorer = Log(Even(base) if v == "s2" else base, t0[c], s2[c])
        forced, last_ask = defaultdict(list), {}
        bus = FrameBus(node.sources, drop_old=False).start()
        try:
            while not bus.done:
                for o in node.process(bus.next_batch(timeout=1.0)):
                    c = o.frame.camera_id
                    t = (o.frame.ts - t0[c].setdefault("t", o.frame.ts)).total_seconds()
                    seen[c].append((t, len(o.tracks)))
                    if a.force and t - last_ask.get(c, -9) >= 0.99:
                        last_ask[c] = t
                        rule, sc = asked[c]
                        w = list(rule._window)
                        gs = candidate_groups(w[-1].boxes, rule.close_k, True) if w else []
                        if gs:
                            one = rule.scorer.base.score_many(w, gs, rule.window_s)
                            forced[c] += [(t, sc.score(w, g, rule.window_s), p, len(g)) for g, p in zip(gs, one)]
                    ev[c] += [(round(t, 1), e.event_type) for e in o.events if e.incident_type == "fight"]
        finally:
            bus.stop()
            node.close()
        for c, (r, v) in ids.items():
            lo, hi = (float(r["start"]), float(r["end"])) if r["start"] else (1e9, 1e9)
            ins = lambda q: [x for x in q if lo <= x[0] <= hi + 2]  # noqa: E731, B023   окно 2 с: сразу после драки она ещё в окне
            top = lambda q: f"{max((x[1] for x in q), default=0):.2f}"  # noqa: E731
            out = lambda q: [x for x in q if x not in ins(q)]  # noqa: E731, B023
            n = [k for t, k in seen[c] if lo <= t <= hi]
            print(f"{fps:g} к/с {c:12} драка {r['start'] or '—'}–{r['end']}: ступень 1 {top(ins(s1[c]))} (вне {top(out(s1[c]))}), ступень 2 "
                  f"{top(ins(s2[c]))} (вне {top(out(s2[c]))}), вызовов {len(s2[c])}, двое видны {sum(k >= 2 for k in n)}/{len(n)}; события {ev[c]}")
            if a.force:
                print(f"     спросить принудительно: в драке {top(ins(forced[c]))}, вне {top(out(forced[c]))};",
                      "с, ступень 2, ступень 1, людей:", [(round(t, 1), round(s, 2), round(p, 2), n) for t, s, p, n in forced[c]])
            if a.calls:
                print("     ступень 2:", [(round(t, 1), round(s, 2), len(g)) for t, s, g in s2[c]])


if __name__ == "__main__":
    main()
