"""Драка, когда узел не успевает за видео: ровные по времени кадры против застывшего первого (reports/eval/FIGHT_LOWFPS.md).

Обучения нет, рабочий код не меняется. Один проход видео с частотой --fps, на каждой камере два правила fight:
обычная ступень 1 (на её вызовах ступень 2 считается двумя способами: old — как сейчас, s2 — ровные кадры) и ступень 1 с
ровными кадрами (both — ровные кадры в обеих ступенях). Ступень 2 ничего не подтверждает, как в trace_m3.py.

    python training/fight/lowfps.py guard                           # сторож утечек, до замера
    python training/fight/lowfps.py trace --fps 4 --part fights     # потом --part normal
    python training/fight/lowfps.py report --fps 4                  # процессор
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("training/common", "training/fight", "src", "scripts")]
sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data/processed/fight_lowfps"
STEPS, FPS, MIN_FRAMES, MIN_SPAN = 16, 8.0, 4, 1.5
VARIANTS = ("old", "s2", "both")


def even(window, steps: int = STEPS, fps: float = FPS):
    """Окно -> steps кадров с шагом 1/fps до последнего, для каждого момента — ближайший настоящий кадр.
    Кадров и так хватает, их меньше MIN_FRAMES или окно ещё не набралось (начало видео) — окно не меняется."""
    n = len(window)
    if n >= steps or n < MIN_FRAMES or (window[-1].ts - window[0].ts).total_seconds() < MIN_SPAN:
        return window
    last, out, i = window[-1].ts, [], 0
    for k in range(steps - 1, -1, -1):
        want = last - timedelta(seconds=k / fps)
        while i + 1 < n and abs(window[i + 1].ts - want) <= abs(window[i].ts - want):
            i += 1
        out.append(window[i])
    return out


class EvenStage1:
    needs_images = False

    def __init__(self, base):
        self.base = base

    def score_many(self, window, groups, window_s=None):
        return self.base.score_many(even(window), groups, window_s)


class Recorder:
    """Вместо ступени 2: пишет оценку 1.0.0 и признаки Swin для каждого варианта окна, возвращает 0."""
    needs_images = True

    def __init__(self, base, swin, rule, cam, sinks: dict):
        self.base, self.swin, self.rule, self.cam, self.sinks = base, swin, rule, cam, sinks

    def score(self, window, group, window_s=None) -> float:
        ep = self.rule._episode_for(group)
        for name, sink in self.sinks.items():
            w = window if name == "old" else even(window)
            clip = self.swin.clip(w, group)
            sink[self.cam].append((window[-1].ts, ep.episode_id if ep else "", self.base.score(w, group, window_s),
                                   None if clip is None else self.swin.features(clip), len(window)))
        return 0.0


def cmd_trace(fps: float, part: str, limit: int, chunk_n: int) -> None:
    import trace_m3 as M
    from det_swap import fight_lists
    from vision.rules.fight import FightRule
    from vision.runtime.bus import FrameBus
    from vision.runtime.pipeline import Pipeline
    lst, info = fight_lists()
    todo = []
    for s, q in lst.items():
        files = {r.video_id: r for r in M.rows_for(s)}
        todo += [(s, files[v]) for v in q if (part == "all" or bool(info["iv"].get(v)) == (part == "fights"))
                 and not (OUT / f"{fps:g}_both" / "fight" / s / f"{v}.npz").exists()]
    todo = todo[:limit] if limit else todo
    params = M.rule_params("fight", None, [])
    app, swin, shared, t0 = M.load_yaml("app.yaml"), M.swin_backbone(), None, time.monotonic()
    print(f"{fps:g} к/с, {part}: осталось роликов {len(todo)}; правило {params}", flush=True)
    for i in range(0, len(todo), chunk_n):
        chunk = todo[i:i + chunk_n]
        cams = [{"id": r.video_id, "source": r.file, "process_fps": fps, "realtime": False, "hold_last_s": 0.0,
                 "crop": [float(x) for x in r.crop.split(",")] if r.crop else None, "rules": {"fight": params}} for _, r in chunk]
        node = Pipeline(app, cams, {}, ROOT, fast=True, faces=False, mqtt=False, shared=shared)
        shared = shared or node
        sinks = {v: defaultdict(list) for v in VARIANTS}
        for cid, rs in node.rules.items():
            rule = next(r for r in rs if isinstance(r, FightRule))
            twin = FightRule(cid, params)
            twin.scorer = EvenStage1(rule.scorer)
            base = rule.confirm_scorer
            rule.confirm_scorer = Recorder(base, swin, rule, cid, {k: sinks[k] for k in ("old", "s2")})
            twin.confirm_scorer = Recorder(base, swin, twin, cid, {"both": sinks["both"]})
            rs.append(twin)
        first, last, frames = {}, {}, defaultdict(int)
        bus = FrameBus(node.sources, drop_old=False).start()
        try:
            while not bus.done:
                for o in node.process(bus.next_batch(timeout=1.0)):
                    c = o.frame.camera_id
                    last[c] = (o.frame.ts - first.setdefault(c, o.frame.ts)).total_seconds()
                    frames[c] += 1
        finally:
            bus.stop()
            node.close()
        for s, r in chunk:
            v = r.video_id
            for name in VARIANTS:                              # both — последним: по нему видно, что ролик готов
                q = sinks[name][v]
                x, ok = np.zeros((len(q), 768), np.float16), np.zeros(len(q), bool)
                for j, rec in enumerate(q):
                    if rec[3] is not None:
                        x[j], ok[j] = rec[3], True
                f = OUT / f"{fps:g}_{name}" / "fight" / s / f"{v}.npz"
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, t=np.array([(a[0] - first[v]).total_seconds() for a in q], np.float32), ep=np.array([a[1] for a in q]),
                         p0=np.array([a[2] for a in q], np.float32), x=x, ok=ok, n=np.array([a[4] for a in q], np.int16),
                         dur=np.float32(last.get(v, 0.0)), frames=np.int32(frames[v]))
        print(f"{i + len(chunk)}/{len(todo)}, {(time.monotonic() - t0) / 60:.1f} мин", flush=True)


def cmd_guard(name: str = "fight-lowfps") -> None:
    """Сторож: тот же чистый список и те же сети, что в det_swap_guard.py, обрезка полей в один и в два прохода. Утечка — код 1."""
    import det_swap_guard as D
    lists, run, one = D.fight_lists, D.run, D.G.trim
    D.fight_lists = lambda clean=True: lists(True)
    D.run = lambda n, *a: run(n.replace("det-swap-fight", name), *a)
    bad = D.fight()[0]
    D.G.trim, D.PRINTS = lambda im: one(one(im)), D.G.Prints(ROOT / "data/processed/det_swap/prints_trim2.sqlite")
    bad |= D.fight()[0]
    print("УТЕЧКА:" if bad else "утечки нет", *bad)
    sys.exit(bool(bad))


def cmd_report(fps: float) -> None:
    import det_swap_report as R
    lst, info = R.fight_lists()
    base, runs = R.OUT, {}
    runs["8 к/с, как сейчас"] = R.fight("yolo26n", lst, info)["res"]
    R.OUT = OUT
    for v in VARIANTS:
        runs[v] = R.fight(f"{fps:g}_{v}", lst, info)["res"]
    R.OUT = base
    both = set.intersection(*(set(r) for r in runs.values()))
    print(f"{fps:g} к/с: роликов {len(both)} из {sum(map(len, lst.values()))}")
    for name, r in runs.items():
        print(" ", name, json.dumps(R.fight_sum([r[v] for v in both]), ensure_ascii=False))
    gs = defaultdict(list)
    for v in both:
        if v.startswith("ubi") and runs["old"][v].intervals:
            gs[info["roles"][v]["group72"]].append(v)
    ni = np.array([sum(len(runs["old"][v].intervals) for v in q) for q in gs.values()])
    b = np.random.default_rng(0).integers(0, len(ni), (10000, len(ni)))
    for name in ("s2", "both"):
        d = np.array([sum(runs[name][v].tp - runs["old"][v].tp for v in q) for q in gs.values()])
        ci = np.percentile(100 * d[b].sum(1) / ni[b].sum(1), [5, 95])
        print(f"  {name} против old: {100 * d.sum() / ni.sum():+.1f} п.п., 90% [{ci[0]:+.1f}, {ci[1]:+.1f}], групп камер {len(ni)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["guard", "trace", "report"])
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--part", choices=["fights", "normal", "all"], default="all")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "guard":
        cmd_guard()
    elif a.cmd == "trace":
        cmd_trace(a.fps, a.part, a.limit, a.chunk)
    else:
        cmd_report(a.fps)
