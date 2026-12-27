"""Правила предметов по кэшу рамок (trace_objects.py): находки краж и ложные в час, без видеокарты.

    python training/theft/replay.py --tag x1280 --variants training/theft/variants_dev.json --out dev

Варианты — список {"name", "rule", "conf", "params", "sets"}; за один проход по ролику считаются все (видео читается один раз).
sets у варианта — только эти наборы. Наборы: theft_dev — кражи MEVA (камера G331), yt_dev — YouTube, meva_dev — ложные в час,
synth_dev — стёртые вещи (taken_synth.py). Кража найдена, если событие в [начало − 2 с, конец + 10 с]; у synth и MEVA — ещё и по
месту вещи (рамки пересекаются). Для YouTube рамок вещей нет: рамку события проверяем глазами.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]
from trace_objects import FPS, TRACE, clips, frames  # noqa: E402
from vision.rules import RULES, RuleContext  # noqa: E402  (правила — раньше трекера: иначе круговой импорт)
from vision.analytics.objects import _iou  # noqa: E402
from vision.analytics.tracker import CameraTracker  # noqa: E402
from vision.analytics.zones import Zone  # noqa: E402
from vision.inference.objects import NAMES, keep_plausible  # noqa: E402

T0 = datetime(2026, 12, 19, tzinfo=timezone.utc)
BEFORE, AFTER = 2.0, 10.0
AFTER_PLACE = 25.0                                    # «унесли с места» ждёт gone_s и пока отойдут люди
# рамка украденной вещи в начале кражи (разметка MEVA, 1920x1080): находка — только на ней, а не «что-то рядом по времени»
STOLEN = {("2018-03-05.13-15-01.bus.G331", 206): (968, 902, 1154, 1079), ("2018-03-15.14-55-00.bus.G331", 114): (1120, 791, 1262, 907),
          ("2018-03-15.15-10-00.bus.G331", 210): (669, 349, 779, 418), ("2018-03-15.14-50-00.school.G421", 218): (948, 485, 1032, 594),
          ("2018-03-15.14-50-00.school.G421", 258): (857, 398, 959, 431)}
MIN_CONF = {0: 0.15, 1: 0.25, 2: 0.15, 3: 0.20, 4: 0.35}   # пороги детектора из OBJECTS_V1.md


def truth(name: str) -> dict[str, list[tuple]]:
    """ролик -> [(начало, конец, рамка вещи или None)]"""
    out: dict[str, list] = {}
    if name.startswith("theft"):
        for r in csv.DictReader((ROOT / "data/annotations/meva_theft.csv").open(encoding="utf-8")):
            if r["type"] == "person_steals_object":
                stem, t = Path(r["video"]).stem, float(r["start_s"])
                box = STOLEN.get((stem, int(t)))
                out.setdefault(stem, []).append((t, float(r["end_s"]), box and [v / s for v, s in zip(box, (1920, 1080) * 2)]))
    elif name.startswith("yt"):
        for r in csv.DictReader((ROOT / "data/annotations/yt_segments.csv").open(encoding="utf-8")):
            if r["type"] == "theft":
                t0 = float(r["cam_start_s"])
                out[r["clip_id"]] = [(float(r["act_start_s"]) - t0, float(r["act_end_s"]) - t0, None)]
    elif name.startswith("synth"):
        path = ROOT / f"data/processed/objects/synth/{name[6:]}/truth.json"
        out = {k: [(v["t"], v["t"], v["box"])] for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    return out


def replay(path: Path, tag: str, variants: list[dict], app: dict) -> tuple[dict[str, list[dict]], float, dict[str, tuple]]:
    """-> события вариантов, секунд в ролике, у вариантов с проверкой камеры — (кадров на паузе, проверено)."""
    z = np.load(TRACE / tag / f"{path.stem}.npz")
    split = lambda b, n: np.split(b, np.cumsum(n)[:-1]) if len(n) else []  # noqa: E731
    P, O, step = split(z["pb"], z["pn"]), split(z["ob"], z["on"]), int(z["step"])
    rules = {}
    for v in variants:
        params = dict(v["params"])
        if v["rule"] == "property_taken":                      # зона — весь кадр: ложных больше, чем у зоны-стола
            params["zones"] = [Zone("7b0f9a52-5a7c-4b0e-9c53-0d6f2f9f0a01", path.stem, [(0, 0), (1, 0), (1, 1), (0, 1)])]
        rules[v["name"]] = (v["conf"], RULES[v["rule"]](path.stem, params))
    people = CameraTracker.from_config("p", FPS, app["tracker"])
    things = {c: CameraTracker.from_config(f"o{c}", FPS / step, {**app["tracker"], "track_thresh": c, "min_hits": 2, "lost_s": 5.0})
              for c in {v["conf"] for v in variants}}
    out: dict[str, list] = {v["name"]: [] for v in variants}
    for i, (t, im) in enumerate(frames(path)):
        if i >= len(P):
            break
        h, w = im.shape[:2]
        tr = people.update(P[i], im)
        if i % step:                                           # предметы на этом кадре не искали
            continue
        boxes = keep_plausible(O[i // step], (h, w), MIN_CONF, 0.3)
        objs = {c: k.update(boxes, im) for c, k in things.items()}
        for name, (c, rule) in rules.items():
            ctx = RuleContext(path.stem, T0 + timedelta(seconds=float(t)), w, h, tr, image=im, objects=objs[c], object_names=NAMES)
            out[name] += [{"t": round(float(t), 1), "cls": d.extra["object_class"], "conf": d.confidence, "bbox": d.bbox,
                           "who": [p.track_id for p in d.participants]} for d in rule.update(ctx)]
    guards = {n: r.guard for n, (_, r) in rules.items() if getattr(r, "guard", None)}
    return out, float(z["ts"][-1]), {n: (g.paused, g.checks) for n, g in guards.items()}


def _quiet() -> None:
    import cv2
    cv2.setNumThreads(1)


def hits(e: dict, iv: tuple, after: float) -> bool:
    a, b, box = iv
    return a - BEFORE <= e["t"] <= b + after and (box is None or _iou(e["bbox"], box) >= 0.2)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variants", type=Path, required=True)
    ap.add_argument("--sets", default="theft_dev,yt_dev,meva_dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1, help="роликов одновременно (процессор, ~300 МБ памяти на каждый)")
    args = ap.parse_args()
    app = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))
    variants = json.loads(args.variants.read_text(encoding="utf-8"))
    rep: dict = {"tag": args.tag, "variants": variants, "итог": {}, "события": {}}
    path = ROOT / f"reports/eval/objects_rules_{args.out}.json"
    for name in args.sets.split(","):
        use = [v for v in variants if name in v.get("sets", [name])]
        gt, hours = truth(name), 0.0
        score = {v["name"]: [0, 0, 0] for v in use}             # найдено, всего, ложных
        cls = {}
        if name.startswith("synth"):
            raw = json.loads((ROOT / f"data/processed/objects/synth/{name[6:]}/truth.json").read_text(encoding="utf-8"))
            cls = {k: NAMES[v["cls"]] for k, v in raw.items()}
        files, n = clips(name), len(clips(name))
        with ProcessPoolExecutor(args.jobs, initializer=_quiet) as pool:
            done = list(pool.map(replay, files, [args.tag] * n, [use] * n, [app] * n))
        pause = {v["name"]: [0, 0] for v in use}
        for p, (events, dur, guards) in zip(files, done):
            hours += dur / 3600
            for g, (a, b) in guards.items():
                pause[g][0] += a
                pause[g][1] += b
                if a:
                    rep.setdefault("пауза", {}).setdefault(g, {})[p.stem] = [a, b]
            iv = gt.get(p.stem, [])
            for v in use:
                if name.startswith("synth") and cls[p.stem] not in v["params"]["classes"]:
                    continue                                    # правило этот класс не охраняет
                ev, after = events[v["name"]], AFTER_PLACE if v["rule"] == "property_taken" else AFTER
                s = score[v["name"]]
                s[0] += sum(any(hits(e, x, after) for e in ev) for x in iv)
                s[1] += len(iv)
                s[2] += sum(not any(hits(e, x, after) for x in iv) for e in ev)
                if ev:
                    rep["события"].setdefault(v["name"], {})[p.stem] = ev
        for n, (a, b, c) in score.items():
            rep["итог"].setdefault(n, {})[name] = {"найдено": a, "всего": b, "ложных": c, "часов": round(hours, 2)}
            share = 100 * pause[n][0] / max(pause[n][1], 1)
            print(f"{name:10s} {n:28s} найдено {a}/{b}, ложных {c} за {hours:.2f} ч = {c / max(hours, 1e-6):.2f}/ч, "
                  f"на паузе {share:.1f}% времени", flush=True)
        path.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
