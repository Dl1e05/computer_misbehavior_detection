"""Правила предметов по кэшу рамок (trace_objects.py): находки краж и ложные в час, без видеокарты.

    python training/theft/replay.py --tag s_v1 --rule object_taken --set known_s=30 --conf 0.3
    python training/theft/replay.py --tag s_v1 --rule property_taken --zones frame        # зона — весь кадр

Наборы: theft_dev — кражи MEVA (камера G331), yt_dev — YouTube, meva_dev — ложные в час. Кража найдена, если событие в
[начало − 2 с, конец + 10 с]; рамки событий печатаются — находку подтверждаем глазами по рамке вещи.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]
from trace_objects import FPS, TRACE, clips, frames  # noqa: E402
from vision.rules import RULES, RuleContext  # noqa: E402  (правила — раньше трекера: иначе круговой импорт)
from vision.analytics.tracker import CameraTracker  # noqa: E402
from vision.analytics.zones import Zone  # noqa: E402
from vision.inference.objects import NAMES  # noqa: E402

T0 = datetime(2026, 12, 19, tzinfo=timezone.utc)
BEFORE, AFTER = 2.0, 10.0
AFTER_PLACE = 25.0                                    # «унесли с места» ждёт gone_s и пока отойдут люди


def truth(name: str) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list] = {}
    if name.startswith("theft"):
        for r in csv.DictReader((ROOT / "data/annotations/meva_theft.csv").open(encoding="utf-8")):
            if r["type"] == "person_steals_object":
                out.setdefault(Path(r["video"]).stem, []).append((float(r["start_s"]), float(r["end_s"])))
    elif name.startswith("yt"):
        for r in csv.DictReader((ROOT / "data/annotations/yt_segments.csv").open(encoding="utf-8")):
            if r["type"] == "theft":
                t0 = float(r["cam_start_s"])
                out[r["clip_id"]] = [(float(r["act_start_s"]) - t0, float(r["act_end_s"]) - t0)]
    elif name.startswith("synth"):
        path = ROOT / f"data/processed/objects/synth/{name[6:]}/truth.json"
        out = {k: [(v["t"], v["t"])] for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    return out


def replay(path: Path, tag: str, rule_name: str, params: dict, conf: float, app: dict) -> tuple[list[dict], float]:
    z = np.load(TRACE / tag / f"{path.stem}.npz")
    split = lambda b, n: np.split(b, np.cumsum(n)[:-1]) if len(n) else []  # noqa: E731
    P, O, step = split(z["pb"], z["pn"]), split(z["ob"], z["on"]), int(z["step"])
    rule = RULES[rule_name](path.stem, params)
    people = CameraTracker.from_config("p", FPS, app["tracker"])
    things = CameraTracker.from_config("o", FPS / step, {**app["tracker"], "track_thresh": conf, "min_hits": 2, "lost_s": 5.0})
    out = []
    for i, (t, im) in enumerate(frames(path)):
        if i >= len(P):
            break
        h, w = im.shape[:2]
        tr = people.update(P[i], im)
        objs = things.update(O[i // step], im) if i % step == 0 else None
        if objs is None:                                       # предметы на этом кадре не искали
            continue
        ctx = RuleContext(path.stem, T0 + timedelta(seconds=float(t)), w, h, tr, image=im, objects=objs, object_names=NAMES)
        out += [{"t": round(float(t), 1), "cls": d.extra["object_class"], "conf": d.confidence, "bbox": d.bbox,
                 "who": [p.track_id for p in d.participants]} for d in rule.update(ctx)]
    return out, float(z["ts"][-1])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rule", default="object_taken", choices=["object_taken", "abandoned_object", "property_taken"])
    ap.add_argument("--sets", default="theft_dev,yt_dev,meva_dev")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--conf", type=float, default=0.3, help="порог старта трека предмета")
    ap.add_argument("--out", default="base")
    args = ap.parse_args()
    app = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))
    base = {"classes": ["bag", "laptop", "phone"], "min_conf": 0.15}
    if args.rule == "property_taken":
        base["classes"] = ["monitor", "laptop", "keyboard"]
    params = {**base, **{k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}}
    after = AFTER_PLACE if args.rule == "property_taken" else AFTER
    rep = {"params": params, "conf": args.conf, "tag": args.tag}
    for name in args.sets.split(","):
        gt, found, total, false, hours = truth(name), 0, 0, 0, 0.0
        for p in clips(name):
            own = dict(params)
            if args.rule == "property_taken":
                own["zones"] = [Zone("7b0f9a52-5a7c-4b0e-9c53-0d6f2f9f0a01", p.stem, [(0, 0), (1, 0), (1, 1), (0, 1)])]
            ev, dur = replay(p, args.tag, args.rule, own, args.conf, app)
            hours += dur / 3600
            iv = gt.get(p.stem, [])
            hit = [any(a - BEFORE <= e["t"] <= b + after for e in ev) for a, b in iv]
            bad = [e for e in ev if not any(a - BEFORE <= e["t"] <= b + after for a, b in iv)]
            found, total, false = found + sum(hit), total + len(iv), false + len(bad)
            if ev or iv:
                print(f"  {p.stem}: кражи {[(round(a), round(b)) for a, b in iv]} найдено {sum(hit)}/{len(iv)}; события {ev}")
            rep.setdefault(name, {})[p.stem] = ev
        print(f"{name}: найдено {found}/{total}, ложных {false} за {hours:.2f} ч = {false / max(hours, 1e-6):.2f}/ч", flush=True)
        rep[f"{name}_итог"] = [found, total, false, round(hours, 2)]
    (ROOT / f"reports/eval/objects_{args.rule}_{args.out}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
