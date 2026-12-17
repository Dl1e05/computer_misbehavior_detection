"""scene_change на порче предметов с YouTube (THEFT_YT.md, только dev): зоны из data/annotations/yt_rois.csv.

    python training/theft/eval_rois.py --set learn_s=2 --set hold_s=3

Событие засчитано в [начало действия − 2 с, конец + 10 с]. Выход: reports/eval/yt_scene_change_<tag>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_events import load_yaml, rule_params, run_videos  # noqa: E402
from vision.analytics.zones import Zone  # noqa: E402
from vision.eval.datasets import read_manifest  # noqa: E402


def read(name: str) -> list[dict]:
    with (ROOT / "data" / "annotations" / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def meva(base: dict, tag: str) -> None:
    rows = [r for r in read_manifest(ROOT / "data/manifest.csv")
            if r.source == "meva" and r.task == "fight" and r.split == "dev"]
    boxes = [(x, y) for x in (0.15, 0.65) for y in (0.15, 0.55)]
    zones = {}
    for r in rows:
        for i, (x, y) in enumerate(boxes):
            zid = f"{r.video_id}-{i}"
            zones[zid] = Zone(zid, r.video_id, [(x, y), (x + 0.2, y), (x + 0.2, y + 0.3), (x, y + 0.3)])
    events, hours = {}, 0.0
    for r in rows:                                              # по одному: у правила свой список зон на камеру
        own = {k: z for k, z in zones.items() if z.camera_id == r.video_id}
        ev, dur, _ = run_videos([r], {"scene_change": {**base, "zones": list(own)}},
                                SimpleNamespace(chunk=1, fps=8.0, hold_s=0.0), load_yaml("app.yaml"), own)
        events[r.video_id], hours = [e[2] for e in ev.get(r.video_id, [])], hours + sum(dur.values()) / 3600
    n = sum(map(len, events.values()))
    print(f"MEVA dev, {base}: событий {n} за {hours:.2f} ч = {n / hours:.2f}/ч")
    (ROOT / f"reports/eval/yt_scene_change_{tag}.json").write_text(
        json.dumps({"params": base, "per_hour": round(n / hours, 2), "events": events}, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--meva", action="store_true", help="ложные в час: MEVA fight dev, 4 одинаковые зоны на камеру")
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()
    segs = {r["video_id"]: r for r in read("yt_segments.csv")}
    base = rule_params("scene_change", "cam-scene", [f"scene_change.{s}" for s in args.set])
    if args.meva:
        return meva(base, args.tag)
    run, out = SimpleNamespace(chunk=1, fps=8.0, hold_s=0.0), []
    for vid in dict.fromkeys(r["video_id"] for r in read("yt_rois.csv")):
        s = segs[vid]
        if s["split"] != "dev":
            sys.exit(f"не dev: {vid}")
        cid, t0 = s["clip_id"], float(s["cam_start_s"])
        zones = {f"{cid}-{r['zone']}": Zone(f"{cid}-{r['zone']}", cid, [tuple(map(float, p.split())) for p in r["polygon"].split(";")])
                 for r in read("yt_rois.csv") if r["video_id"] == vid}
        row = SimpleNamespace(video_id=cid, file=f"data/raw/youtube/{cid}.mp4", crop="")
        ev, _, _ = run_videos([row], {"scene_change": {**base, "zones": list(zones)}}, run, load_yaml("app.yaml"), zones)
        ts = [e[2] for e in ev.get(cid, [])]
        a, b = float(s["act_start_s"]) - t0, float(s["act_end_s"]) - t0
        hit = any(a - 2 <= t <= b + 10 for t in ts)
        out.append({"clip": cid, "act": [a, b], "events": ts, "found": hit})
        print(f"{cid} действие {a:.0f}-{b:.0f} с, события {ts} -> {'НАЙДЕНО' if hit else 'нет'}", flush=True)
    (ROOT / f"reports/eval/yt_scene_change_{args.tag}.json").write_text(
        json.dumps({"params": base, "videos": out}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
