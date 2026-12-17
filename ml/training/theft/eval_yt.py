"""Правила на роликах YouTube (THEFT_YT.md): сколько настоящих краж и порч найдено, и ложные в час на MEVA.

    python training/theft/eval_yt.py --rule object_taken --set known_s=5
    python training/theft/eval_yt.py --rule object_taken --set known_s=5 --weights weights/yolo26s.pt --meva
    python training/theft/eval_yt.py --rule camera_tampering

По умолчанию dev; --split test — один раз в конце, запуск пишется в reports/eval/test_runs.csv. Параметры правил — cam-01 из cameras.yaml, --set их меняет. Событие засчитано, если попало в
[начало действия − 2 с, конец + 10 с]. --meva: обычная запись (MEVA fight dev, 2.7 ч) — ложные в час.
Выход: reports/eval/yt_<правило>_<tag>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_events import load_yaml, rule_params, run_videos  # noqa: E402
from vision.eval.datasets import read_manifest  # noqa: E402
from vision.eval.matching import match_video, summarize  # noqa: E402

TYPE = {"object_taken": "theft", "camera_tampering": "vandalism"}
BEFORE_S, AFTER_S = 2.0, 10.0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", required=True, choices=sorted(TYPE))
    ap.add_argument("--set", action="append", default=[], help="параметр правила: known_s=5")
    ap.add_argument("--weights", help="детектор вместо app.yaml")
    ap.add_argument("--meva", action="store_true", help="ещё и ложные в час на MEVA dev")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--object", help="только ролики с этим object (camera — порча камеры)")
    ap.add_argument("--no-yt", action="store_true")
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()
    app = load_yaml("app.yaml")
    if args.weights:
        app["detector"]["weights"] = args.weights
    params = rule_params(args.rule, "cam-01", [f"{args.rule}.{s}" for s in args.set])
    rules = {args.rule: params}
    run = SimpleNamespace(chunk=8, fps=8.0, hold_s=0.0)
    rep = {"created": f"{datetime.now():%Y-%m-%d %H:%M}", "rules": rules, "detector": app["detector"]["weights"]}

    if not args.no_yt:
        with (ROOT / "data/annotations/yt_segments.csv").open(encoding="utf-8") as fh:
            segs = [r for r in csv.DictReader(fh) if r["type"] == TYPE[args.rule] and r["split"] == args.split
                    and args.object in (None, r["object"])]
        if args.split == "test":
            with (ROOT / "reports/eval/test_runs.csv").open("a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([rep["created"], f"youtube-{args.object or 'all'}", f"yt_{args.rule}_{args.tag}",
                                         json.dumps(rules, ensure_ascii=False), app["versions"]["rules"][args.rule]])
        rows = [SimpleNamespace(video_id=r["clip_id"], file=f"data/raw/youtube/{r['clip_id']}.mp4", crop="") for r in segs]
        events, dur, _ = run_videos(rows, rules, run, app)
        res, rep["videos"] = [], []
        for r in segs:
            t0, vid = float(r["cam_start_s"]), r["clip_id"]
            iv = [(float(r["act_start_s"]) - t0, float(r["act_end_s"]) - t0)]
            evs = events.get(vid, [])
            m = match_video(vid, dur.get(vid, 0.0), iv, [e[2] for e in evs], BEFORE_S, AFTER_S)
            res.append(m)
            rep["videos"].append({"clip": vid, "object": r["object"], "act": iv[0], "events": evs, "found": m.tp > 0,
                                  "false": m.fp})
            print(f"{vid} {r['object']:8s} действие {iv[0][0]:.0f}-{iv[0][1]:.0f} с, события "
                  f"{[e[2] for e in evs]} -> {'НАЙДЕНО' if m.tp else 'нет'}")
        rep[f"youtube_{args.split}"] = summarize(res)
        for obj in sorted({r["object"] for r in segs}):
            ms = [m for m, r in zip(res, segs) if r["object"] == obj]
            print(f"  {obj}: {sum(m.tp for m in ms)}/{len(ms)}")
        s = rep[f"youtube_{args.split}"]
        print(f"YouTube {args.split}: найдено {s['tp']}/{s['intervals']}, ложных {s['fp']}")
    if args.meva:
        rows = [r for r in read_manifest(ROOT / "data/manifest.csv")
                if r.source == "meva" and r.task == "fight" and r.split == "dev"]
        events, dur, _ = run_videos(rows, rules, run, app)
        n, h = sum(map(len, events.values())), sum(dur.values()) / 3600
        rep["meva_dev"] = {"events": n, "hours": round(h, 2), "per_hour": round(n / h, 2), "list": events}
        print(f"MEVA dev: событий {n} за {h:.2f} ч = {n / h:.2f}/ч")
    out = ROOT / "reports" / "eval" / f"yt_{args.rule}_{args.tag}.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
