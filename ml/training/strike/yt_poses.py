"""STRIKE_V1: скелеты роликов порчи YouTube и (--ucf) отобранных роликов UCF-Crime Vandalism, где видно тело. --split test — только один раз, после заморозки кандидата."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "training/common"):
    sys.path.insert(0, str(ROOT / p))

from extract_poses import SINK, save  # noqa: E402

OUT = ROOT / "data/processed/strike/yt"
UCF = (2, 5, 12, 14, 19, 21, 22, 24, 25, 26, 30, 33, 34, 35, 38, 40, 43, 45, 48, 50)      # тестовых среди них нет

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--ucf", action="store_true")
    ap.add_argument("--burglary", action="store_true", help="ролики Burglary с разметкой ударов (dev)")
    args = ap.parse_args()
    from eval_events import load_yaml
    from vision.runtime.bus import FrameBus
    from vision.runtime.pipeline import Pipeline

    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader((ROOT / "data/annotations/yt_segments.csv").open(encoding="utf-8"))
            if r["type"] == "vandalism" and r["split"] == args.split]
    for r in rows:
        r["file"] = f"data/raw/youtube/{r['clip_id']}.mp4"
    if args.ucf:
        OUT = ROOT / "data/processed/strike/ucf"
        OUT.mkdir(parents=True, exist_ok=True)
        rows = [{"clip_id": f"ucf-V{n:03d}", "file": f"data/raw/ucf_crime/UCF_Crimes/Videos/Vandalism/Vandalism{n:03d}_x264.mp4"}
                for n in UCF]
    if args.burglary:
        OUT = ROOT / "data/processed/strike/ucf"
        rows = [{"clip_id": f"ucf-B{n:03d}", "file": f"data/raw/ucf_crime/UCF_Crimes/Videos/Burglary/Burglary{n:03d}_x264.mp4"}
                for n in (77, 46, 9)]
    app, shared = load_yaml("app.yaml"), None
    for r in rows:
        if (OUT / f"{r['clip_id']}.npz").exists():
            continue
        cam = {"id": r["clip_id"], "source": r["file"], "process_fps": 8.0, "realtime": False,
               "crop": None, "hold_last_s": 0.0, "rules": {"pose_recorder": {}}}
        node = Pipeline(app, [cam], {}, ROOT, fast=True, faces=False, mqtt=False, shared=shared)
        shared = shared or node
        bus = FrameBus(node.sources, drop_old=False).start()
        try:
            while not bus.done:
                node.process(bus.next_batch(timeout=1.0))
        finally:
            bus.stop()
            node.close()
        frames = SINK.pop(r["clip_id"], [])
        if frames:
            save(OUT / f"{r['clip_id']}.npz", frames)
        print(r["clip_id"], len(frames), flush=True)
