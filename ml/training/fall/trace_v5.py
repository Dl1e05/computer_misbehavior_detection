"""FALL_V5: запись треков с поиском пропавшего (rules/fall_track.py) и уменьшенных кадров — один раз на ролик.

Конвейер тот же, что в работе (Pipeline, 8 кадр/с, удержание последнего кадра 5 с). Из одной записи считаются
обе базы: старые треки (raw_tid >= 0) и восстановленные (tid), поэтому варианты сравниваются на одном и том же.

    python training/fall/trace_v5.py --role dev --source le2i,gmdcsa24,urfall
    python training/fall/trace_v5.py --role dev --source meva --no-frames

role=test не записывается: test идёт один раз настоящим прогоном.
Выход: data/processed/fall/trace_v5/<id>.npz и frames_v5/<id>.npz (JPEG, ширина 640). Готовые пропускаются.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "training/fall"):
    sys.path.insert(0, str(ROOT / p))

from eval_events import load_yaml, run_videos  # noqa: E402
from videos_v5 import Row, read  # noqa: E402
from vision.rules.base import Rule, RuleContext, register  # noqa: E402
from vision.rules.fall_track import LyingFinder, TrackRepair  # noqa: E402

TRACE = ROOT / "data/processed/fall/trace_v5"
FRAMES = ROOT / "data/processed/fall/frames_v5"
STORE: dict[str, dict] = {}


@register("fall_trace_v5")
class TraceV5(Rule):
    incident_type = "fall_trace_v5"
    requires = {"persons", "poses"}

    def __init__(self, camera_id, params):
        super().__init__(camera_id, params)
        self.repair = TrackRepair(LyingFinder())
        self.s = STORE[camera_id] = {"t0": None, "ts": [], "det": [], "wh": (0, 0), "jpg": [], "rep": self.repair}

    def update(self, ctx: RuleContext):
        s = self.s
        if s["t0"] is None:
            s["t0"], s["wh"] = ctx.ts, (ctx.frame_w, ctx.frame_h)
        now = (ctx.ts - s["t0"]).total_seconds()
        fi = len(s["ts"])
        s["ts"].append(now)
        raw = {id(t.bbox): t.track_id for t in ctx.tracks}
        for t, kp, found in self.repair.update(now, ctx.tracks, ctx.poses or {}, ctx.image):
            s["det"].append((fi, t.track_id, -1 if found else raw.get(id(t.bbox), t.track_id), tuple(t.bbox),
                             float(t.conf), np.full((17, 3), np.nan, np.float32) if kp is None else kp))
        if self.params.get("frames"):
            h, w = ctx.image.shape[:2]
            im = cv2.resize(ctx.image, (640, round(h * 640 / w)), interpolation=cv2.INTER_AREA) if w > 640 else ctx.image
            s["jpg"].append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
        return []


def read_list(path: str) -> list[Row]:
    return [Row(**{**r, "duration_s": float(r["duration_s"]), "fps": float(r["fps"])})
            for r in csv.DictReader((ROOT / path).open(encoding="utf-8"))]


def save(vid: str) -> int:
    s = STORE.pop(vid)
    d = s["det"]
    if s["jpg"]:
        off = np.cumsum([0] + [len(j) for j in s["jpg"]])
        np.savez(FRAMES / f"{vid}.npz", data=np.concatenate(s["jpg"]).ravel(), off=off)
    np.savez_compressed(
        TRACE / f"{vid}.npz", ts=np.asarray(s["ts"], np.float64), wh=np.asarray(s["wh"]),
        fi=np.asarray([x[0] for x in d], np.int32), tid=np.asarray([x[1] for x in d], np.int64),
        raw_tid=np.asarray([x[2] for x in d], np.int64), bbox=np.asarray([x[3] for x in d], np.float32).reshape(-1, 4),
        conf=np.asarray([x[4] for x in d], np.float32), kp=np.asarray([x[5] for x in d], np.float32).reshape(-1, 17, 3),
        calls=s["rep"].calls)
    return s["rep"].calls


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--role", required=True, choices=["dev", "train", "fp_check"])
    p.add_argument("--list", default="", help="свой список роликов вместо fall_v5_videos.csv (те же колонки)")
    p.add_argument("--source", default="")
    p.add_argument("--cls", default="", help="классы HARE через запятую")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk", type=int, default=4, help="роликов сразу: оперативной памяти мало")
    p.add_argument("--no-frames", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    TRACE.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    src, cls = [x for x in a.source.split(",") if x], [x for x in a.cls.split(",") if x]
    rows = [r for r in (read_list(a.list) if a.list else read()) if r.role == a.role and (not src or r.source in src) and (not cls or r.cls in cls)]
    rows = [r for r in rows if not (TRACE / f"{r.video_id}.npz").exists()]
    rows.sort(key=lambda r: r.duration_s)                   # похожие длины вместе — пачка не ждёт один длинный
    rows = rows[:a.limit] if a.limit else rows
    args, app = SimpleNamespace(fps=8.0, hold_s=5.0, chunk=a.chunk), load_yaml("app.yaml")
    total, t0, calls = sum(r.duration_s + 5 for r in rows), time.monotonic(), 0
    done = 0.0
    print(f"к записи: {len(rows)} роликов, {total / 3600:.2f} ч", flush=True)
    for i in range(0, len(rows), a.chunk):
        part = rows[i:i + a.chunk]
        run_videos(part, {"fall_trace_v5": {"frames": not a.no_frames}}, args, app)
        calls += sum(save(r.video_id) for r in part if r.video_id in STORE)
        done += sum(r.duration_s + 5 for r in part)
        if (i // a.chunk) % 10 == 0 or i + a.chunk >= len(rows):
            el = time.monotonic() - t0
            print(f"ход: {min(i + a.chunk, len(rows))}/{len(rows)}, {el / 60:.1f} мин, осталось ~{el / done * (total - done) / 60:.0f} мин; "
                  f"поисков {calls} на {done / 3600:.2f} ч видео", flush=True)
    print("ГОТОВО", flush=True)


if __name__ == "__main__":
    main()
