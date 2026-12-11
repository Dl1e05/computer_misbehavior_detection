"""M4: запись треков и скелетов один раз — дальше правило и модель падения проверяются на записи за секунды.

Конвейер тот же, что в scripts/eval_events.py (YOLO26n + ByteTrack + YOLO26n-pose, process_fps 8, без пропуска
кадров, удержание последнего кадра 5 с). Рядом с правилом fall (параметры cam-fall из cameras.yaml) работает
пишущее правило fall_trace: на каждом кадре сохраняет то же, что видит FallRule (время, треки, рамки, скелеты).
Поэтому simulate.py с теми же параметрами обязан дать те же события, что настоящий прогон (проверка — в sim).

    python training/fall/trace.py                  # весь dev падений (~374 ролика, MEVA dev 2.7 ч)
    python training/fall/trace.py --limit 4        # проверка

ТОЛЬКО dev: test (fall_test_v2) прогоняется один раз через eval_events.py (FALL_M4.md).
Выход: data/processed/fall/trace/<video_id>.npz — ts (кадры, с от начала), fi/tid/bbox/conf/kp (по трекам;
kp (17, 3), NaN если скелета нет), wh, ev (времена событий правила fall в этом прогоне). Готовые пропускаются.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_events import HOLD_S, load_yaml, rule_params, run_videos  # noqa: E402
from vision.eval.datasets import read_manifest  # noqa: E402
from vision.rules.base import Rule, RuleContext, register  # noqa: E402

OUT = ROOT / "data" / "processed" / "fall" / "trace"
STORE: dict[str, dict] = defaultdict(lambda: {"t0": None, "ts": [], "det": [], "wh": None})


@register("fall_trace")
class FallTraceRule(Rule):
    """Ничего не находит — только записывает вход правила падения."""
    incident_type = "fall_trace"
    requires = {"persons", "poses"}

    def update(self, ctx: RuleContext):
        s = STORE[ctx.camera_id]
        if s["t0"] is None:
            s["t0"], s["wh"] = ctx.ts, (ctx.frame_w, ctx.frame_h)
        fi = len(s["ts"])
        s["ts"].append((ctx.ts - s["t0"]).total_seconds())
        poses = ctx.poses or {}
        for t in ctx.tracks:
            kp = poses.get(t.track_id)
            s["det"].append((fi, t.track_id, tuple(t.bbox), float(t.conf),
                             np.full((17, 3), np.nan, np.float32) if kp is None else np.asarray(kp, np.float32)))
        return []


def save(video_id: str, events: list) -> None:
    s = STORE.pop(video_id)
    det = s["det"]
    np.savez_compressed(
        OUT / f"{video_id}.npz",
        ts=np.asarray(s["ts"], np.float64), wh=np.asarray(s["wh"] or (0, 0)),
        fi=np.asarray([d[0] for d in det], np.int32), tid=np.asarray([d[1] for d in det], np.int64),
        bbox=np.asarray([d[2] for d in det], np.float32).reshape(-1, 4),
        conf=np.asarray([d[3] for d in det], np.float32),
        kp=np.asarray([d[4] for d in det], np.float32).reshape(-1, 17, 3),
        ev=np.asarray([t for inc, et, t, _ in events if inc == "fall"], np.float64))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk", type=int, default=16)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv") if r.task == "fall" and r.split == "dev"]
    rows = [r for r in rows if not (OUT / f"{r.video_id}.npz").exists()]
    if a.limit:
        rows = rows[:a.limit]
    rules = {"fall": rule_params("fall", None, []), "fall_trace": {}}
    args = SimpleNamespace(fps=8.0, hold_s=HOLD_S["fall"], chunk=a.chunk)
    app = load_yaml("app.yaml")
    print(f"dev падений к записи: {len(rows)}; правило {rules['fall']}", flush=True)
    t0 = time.monotonic()
    for i in range(0, len(rows), a.chunk):
        part = rows[i:i + a.chunk]
        events, _, _ = run_videos(part, rules, args, app)
        for r in part:
            if r.video_id in STORE:
                save(r.video_id, events.get(r.video_id, []))
        print(f"  записано {min(i + a.chunk, len(rows))}/{len(rows)} ({time.monotonic() - t0:.0f} с)", flush=True)
    print("готово")


if __name__ == "__main__":
    main()
