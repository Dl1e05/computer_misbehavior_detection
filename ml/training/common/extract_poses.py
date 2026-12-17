"""Скелеты и треки людей из роликов — тем же конвейером, что в работе (детектор + ByteTrack + pose, 8 кадр/с).

Правило-«записыватель» подключается к Pipeline вместо fight и сохраняет ровно то, что правило fight видит
на каждом кадре (ctx.tracks и ctx.poses). Поэтому обучение и работа не расходятся.

    python training/common/extract_poses.py --task fight --split dev        # RWF-2000 dev: 1 600 роликов, ~15 мин
    python training/common/extract_poses.py --meva-mine                     # MEVA «mine» (72 × 5 мин): негативы M3 v2
    python training/common/extract_poses.py --extra                         # Bus Violence + AIRTLab (M3 v6, только train)

Выход: data/processed/<task>/poses/<video_id>.npz:
  t (кадры, с от начала), wh (ширина, высота),
  fi, tid, box (N, 4), conf, kpt (N, 17, 3), has_kpt — по одному на трек на кадре.
Уже извлечённые ролики пропускаются (--force — заново).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vision.eval.datasets import read_manifest  # noqa: E402
from vision.rules.base import Rule, register  # noqa: E402

SINK: dict[str, list] = {}


@register("pose_recorder")
class PoseRecorder(Rule):
    """Не правило: только записывает треки и скелеты кадра."""
    incident_type = "pose_recorder"
    requires = {"persons", "poses"}

    def update(self, ctx):
        SINK.setdefault(self.camera_id, []).append(
            (ctx.ts, ctx.frame_w, ctx.frame_h, [(t.track_id, t.bbox, t.conf) for t in ctx.tracks],
             dict(ctx.poses or {})))
        return []

    def reset(self) -> None:
        pass


def save(path: Path, frames: list) -> None:
    t0 = frames[0][0]
    t = np.array([(f[0] - t0).total_seconds() for f in frames], np.float32)
    fi, tid, box, conf, kpt, has = [], [], [], [], [], []
    for i, (_, _, _, tracks, poses) in enumerate(frames):
        for track_id, bbox, c in tracks:
            fi.append(i)
            tid.append(track_id)
            box.append(bbox)
            conf.append(c)
            k = poses.get(track_id)
            has.append(k is not None)
            kpt.append(np.asarray(k, np.float32) if k is not None else np.zeros((17, 3), np.float32))
    np.savez_compressed(path, t=t, wh=np.array(frames[0][1:3], np.int32),
                        fi=np.array(fi, np.int32), tid=np.array(tid, np.int32),
                        box=np.array(box, np.float32).reshape(-1, 4), conf=np.array(conf, np.float32),
                        kpt=np.array(kpt, np.float32).reshape(-1, 17, 3), has_kpt=np.array(has, bool))


def meva_mine_rows() -> list:
    """Роль mine: помещения, которых нет ни в dev, ни в test (scripts/fetch_meva.py, группы по залам)."""
    import csv
    from types import SimpleNamespace

    sel = ROOT / "data" / "raw" / "meva" / "selection.csv"
    return [SimpleNamespace(video_id=f"mevamine-{s['name'].lower()}", file=s["file"], crop="")
            for s in csv.DictReader(sel.open(encoding="utf-8"))
            if s["role"] == "mine" and (ROOT / s["file"]).exists()]


def extra_rows() -> list:
    """M3 v6: дополнительные ролики только для обучения (scripts/prepare_fight_extra.py -> data/raw/fight_extra.csv)."""
    import csv
    from types import SimpleNamespace

    path = ROOT / "data" / "raw" / "fight_extra.csv"
    return [SimpleNamespace(**r, crop="") for r in csv.DictReader(path.open(encoding="utf-8"))
            if (ROOT / r["file"]).exists()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="fight")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--videos", help="только эти video_id (файл списка)")
    ap.add_argument("--fps", type=float, default=8.0, help="process_fps — как в работе")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--meva-mine", action="store_true",
                    help="записи MEVA с ролью mine (не dev/test) из data/raw/meva/selection.csv -> mevamine-<имя>")
    ap.add_argument("--extra", action="store_true", help="ролики data/raw/fight_extra.csv (Bus Violence, AIRTLab)")
    args = ap.parse_args()

    from eval_events import load_yaml  # noqa: E402
    from vision.runtime.bus import FrameBus  # noqa: E402
    from vision.runtime.pipeline import Pipeline  # noqa: E402

    out_dir = ROOT / "data" / "processed" / args.task / "poses"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.meva_mine:
        rows = meva_mine_rows()
    elif args.extra:
        rows = extra_rows()
    else:
        rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv")
                if r.task == args.task and r.split == args.split]
    if args.videos:
        keep = set((ROOT / args.videos).read_text(encoding="utf-8").split())
        rows = [r for r in rows if r.video_id in keep]
    todo = [r for r in rows if args.force or not (out_dir / f"{r.video_id}.npz").exists()]
    print(f"{args.task}/{args.split}: {len(rows)} роликов, извлекать {len(todo)}", flush=True)
    app = load_yaml("app.yaml")
    shared = None
    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        cams = [{"id": r.video_id, "source": r.file, "process_fps": args.fps, "realtime": False,
                 "crop": [float(x) for x in r.crop.split(",")] if r.crop else None,
                 "hold_last_s": 0.0, "rules": {"pose_recorder": {}}} for r in chunk]
        node = Pipeline(app, cams, {}, ROOT, fast=True, faces=False, mqtt=False, shared=shared)
        shared = shared or node
        bus = FrameBus(node.sources, drop_old=False).start()
        try:
            while not bus.done:
                node.process(bus.next_batch(timeout=1.0))
        finally:
            bus.stop()
            node.close()
        for r in chunk:
            frames = SINK.pop(r.video_id, [])
            if frames:
                save(out_dir / f"{r.video_id}.npz", frames)
        print(f"  {min(i + args.chunk, len(todo))}/{len(todo)}", flush=True)
    print(f"-> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
