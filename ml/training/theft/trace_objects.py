"""Рамки людей и предметов по роликам -> кэш, чтобы правила настраивать без видеокарты (OBJECTS_V1.md).

    python training/theft/trace_objects.py --sets theft_dev,yt_dev,meva_dev --weights runs/objects/obj_s_v1/weights/best.pt --imgsz 960 --tag s_v1

Люди — рабочий yolo26n (640, 8 кадр/с), предметы — свой детектор object_hz раз в секунду. Кэш:
data/processed/objects/trace/<tag>/<ролик>.npz. Готовые ролики пропускаются — можно прервать и продолжить.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/objects")]
from gpu import gpu  # noqa: E402

TRACE = ROOT / "data/processed/objects/trace"
FPS = 8


def clips(name: str) -> list[Path]:
    if name == "meva_dev":
        return sorted((ROOT / "data/raw/meva/dev").glob("*.mp4"))
    if name == "meva_test":                                  # те же камеры, что у test детектора
        return sorted(p for p in (ROOT / "data/raw/meva/test").glob("*.mp4") if p.stem.endswith(("G421", "G423")))
    if name in ("theft_dev", "theft_test"):                  # по камере: G331 — dev, G421 — test детектора
        return sorted((ROOT / "data/raw/meva/theft").glob("*G331*" if name == "theft_dev" else "*G421*"))
    if name in ("yt_dev", "yt_test"):
        with (ROOT / "data/annotations/yt_segments.csv").open(encoding="utf-8") as fh:
            return [ROOT / f"data/raw/youtube/{r['clip_id']}.mp4" for r in csv.DictReader(fh)
                    if r["type"] == "theft" and r["split"] == name[3:]]
    if name in ("synth_dev", "synth_test"):
        return sorted((ROOT / f"data/processed/objects/synth/{name[6:]}").glob("*.mp4"))
    raise SystemExit(f"нет набора {name}")


def frames(path: Path):
    """(секунда, кадр) FPS раз в секунду."""
    cap = cv2.VideoCapture(str(path))
    src, n, due = cap.get(cv2.CAP_PROP_FPS) or FPS, 0, 0.0
    while cap.grab():
        t = n / src
        n += 1
        if t + 1e-6 < due:
            continue
        due += 1 / FPS
        ok, im = cap.retrieve()
        if ok:
            yield t, im


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--hz", type=int, default=4)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    from vision.inference.detector import BatchDetector
    from vision.inference.objects import ObjectDetector
    out = TRACE / args.tag
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for s in args.sets.split(",") for p in clips(s) if not (out / f"{p.stem}.npz").exists()]
    with gpu(f"рамки предметов по роликам ({args.sets})", f"~{len(todo)} роликов"):
        app = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))
        people = BatchDetector(**{**app["detector"], "weights": str(ROOT / app["detector"]["weights"])})
        things = ObjectDetector(str(ROOT / args.weights), args.imgsz)
        if not things.available:
            raise SystemExit(things.reason)
        step = FPS // args.hz
        for p in todo:
            ts, P, O, buf = [], [], [], []

            def flush():
                if buf:
                    P.extend(people(buf))
                    O.extend(things(buf[::step]))
                    buf.clear()
            for t, im in frames(p):
                ts.append(t)
                buf.append(im)
                if len(buf) == 16:
                    flush()
            flush()
            pack = lambda L: (np.concatenate(L) if L else np.zeros((0, 6), np.float32), np.array([len(x) for x in L]))  # noqa: E731
            pb, pn = pack(P)
            ob, on = pack(O)
            np.savez_compressed(out / f"{p.stem}.npz", ts=np.array(ts), pb=pb, pn=pn, ob=ob, on=on, step=step)
            print(f"{p.stem}: кадров {len(ts)}, рамок людей {len(pb)}, предметов {len(ob)}", flush=True)
    print("ГОТОВО")


if __name__ == "__main__":
    main()
