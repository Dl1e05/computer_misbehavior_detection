"""Рамки разных детекторов на кадрах без полной разметки -> общий список кандидатов для проверки глазами.

    python training/objects/pool.py --weights weights/yolo26n.pt:640,weights/yolo26x.pt:tiles 

Кадры: 60 из MEVA dev (G331) и кадры с камер из cctv_frames.py. Ответы — data/annotations/objects_dev.csv
(image, n, cls или no): по ним precision у любой модели считает eval_pool.py. Глаз видит рамки без имени модели.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from build_set import COCO2OURS  # noqa: E402
from eval_recall import OUT, iou, predict  # noqa: E402
from fetch_coco import NAMES  # noqa: E402
from gpu import gpu  # noqa: E402

PRED = OUT / "pred"


def images() -> list[str]:
    meva = sorted(p.relative_to(OUT).as_posix() for p in (OUT / "meva/dev").glob("*.jpg"))
    return random.Random(0).sample(meva, 60) + sorted(p.relative_to(OUT).as_posix() for p in (OUT / "cctv").glob("*.jpg"))


def run_models(specs: str) -> None:
    from ultralytics import YOLO
    PRED.mkdir(exist_ok=True)
    with gpu("рамки предметов на dev-кадрах", "10 мин"):
        for spec in specs.split(","):
            w, mode = spec.rsplit(":", 1)
            model = YOLO(str(ROOT / w))
            own = list(model.names.values()) == NAMES
            cls = list(range(5)) if own else list(COCO2OURS)
            out = {}
            for f in images():
                b = predict(model, cv2.imread(str(OUT / f)), mode, cls, 0.10)
                out[f] = [[*map(float, r[:5]), int(r[5]) if own else COCO2OURS[int(r[5])]] for r in b]
            (PRED / f"{Path(w).stem if Path(w).stem != 'best' else Path(w).parents[1].name}_{mode}.json").write_text(json.dumps(out), encoding="utf-8")
            print(spec, {NAMES[c]: sum(r[5] == c and r[4] >= 0.25 for v in out.values() for r in v) for c in range(5)}, flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    run_models(ap.parse_args().weights)


if __name__ == "__main__":
    main()
