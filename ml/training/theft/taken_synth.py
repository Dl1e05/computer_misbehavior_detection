"""«Вещь унесли» на настоящих записях: вещь стёрта из кадра, пока её заслоняет человек (OBJECTS_V1.md).

    python training/theft/taken_synth.py --tag s_v1 --sets meva_dev          # найти случаи и сделать ролики
    python training/theft/trace_objects.py --sets synth_dev ... ; python training/theft/replay.py --sets synth_dev ...

Настоящих краж с высокой камеры всего 5, а проверить надо и то, что правило вообще срабатывает. Берём из кэша рамок вещь,
которая стоит >= 40 с, и первый момент после этого, когда её хотя бы 0.5 с заслоняет человек; с конца заслонения на её
месте — дорисованный фон (cv2.inpaint). Люди, свет, шум и ошибки детектора при этом настоящие.
Выход: data/processed/objects/synth/<dev|test>/*.mp4 и truth.json (момент, рамка, класс). Порча нарисована — это
проверка правила, а не доказательство, что настоящие кражи найдутся.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]
from trace_objects import FPS, TRACE, clips, frames  # noqa: E402
import vision.rules  # noqa: E402,F401
from vision.analytics.objects import _iou, _overlap  # noqa: E402

OUT = ROOT / "data/processed/objects/synth"
STAND_S, BEFORE_S, AFTER_S = 40, 75, 30


def stands(P: list, O: list, step: int, conf: float = 0.3) -> list[dict]:
    """Вещи, которые стоят на одном месте: рамки разных кадров с IoU >= 0.6 — одна вещь."""
    items: list[dict] = []
    for k, boxes in enumerate(O):
        i = k * step
        for b in boxes[boxes[:, 4] >= conf]:
            it = next((x for x in items if x["cls"] == int(b[5]) and _iou(x["box"], b[:4]) >= 0.6), None)
            if it is None:
                items.append({"cls": int(b[5]), "box": b[:4].copy(), "seen": [i]})
            else:
                it["seen"].append(i)
                it["box"] = 0.95 * it["box"] + 0.05 * b[:4]
    good = []
    for it in items:
        seen = np.array(it["seen"])
        if len(seen) * step / FPS < 0.5 * STAND_S:
            continue
        first = seen[0]
        hidden = np.array([any(_overlap(it["box"], p) for p in P[i]) for i in range(len(P))])
        for i in range(first + STAND_S * FPS, len(P) - AFTER_S * FPS):
            was = hidden[i - FPS // 2:i].all() and not hidden[i]            # человек только что отошёл
            if was and ((seen > i - 20 * FPS) & (seen < i)).sum() >= 5 and (seen > i).sum() >= 10:
                good.append({**it, "frame": int(i)})
                break
    return good


def make(path: Path, it: dict, dst: Path) -> dict:
    start = max(0, it["frame"] - BEFORE_S * FPS)
    end, writer, mask = it["frame"] + AFTER_S * FPS, None, None
    for i, (_, im) in enumerate(frames(path)):
        if i < start:
            continue
        if i >= end:
            break
        h, w = im.shape[:2]
        if writer is None:
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
            x1, y1, x2, y2 = it["box"]
            px, py = 0.08 * (x2 - x1) + 2, 0.08 * (y2 - y1) + 2
            mask = np.zeros((h, w), np.uint8)
            mask[int(max(0, y1 - py)):int(y2 + py), int(max(0, x1 - px)):int(x2 + px)] = 255
        if i == it["frame"]:                                                # фон берём один раз, дальше он постоянный
            clean = cv2.GaussianBlur(cv2.inpaint(im, mask, 5, cv2.INPAINT_TELEA), (5, 5), 0)
        if i >= it["frame"]:
            im = np.where(mask[..., None] > 0, clean, im)
        writer.write(im)
    writer.release()
    return {"t": (it["frame"] - start) / FPS, "box": [float(v / s) for v, s in zip(it["box"], (w, h, w, h))], "cls": it["cls"]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", default="meva_dev")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--per-clip", type=int, default=3)
    args = ap.parse_args()
    out = OUT / args.split
    out.mkdir(parents=True, exist_ok=True)
    truth = {}
    for p in [p for s in args.sets.split(",") for p in clips(s)]:
        z = np.load(TRACE / args.tag / f"{p.stem}.npz")
        split = lambda b, n: np.split(b, np.cumsum(n)[:-1])  # noqa: E731
        found = stands(split(z["pb"], z["pn"]), split(z["ob"], z["on"]), int(z["step"]))
        found.sort(key=lambda it: -len(it["seen"]))
        for k, it in enumerate(found[:args.per_clip]):
            name = f"{p.stem}_{k}"
            truth[name] = make(p, it, out / f"{name}.mp4")
            print(name, truth[name], flush=True)
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"случаев {len(truth)}")


if __name__ == "__main__":
    main()
