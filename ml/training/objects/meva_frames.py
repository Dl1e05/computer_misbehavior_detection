"""Кадры MEVA с размеченными сумками в исходном разрешении — напрямую из S3, ролики целиком не качаем.

    python training/objects/meva_frames.py            # повтор докачивает недостающее

Из каждой вещи — до 3 моментов (25/50/75% разметки); момент ближе 2 с к уже взятому не дублируем.
Деление по помещениям, записано до замеров: dev — зал ожидания G331, test — холл и коридор школы G421/G423.
Выход: data/processed/objects/meva/{train,dev,test}/<clip>_<кадр>.jpg и meva_frames.csv (рамки этих кадров).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_meva import BUCKET, catalog  # noqa: E402

OUT = ROOT / "data/processed/objects"
SPLIT = {"G331": "dev", "G421": "test", "G423": "test"}


def wanted(boxes: list[dict]) -> dict[int, list[dict]]:
    tracks, frames = defaultdict(list), defaultdict(list)
    for b in boxes:
        tracks[b["obj"]].append(int(b["frame"]))
        frames[int(b["frame"])].append(b)
    take: list[int] = []
    for fr in tracks.values():
        fr.sort()
        for q in (0.25, 0.5, 0.75):
            f = fr[int(q * (len(fr) - 1))]
            if all(abs(f - t) >= 60 for t in take):
                take.append(f)
    return {f: frames[f] for f in sorted(take)}


def grab(clip: str, key: str, boxes: list[dict]) -> list[dict]:
    split = SPLIT.get(boxes[0]["camera"], "train")
    folder, cap, rows = OUT / "meva" / split, None, []
    for f, bs in wanted(boxes).items():
        path = folder / f"{clip}_{f}.jpg"
        if not path.exists():
            if cap is None:
                cap = cv2.VideoCapture(BUCKET + key, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            if not ok:
                print(f"  нет кадра {clip} {f}", flush=True)
                continue
            cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 94])
        rows += [{"image": f"{split}/{path.name}", "camera": b["camera"], "split": split, "obj": b["obj"], "cls": b["cls"],
                  **{k: b[k] for k in ("x1", "y1", "x2", "y2")}} for b in bs]
    print(f"{split} {clip}: {len({r['image'] for r in rows})}", flush=True)
    return rows


def main() -> None:
    cv2.setNumThreads(1)
    for s in ("train", "dev", "test"):
        (OUT / "meva" / s).mkdir(parents=True, exist_ok=True)
    keys = {(r["date"], r["start"], r["cam"]): r["key"] for r in catalog()}
    by = defaultdict(list)
    for b in csv.DictReader((OUT / "meva_boxes.csv").open(encoding="utf-8")):
        by[b["clip"]].append(b)
    jobs = []
    for clip, boxes in by.items():
        p = clip.split(".")
        key = keys.get((p[0], p[1], boxes[0]["camera"]))
        if key is None:
            print(f"  нет в каталоге: {clip}")
            continue
        jobs.append((clip, key, boxes))
    with ThreadPoolExecutor(4) as ex:
        rows = [r for part in ex.map(lambda j: grab(*j), jobs) for r in part]
    with (OUT / "meva_frames.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"ГОТОВО: кадров {len({r['image'] for r in rows})}, рамок {len(rows)}")


if __name__ == "__main__":
    main()
