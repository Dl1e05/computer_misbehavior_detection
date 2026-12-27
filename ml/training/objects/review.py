"""Проверка кандидатов глазами и precision детекторов на dev-кадрах.

    python training/objects/review.py sheets --out папка     # пронумерованные вырезки (рамка + окружение) -> listы
    python training/objects/review.py score                  # precision / recall всех data/processed/objects/pred/*.json

Кандидаты — объединение рамок всех моделей (conf >= 0.15, одинаковые места слиты), порядок случайный, чья рамка — не видно.
Ответы: data/annotations/objects_dev.csv (id, cls): что это на самом деле — bag/laptop/phone/monitor/keyboard/no, ? — не разобрать (не считаем).
Recall здесь — относительно вещей, найденных хоть одной моделью (вещь, которую не нашёл никто, не учтена).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from eval_recall import OUT, iou  # noqa: E402
from fetch_coco import NAMES  # noqa: E402

PRED, POOL, ANS = OUT / "pred", OUT / "pool.json", ROOT / "data/annotations/objects_dev.csv"
CELL, COLS, ROWS = 240, 8, 5
MAX_AREA = 0.3                                                 # как в ObjectDetector: рамка больше трети кадра — не вещь


def build_pool(limit: dict[int, int], only: str = "*") -> list[dict]:
    """Новые кандидаты дописываем в конец: старые номера и ответы не сдвигаются."""
    pool = json.loads(POOL.read_text(encoding="utf-8")) if POOL.exists() else []
    old = len(pool)
    fresh = []
    for f in sorted(PRED.glob(f"{only}.json")):
        for image, boxes in json.loads(f.read_text(encoding="utf-8")).items():
            for b in boxes:
                if b[4] >= 0.15:
                    fresh.append({"image": image, "box": b[:4], "cls": b[5], "conf": b[4]})
    fresh.sort(key=lambda r: -r["conf"])
    by: dict[str, list] = {}
    for r in pool:
        by.setdefault(r["image"], []).append(r)
    uniq = []
    for r in fresh:
        have = by.setdefault(r["image"], [])
        if have and iou(np.array([r["box"]]), np.array([x["box"] for x in have])).max() >= 0.5:
            continue
        have.append(r)
        uniq.append(r)
    random.Random(old).shuffle(uniq)
    for r in uniq:
        group = (r["image"].split("/")[0], r["cls"])
        if sum((x["image"].split("/")[0], x["cls"]) == group for x in pool) < limit.get(r["cls"], 150):
            pool.append(r)
    for i, r in enumerate(pool):
        r["id"] = i
    POOL.write_text(json.dumps(pool), encoding="utf-8")
    print(f"кандидатов {len(pool)}, новых {len(pool) - old}")
    return pool[old:]


def sample(only: str, n: int) -> list[dict]:
    """Случайные непроверенные рамки одной модели, до n на класс и вид съёмки: чтобы её precision не считался только по
    местам, где её рамка совпала с рамкой другой модели."""
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    with ANS.open(encoding="utf-8") as fh:
        done = {int(r["id"]) for r in csv.DictReader(fh)}
    by: dict[str, list] = {}
    for r in pool:
        by.setdefault(r["image"], []).append(r)
    groups: dict[tuple, list] = {}
    for image, boxes in json.loads((PRED / f"{only}.json").read_text(encoding="utf-8")).items():
        for b in boxes:
            if b[4] < 0.15:
                continue
            have = by.get(image, [])
            ov = iou(np.array([b[:4]]), np.array([x["box"] for x in have]))[0] if have else np.zeros(1)
            known = have[int(ov.argmax())] if ov.max() >= 0.5 else None
            if known is None or known["id"] not in done:
                groups.setdefault((image.split("/")[0], b[5]), []).append(known or {"image": image, "box": b[:4], "cls": b[5], "conf": b[4]})
    out = []
    for key in sorted(groups):
        out += random.Random(1).sample(groups[key], min(n, len(groups[key])))
        print(key[0], NAMES[key[1]], "непроверенных", len(groups[key]))
    for r in out:
        if "id" not in r:
            r["id"] = len(pool)
            pool.append(r)
    POOL.write_text(json.dumps(pool), encoding="utf-8")
    return list({r["id"]: r for r in out}.values())


def sheets(out: Path, only: str = "*", n: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    new = sample(only, n) if n else build_pool({0: 300}, only)
    per = COLS * ROWS
    for k in range(0, len(new), per):
        cells = []
        for r in new[k:k + per]:
            im = cv2.imread(str(OUT / r["image"]))
            x1, y1, x2, y2 = r["box"]
            half = max(x2 - x1, y2 - y1) * 1.3 + 12
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            big = cv2.copyMakeBorder(im, 800, 800, 800, 800, cv2.BORDER_CONSTANT)
            a, b = int(cx - half) + 800, int(cy - half) + 800
            c = cv2.resize(big[b:b + int(2 * half), a:a + int(2 * half)], (CELL, CELL), interpolation=cv2.INTER_CUBIC)
            z = CELL / (2 * half)
            p = [int((v - o + half) * z) for v, o in ((x1, cx), (y1, cy), (x2, cx), (y2, cy))]
            cv2.rectangle(c, (p[0], p[1]), (p[2], p[3]), (0, 0, 255), 1)
            cv2.rectangle(c, (0, 0), (110, 18), (0, 0, 0), -1)
            cv2.putText(c, f"{r['id']} {NAMES[r['cls']]}", (2, 14), 0, 0.45, (0, 255, 255), 1)
            cells.append(c)
        cells += [np.zeros((CELL, CELL, 3), np.uint8)] * (-len(cells) % COLS)
        cv2.imwrite(str(out / f"{'sample' if n else 'sheet'}_{k // per:02d}_{new[k]['id']:04d}.jpg"),
                    np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)]))


def score(only: str = "*", thresholds=(0.15, 0.20, 0.25, 0.35, 0.5)) -> None:
    pool = {r["id"]: r for r in json.loads(POOL.read_text(encoding="utf-8"))}
    with ANS.open(encoding="utf-8") as fh:
        ans = {int(r["id"]): r["cls"] for r in csv.DictReader(fh)}
    by: dict[str, list] = {}
    for i, c in ans.items():
        by.setdefault(pool[i]["image"], []).append((pool[i]["box"], c))
    size = {image: float(np.prod(cv2.imread(str(OUT / image)).shape[:2])) for image in by}
    for f in sorted(PRED.glob(f"{only}.json")):
        pred = {image: [b for b in v if (b[2] - b[0]) * (b[3] - b[1]) <= MAX_AREA * size[image]]
                for image, v in json.loads(f.read_text(encoding="utf-8")).items() if image in size}
        for where in ("", "meva", "cctv"):
            for t in thresholds:
                line = []
                for c, name in enumerate(NAMES):
                    tp = fp = real = 0
                    for image, known in by.items():
                        if not image.startswith(where):
                            continue
                        known = [k for k in known if k[1] != "?"]
                        if not known:
                            continue
                        P = [b for b in pred.get(image, []) if b[4] >= t]
                        kb = np.array([k[0] for k in known])
                        ov = iou(np.array([b[:4] for b in P]), kb) if P else np.zeros((0, len(known)))
                        for j, b in enumerate(P):
                            if b[5] == c and ov[j].max() >= 0.5:       # место проверено глазами
                                good = known[int(ov[j].argmax())][1] == name
                                tp, fp = tp + good, fp + (not good)
                        real += sum(k[1] == name for k in known)
                    if real >= 5 or tp + fp >= 5:
                        line.append(f"{name} P {tp / max(tp + fp, 1):.2f} R {tp / max(real, 1):.2f} ({real})")
                print(f"{f.stem:22s} {where or 'все'} conf {t}: " + "; ".join(line))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sheets", "score"])
    ap.add_argument("--out", type=Path, default=OUT / "sheets")
    ap.add_argument("--only", default="*", help="маска файлов pred, из которых брать новых кандидатов")
    ap.add_argument("--sample", type=int, default=0, help="случайные непроверенные рамки модели --only, столько на класс")
    args = ap.parse_args()
    sheets(args.out, args.only, args.sample) if args.what == "sheets" else score(args.only)


if __name__ == "__main__":
    main()
