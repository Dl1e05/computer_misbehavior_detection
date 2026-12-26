"""Что детектор видит в вашем кабинете: шаг 1 съёмки (docs/shooting_theft_vandalism.md). Видеокарта не нужна.

    python training/objects/check_room.py                    # ролики из data/own/things -> папка data/own/things/result
    python training/objects/check_room.py --dir папка

Ролики — без людей, по ~30 с. Рядом можно положить things.csv — сколько вещей каждого вида лежит в кадре:
    file,bag,laptop,phone,mouse,monitor,keyboard
    A_301_1.mp4,4,2,3,1,1,1
Нет таблицы — скрипт создаст пустую заготовку и покажет только найденное.

Вещь «видна», если рамка стоит на одном месте не меньше чем в половине кадров. Для каждого ролика — картинка с рамками.
Число «найдено N из M» считает штуки, а не места: лишняя рамка может закрыть пропуск, поэтому картинки надо просмотреть.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vision.inference.detector import boxes_to_array  # noqa: E402
from vision.inference.objects import NAMES, OURS, keep_plausible, merge_same_place  # noqa: E402

KINDS = {**NAMES, 5: "mouse"}                                  # мышь в работе пока не ищем: здесь её и меряем
CLASSES = {**OURS, "mouse": 5}
COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 200, 0)]
VIDEO = {".mp4", ".mov", ".avi", ".mkv"}


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def steady(frames: list[np.ndarray], share: float = 0.5) -> list[dict]:
    """Рамки кадров -> вещи: одно место и вид, видно хотя бы в share кадров."""
    things: list[dict] = []
    for i, boxes in enumerate(frames):
        for b in sorted(boxes.tolist(), key=lambda b: -b[4]):
            same = [t for t in things if t["cls"] == int(b[5]) and i not in t["at"] and iou(t["box"], b) >= 0.5]
            if same:
                t = max(same, key=lambda t: iou(t["box"], b))
                t["at"].add(i)
                t["conf"].append(b[4])
            else:
                things.append({"cls": int(b[5]), "box": b[:4], "at": {i}, "conf": [b[4]]})
    out = [{"cls": t["cls"], "box": t["box"], "share": len(t["at"]) / len(frames), "conf": float(np.mean(t["conf"]))} for t in things]
    return [t for t in out if t["share"] >= share]


def read(path: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in np.linspace(0.05, 0.95, n) * max(total - 1, 0):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, im = cap.read()
        if ok:
            out.append(im)
    return out


def draw(im: np.ndarray, things: list[dict]) -> np.ndarray:
    im, k = im.copy(), im.shape[1] / 1280
    for t in things:
        x1, y1, x2, y2 = (int(v) for v in t["box"])
        c = COLORS[t["cls"]]
        cv2.rectangle(im, (x1, y1), (x2, y2), c, max(2, round(2 * k)))
        cv2.putText(im, f"{KINDS[t['cls']]} {t['conf']:.2f}", (x1, max(15, y1 - 5)), 0, 0.6 * k, c, max(1, round(2 * k)))
    return im


def expected(folder: Path, files: list[Path]) -> dict[str, dict[str, int]]:
    path, cols = folder / "things.csv", list(KINDS.values())
    if not path.exists():
        with path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([["file", *cols]] + [[p.name] + [""] * len(cols) for p in files])
        print(f"создана заготовка {path}: впишите, сколько чего лежит, и запустите ещё раз\n")
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        head = f.readline()
        f.seek(0)
        rows = list(csv.DictReader(f, delimiter=";" if ";" in head else ","))      # Excel пишет через «;»
    return {r["file"].strip(): {c: int(r[c]) for c in cols if (r.get(c) or "").strip()} for r in rows if r.get("file")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "data/own/things")
    ap.add_argument("--frames", type=int, default=6, help="кадров с ролика (~1–2 с на кадр)")
    a = ap.parse_args()
    files = sorted(p for p in a.dir.glob("*") if p.suffix.lower() in VIDEO) if a.dir.is_dir() else []
    if not files:
        raise SystemExit(f"нет роликов в {a.dir}")
    want = expected(a.dir, files)
    cfg = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))["objects"]
    ids = {n: i for i, n in KINDS.items()}
    limit = {ids[n]: float(v) for n, v in cfg["min_conf"].items()} | {ids["mouse"]: 0.15}
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(6)
    model = YOLO(str(ROOT / cfg["weights"]))
    cmap = {i: CLASSES[n] for i, n in model.names.items() if n in CLASSES}
    res = a.dir / "result"
    res.mkdir(exist_ok=True)
    total = {n: [0, 0] for n in ids}
    for p in files:
        shots, frames = read(p, a.frames), []
        for im in shots:
            b = boxes_to_array(model.predict(im, imgsz=cfg["imgsz"], conf=cfg["conf"], classes=sorted(cmap), device="cpu", verbose=False)[0].boxes)
            b[:, 5] = [cmap[int(c)] for c in b[:, 5]]
            frames.append(merge_same_place(keep_plausible(b, im.shape[:2], limit, cfg["max_area"])))
        if not frames:
            print(f"{p.name}: не читается")
            continue
        things = steady(frames)
        cv2.imwrite(str(res / f"{p.stem}.jpg"), draw(shots[-1], things))
        parts = []
        for n, c in ids.items():
            got, need = sum(t["cls"] == c for t in things), want.get(p.name, {}).get(n)
            if need is not None:
                total[n][0] += min(got, need)
                total[n][1] += need
                parts.append(f"{n} {got} из {need}")
            elif got:
                parts.append(f"{n} {got}")
        print(f"{p.name}: {', '.join(parts) or 'ничего не найдено'}", flush=True)
    if any(m for _, m in total.values()):
        print("\nвсего: " + ", ".join(f"{n} {g} из {m} ({g / m:.0%})" for n, (g, m) in total.items() if m))
    print(f"картинки: {res}")


if __name__ == "__main__":
    main()
