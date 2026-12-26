"""v8: один прогон моделей по роликам -> рамки, люди и вырезки на диск. Дальше фильтры и правило считаются без GPU.

Кадры берём как рабочий конвейер: process_fps 8, модель огня — когда прошло >= 1/3 с (каждый третий кадр).
Рамки — с низким порогом (conf >= 0.05), чтобы порог выбирать потом. Вырезка — квадрат вокруг рамки (crop_box).

    python training/fire/v8/cache.py --sets dev8 old      # ролик = файл .npz, повторный запуск продолжает
    python training/fire/v8/cache.py --sets hold8 test    # только один раз, после выбора (нужен --final)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "processed" / "fire" / "v8" / "cache"
sys.path.insert(0, str(ROOT / "src"))
from vision.eval.datasets import read_manifest  # noqa: E402
from vision.inference.fire import crop_square  # noqa: E402

MODELS = {"v2": "weights/fire/1.0.0/model.pt", "v7": "weights/fire_yolo26n_v7.pt"}
CROP = 160
FINAL = {"hold8", "test"}


def video_list() -> list[dict]:
    """Все ролики v8: video_id, file, set, part, label."""
    out = []
    for r in csv.DictReader((HERE / "videos_ubi.csv").open(encoding="utf-8")):
        if r["set"] in ("dev8", "hold8"):
            out.append({"video_id": r["video_id"], "file": r["file"], "set": r["set"], "part": f"{r['set']}-ubi"})
    sel = ROOT / "data/raw/meva/selection_fire_dev8.csv"
    if sel.exists():
        for r in csv.DictReader(sel.open(encoding="utf-8")):
            out.append({"video_id": "meva8-" + r["name"], "file": r["file"], "set": "dev8", "part": "dev8-meva"})
    rows = {r.video_id: r for r in read_manifest(ROOT / "data/manifest.csv")}
    for lst, st, part in (("fire_dev_core_v7", "old", "old-flame"), ("fire_rwf_measure_v2", "old", "old-rwf"),
                          ("fire_meva_dev_v7", "old", "old-meva"), ("fire_test_v4", "test", "test-meva")):
        for v in (ROOT / f"data/splits/{lst}.txt").read_text(encoding="utf-8").split():
            out.append({"video_id": v, "file": rows[v].file, "set": st, "part": part})
    return out


def fire_frames(path: Path, process_fps: float = 8.0, hz: float = 3.0):
    """(t, кадр) — те же кадры, на которых конвейер запускает модель огня (video_source._iter_file + pipeline)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n, next_t, last = 0, 0.0, None
    while True:
        t = n / fps
        n += 1
        if t + 1e-9 < next_t:
            if not cap.grab():
                break
            continue
        due = last is None or round(t - last, 6) >= 1.0 / hz
        if due:
            ok, im = cap.read()
        else:
            ok, im = cap.grab(), None
        if not ok:
            break
        next_t += 1.0 / process_fps
        if due:
            last = t
            yield t, im
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--final", action="store_true", help="разрешить hold8/test: кандидат выбран, запуск один раз")
    args = ap.parse_args()
    if FINAL & set(args.sets) and not args.final:
        ap.error("hold8/test — только один раз после выбора: добавьте --final")
    from ultralytics import YOLO

    models = {k: YOLO(str(ROOT / w)) for k, w in MODELS.items()}
    people = YOLO(str(ROOT / "weights/yolo26n.pt"))
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [v for v in video_list() if v["set"] in args.sets and not (CACHE / f"{v['video_id']}.npz").exists()]
    print(f"роликов {len(todo)}", flush=True)
    t0, kw = time.time(), dict(imgsz=640, device=0, quantize=16, verbose=False)
    for i, v in enumerate(todo, 1):
        path = ROOT / v["file"]
        if not path.exists():
            print("нет файла", v["file"], flush=True)
            continue
        ts, boxes, ppl, crops, size, dur = [], [], [], [], (0, 0), 0.0

        def flush(buf):
            ims = [im for _, im in buf]
            base = len(ts) - len(buf)
            pr = people.predict(ims, conf=0.5, classes=[0], **kw)
            for j, r in enumerate(pr):
                ppl.extend([base + j, *b] for b in r.boxes.xyxy.cpu().numpy())
            for mi, m in enumerate(models.values()):
                for j, r in enumerate(m.predict(ims, conf=0.05, **kw)):
                    for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                        x1, y1, x2, y2 = b.astype(int)
                        g = ims[j][max(0, y1):y2 + 1, max(0, x1):x2 + 1]
                        br = float(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).mean()) / 255 if g.size else 0.0
                        boxes.append([base + j, mi, *b, c, k, br])
                        # сразу в JPEG: на часовой записи несжатые вырезки занимали больше 1 ГБ
                        crops.append(cv2.imencode(".jpg", crop_square(ims[j], b, CROP), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel()
                                     if mi == 1 else None)
        buf = []
        for t, im in fire_frames(path):
            ts.append(t)
            size, dur = im.shape[:2], t
            buf.append((t, im))
            if len(buf) == args.batch:
                flush(buf)
                buf = []
        if buf:
            flush(buf)
        keep = [k for k, c in enumerate(crops) if c is not None]
        enc = [crops[k] for k in keep]
        off = np.cumsum([0] + [len(e) for e in enc])
        tmp = CACHE / f"{v['video_id']}.part.npz"
        np.savez_compressed(tmp, ts=np.array(ts), hw=np.array(size), dur=dur,
                            boxes=np.array(boxes, np.float32).reshape(-1, 9),      # кадр, модель, xyxy, conf, cls, яркость
                            people=np.array(ppl, np.float32).reshape(-1, 5),
                            crop_of=np.array(keep, np.int64), crop_off=off,
                            crop_jpg=np.concatenate(enc) if enc else np.zeros(0, np.uint8))
        tmp.replace(CACHE / f"{v['video_id']}.npz")
        if i % 20 == 0 or i == len(todo) or len(todo) < 40:
            print(f"  {i}/{len(todo)}  {time.time() - t0:.0f} с", flush=True)
    print("готово", flush=True)


if __name__ == "__main__":
    main()
