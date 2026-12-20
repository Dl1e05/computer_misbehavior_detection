"""v8: вырезки для второй ступени «ничего / дым / огонь».

Положительные: размеченные рамки (Home Fire, D-Fire; чистые списки v7 без утечек) и рамки v7, попавшие в разметку (IoU >= 0.3).
Отрицательные («ничего»): рамки v7 и v5 (v5 ложнит чаще всех — даёт больше разных ошибок) с conf >= 0.05 там, где огня нет:
  картинки без разметки (D-Fire, фон RWF, трудные негативы v6/v7) и ролики mine: UBI train, MEVA mine + mine2, RWF, URFall dev.
  Рамки на картинках С огнём, не попавшие в разметку, не берём: это может быть неразмеченный огонь или отблеск.
С одного места одного ролика — не больше 3 вырезок, с ролика — не больше 40.
val классификатора — val-списки картинок v7 и 15% роликов mine (целыми группами).

Вырезка с запасом (k = 3, 240 px): сдвиг и масштаб — случайные уже при обучении.

    python training/fire/v8/build_crops.py    # -> data/processed/fire/v8/crops/<источник>.npz, по источнику; повтор продолжает
"""
from __future__ import annotations

import csv
import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FIRE = ROOT / "data/processed/fire"
OUT = FIRE / "v8/crops"
sys.path.insert(0, str(ROOT / "src"))
from vision.eval.datasets import read_manifest  # noqa: E402
from vision.inference.fire import crop_square  # noqa: E402
from vision.rules.fire import _iou, same_place  # noqa: E402

SIZE, K = 240, 3.0
LISTS = {"dfire_train": "d769f3ab_train", "rwfbg_train": "39350e6e_train", "homefire_train": "f088a719_train",
         "hard6_train": "1bc8d7a6_train", "hard7_train": "4ac46d15_train",
         "dfire_val": "9e16a5bb_val", "rwfbg_val": "071c3a05_val", "homefire_val": "d659e3bd_val",
         "hard6_val": "97701924_val", "hard7_val": "c67d9072_val"}
KW = dict(imgsz=640, device=0, quantize=16, verbose=False, conf=0.05)


def in_val(group: str) -> bool:
    return int(hashlib.md5(group.encode()).hexdigest(), 16) % 100 < 15


def labels_of(img: Path, w: int, h: int) -> list[tuple[int, tuple]]:
    p = Path(str(img).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
    out = []
    if p.exists():
        for ln in p.read_text().splitlines():
            c, x, y, bw, bh = map(float, ln.split()[:5])
            out.append((int(c), ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)))
    return out


class Sink:
    """label: 0 ничего, 1 дым, 2 огонь; det — что сказал детектор (0 дым, 1 огонь, -1 разметка)."""

    def __init__(self):
        self.jpg, self.y, self.det, self.conf, self.ref, self.val, self.px = [], [], [], [], [], [], []

    def add(self, im, box, y, det, conf, ref, val):
        self.jpg.append(cv2.imencode(".jpg", crop_square(im, box, SIZE, K), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].ravel())
        self.y.append(y); self.det.append(det); self.conf.append(conf); self.ref.append(ref); self.val.append(val)
        self.px.append(max(box[2] - box[0], box[3] - box[1]))

    def save(self, path: Path):
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, jpg=np.concatenate(self.jpg) if self.jpg else np.zeros(0, np.uint8),
                 off=np.cumsum([0] + [len(j) for j in self.jpg]), y=np.array(self.y), det=np.array(self.det),
                 conf=np.array(self.conf, np.float32), ref=np.array(self.ref), val=np.array(self.val, bool),
                 px=np.array(self.px, np.float32))
        tmp.replace(path)


def detect(models, ims):
    """[[(box, conf, cls, модель)]] по картинкам."""
    out = [[] for _ in ims]
    for mi, m in enumerate(models):
        for j, r in enumerate(m.predict(ims, **KW)):
            out[j] += [(tuple(b), float(c), int(k), mi) for b, c, k in
                       zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    return out


def images(models, name: str, lst: str) -> Sink:
    s, val = Sink(), name.endswith("_val")
    paths = [Path(x) for x in (FIRE / f"noleak/v7/{lst}.noleak.txt").read_text(encoding="utf-8").split("\n") if x.strip()]
    for i in range(0, len(paths), 16):
        ims = [cv2.imread(str(p)) for p in paths[i:i + 16]]
        for p, im, det in zip(paths[i:i + 16], ims, detect(models, ims)):
            h, w = im.shape[:2]
            gt = labels_of(p, w, h)
            for c, b in gt:
                s.add(im, b, 2 if c == 1 else 1, -1, 1.0, p.name, val)
            used = []
            for b, conf, c, mi in sorted(det, key=lambda d: -d[1]):
                if any(_iou(b, u) > 0.6 for u in used):
                    continue                                        # v5 и v7 дали почти одну рамку
                if not gt:
                    s.add(im, b, 0, c, conf, p.name, val)
                    used.append(b)
                elif mi == 0:
                    m = max(gt, key=lambda g: _iou(b, g[1]))
                    if _iou(b, m[1]) >= 0.3:
                        s.add(im, b, 2 if m[0] == 1 else 1, c, conf, p.name, val)
                        used.append(b)
    return s


def mine_videos() -> dict[str, list[tuple[str, str, str, float]]]:
    """источник -> [(файл, группа, crop, шаг по времени)]"""
    out: dict[str, list] = {}
    skip = set((HERE / "mine_skip.txt").read_text().split()) if (HERE / "mine_skip.txt").exists() else set()
    out["ubi"] = [(r["file"], r["group"], "", 2.0) for r in csv.DictReader((HERE / "videos_ubi.csv").open(encoding="utf-8"))
                  if r["set"] == "mine" and r["video_id"] not in skip]
    sel = list(csv.DictReader((ROOT / "data/raw/meva/selection.csv").open(encoding="utf-8")))
    out["meva"] = [(r["file"], r["group"], "", 3.0) for r in sel if r["role"] == "mine"]
    out["meva2"] = [(r["file"], r["group"], "", 10.0) for r in
                    csv.DictReader((ROOT / "data/raw/meva/selection_mine2.csv").open(encoding="utf-8"))]
    rows = read_manifest(ROOT / "data/manifest.csv")
    src = lambda f: Path(f).stem.rsplit("_", 1)[0]  # noqa: E731
    measure = set((ROOT / "data/splits/fire_rwf_measure_v2.txt").read_text(encoding="utf-8").split())
    bad = {src(r.file) for r in rows if r.video_id in measure}
    out["rwf"] = [(r.file, src(r.file), "", 0.5) for r in rows
                  if r.source == "rwf2000" and r.split == "dev" and src(r.file) not in bad]
    out["urfall"] = [(r.file, r.group_id, r.crop, 0.25) for r in rows if r.source == "urfall" and r.split == "dev"]
    return out


def videos(models, vids) -> Sink:
    s, t0 = Sink(), time.time()
    for n, (file, group, crop, step_s) in enumerate(vids, 1):
        path = ROOT / file
        if not path.exists():
            continue
        cap, kept, buf, idx = cv2.VideoCapture(str(path)), [], [], 0
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25) * step_s))
        val = in_val(group)

        def flush():
            for (i, im), det in zip(buf, detect(models, [b[1] for b in buf])):
                for b, conf, c, _ in sorted(det, key=lambda d: -d[1]):
                    if len(kept) >= 40 or sum(same_place(b, k) for k in kept) >= 3:
                        continue
                    kept.append(b)
                    s.add(im, b, 0, c, conf, f"{path.stem}@{i}", val)
            buf.clear()
        while len(kept) < 40:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, im = cap.retrieve()
                if ok:
                    if crop:
                        x0, y0, x1, y1 = map(float, crop.split(","))
                        h, w = im.shape[:2]
                        im = im[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].copy()
                    buf.append((idx, im))
                    if len(buf) == 16:
                        flush()
            idx += 1
        if buf:
            flush()
        cap.release()
        if n % 50 == 0:
            print(f"    {n}/{len(vids)} вырезок {len(s.y)}  {time.time() - t0:.0f} с", flush=True)
    return s


def main() -> None:
    from ultralytics import YOLO

    models = [YOLO(str(ROOT / f"weights/fire_yolo26n_{v}.pt")) for v in ("v7", "v5")]
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, lambda n=n, x=x: images(models, n, x)) for n, x in LISTS.items()] + \
           [(f"vid_{n}", lambda v=v: videos(models, v)) for n, v in mine_videos().items()]
    for name, job in jobs:
        if (OUT / f"{name}.npz").exists():
            continue
        t0, s = time.time(), job()
        s.save(OUT / f"{name}.npz")
        print(f"{name}: ничего/дым/огонь {np.bincount(np.array(s.y, int), minlength=3).tolist()}, "
              f"val {int(np.sum(s.val))}, {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
