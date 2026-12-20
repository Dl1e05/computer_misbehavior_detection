"""COCO 2017 только с нужными предметами: сумки, ноутбук, телефон, монитор, клавиатура (+ часть кадров без них).

    python training/objects/fetch_coco.py

Картинки берём по одной (images.cocodataset.org), ~4 ГБ вместо 19. Классы объединены: backpack / handbag / suitcase -> bag
(в MEVA тип сумки не размечен, а детектор путает их от кадра к кадру и рвёт трек).
Выход: data/processed/objects/coco/{images,labels}/{train,val}/ в формате YOLO.
Лицензия: разметка COCO — CC BY 4.0, снимки — по условиям Flickr у каждого (в git и наружу не выкладываем).
"""
from __future__ import annotations

import json
import random
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw/coco_objects", ROOT / "data/processed/objects/coco"
ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
NAMES = ["bag", "laptop", "phone", "monitor", "keyboard"]
MAP = {27: 0, 31: 0, 33: 0, 73: 1, 77: 2, 72: 3, 76: 4}          # id категорий COCO -> наши классы
NEGATIVES = {"train": 3000, "val": 300}


def get(url: str, dst: Path) -> bool:
    if dst.exists():
        return True
    tmp = dst.with_suffix(".part")
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                tmp.write_bytes(r.read())
            tmp.replace(dst)
            return True
        except OSError:
            continue
    return False


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    if not get(ANN, RAW / "annotations_trainval2017.zip"):
        sys.exit("не скачались аннотации COCO")
    z = zipfile.ZipFile(RAW / "annotations_trainval2017.zip")
    for split in ("val", "train"):
        data = json.loads(z.read(f"annotations/instances_{split}2017.json"))
        images, labels, n = {i["id"]: i for i in data["images"]}, defaultdict(list), Counter()
        skip = set()
        for a in data["annotations"]:
            if a["category_id"] not in MAP:
                continue
            if a["iscrowd"]:
                skip.add(a["image_id"])                            # «толпа» предметов одной рамкой — не учим
                continue
            im, (x, y, w, h), c = images[a["image_id"]], a["bbox"], MAP[a["category_id"]]
            if w < 2 or h < 2:
                continue
            W, H = im["width"], im["height"]
            labels[im["id"]].append(f"{c} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            n[NAMES[c]] += 1
        rest = sorted(set(images) - set(labels) - skip)
        ids = sorted(set(labels) - skip) + random.Random(0).sample(rest, NEGATIVES[split])
        di, dl = OUT / "images" / split, OUT / "labels" / split
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)

        def one(i: int) -> bool:
            f = images[i]["file_name"]
            if not get(f"http://images.cocodataset.org/{split}2017/{f}", di / f):
                return False
            (dl / f"{f[:-4]}.txt").write_text("\n".join(labels.get(i, [])), encoding="utf-8")
            return True

        ok = 0
        with ThreadPoolExecutor(16) as ex:
            for k, good in enumerate(ex.map(one, ids), 1):
                ok += good
                if k % 2000 == 0:
                    print(f"{split}: {k}/{len(ids)}", flush=True)
        print(f"{split}: картинок {ok}/{len(ids)}, рамок {dict(n)}", flush=True)
    print("ГОТОВО")


if __name__ == "__main__":
    main()
