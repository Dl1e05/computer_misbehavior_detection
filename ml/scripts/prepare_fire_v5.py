"""Данные v5: Home Fire Dataset (маленький огонь в помещениях, домашние камеры) со своим делением по группам.

Источник: https://github.com/PengBo0/Home-fire-dataset (Peng & Kim, YOLO-HF, IEEE Access 2025), CC BY-NC 4.0.
6 500 картинок, нарезаны из ~400 роликов; авторское деление 6:2:2 — по кадрам, поэтому кадры одного ролика
попадают и в их train, и в их test. Имена файлов — просто номера, ролика по имени не узнать.

Что делаем:
1. Эмбеддинги ResNet-18 (кэш `data/processed/leak_cache`, как у проверки утечки).
2. Группы: картинки с cos >= --group-cos связываются (union-find) — это кадры одного ролика/сцены.
3. Делим группы: test --test, val --val, остальное train (seed 0). Test — новый image-test огня в помещениях
   (fire_test_v4 для картинок): только после выбора на dev, один раз.
4. Классы Home Fire 0=fire 1=smoke -> наши 1=fire 0=smoke (проверено глазами на рамках).

    python scripts/prepare_fire_v5.py

Выход: data/processed/fire/v5/homefire/{images,labels}, train.txt, val.txt, test.txt, groups.csv, SOURCE.txt.
Утечку train/val к кадрам роликов dev/test проверит и вычистит training/fire/train.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.eval.leaks import EmbCache, embed_missing, file_key  # noqa: E402

RAW = ROOT / "data" / "raw" / "homefire"
OUT = ROOT / "data" / "processed" / "fire" / "v5" / "homefire"
REMAP = {"0": "1", "1": "0"}
LICENSE = "Home Fire Dataset (Peng & Kim, IEEE Access 2025, doi 10.1109/ACCESS.2025.3566907): CC BY-NC 4.0"


def items() -> list[dict]:
    out = []
    for split in ("train", "val", "test"):
        for img in sorted((RAW / split / "images").glob("*.jpg")):
            lab = RAW / split / "labels" / f"{img.stem}.txt"
            lines = [x.split() for x in lab.read_text(encoding="utf-8").splitlines() if x.strip()] if lab.exists() else []
            out.append({"img": img, "lines": lines, "orig": split})
    return out


def groups_by_similarity(feats: np.ndarray, cos: float, block: int = 1024) -> np.ndarray:
    """Union-find по парам с cos >= порога. -> номер группы для каждой картинки."""
    n = len(feats)
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    f = feats.astype(np.float32)
    for i in range(0, n, block):
        s = f[i:i + block] @ f.T
        for a, b in zip(*np.nonzero(s >= cos)):
            a += i
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(a) for a in range(n)])


def place(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group-cos", type=float, default=0.85, help="кадры с cos >= этого — одна группа")
    ap.add_argument("--test", type=float, default=0.20)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    its = items()
    print(f"Home Fire: {len(its)} картинок", flush=True)
    cache = EmbCache(ROOT / "data" / "processed" / "leak_cache")
    keys = [file_key(it["img"]) for it in its]
    embed_missing(cache, ((k, (lambda p=it["img"]: cv2.imread(str(p)))) for k, it in zip(keys, its)))
    keep = [i for i, k in enumerate(keys) if k in cache.index]            # нечитаемые картинки пропускаем
    feats = cache.get([keys[i] for i in keep])
    if len(keep) < len(its):
        print(f"не прочитались: {len(its) - len(keep)}")
    its = [its[i] for i in keep]

    g = groups_by_similarity(feats, args.group_cos)
    sizes = Counter(g)
    print(f"групп: {len(sizes)}; крупнейшие: {[s for _, s in sizes.most_common(8)]}", flush=True)
    # сколько групп из нескольких картинок разбросаны по авторским train/test — это и есть их утечка
    mixed = sum(1 for gid in sizes if len({its[i]["orig"] for i in np.nonzero(g == gid)[0]}) > 1)
    print(f"групп, попавших в несколько авторских частей: {mixed}", flush=True)

    order = list(sizes)
    random.Random(args.seed).shuffle(order)
    n, split_of, filled = len(its), {}, Counter()
    for gid in order:                                   # жадно: сначала test, потом val, остальное train
        if filled["test"] < args.test * n:
            s = "test"
        elif filled["val"] < args.val * n:
            s = "val"
        else:
            s = "train"
        split_of[gid] = s
        filled[s] += sizes[gid]

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir()
    lists, stats = defaultdict(list), defaultdict(Counter)
    with open(OUT / "groups.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "orig_split", "group", "split"])
        for i, it in enumerate(its):
            s = split_of[g[i]]
            name = f"hf_{it['orig']}_{it['img'].stem.split('_')[-1]}"
            dst = OUT / "images" / f"{name}.jpg"
            place(it["img"], dst)
            lines = [" ".join([REMAP[x[0]], *x[1:5]]) for x in it["lines"] if len(x) >= 5 and x[0] in REMAP]
            (OUT / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            lists[s].append(str(dst))
            w.writerow([it["img"].relative_to(ROOT).as_posix(), it["orig"], int(g[i]), s])
            cls = {x.split()[0] for x in lines}
            stats[s]["картинок"] += 1
            stats[s]["с огнём"] += "1" in cls
            stats[s]["с дымом"] += "0" in cls
            stats[s]["пустых"] += not cls
            stats[s]["групп"] += 0
    for s in ("train", "val", "test"):
        (OUT / f"{s}.txt").write_text("\n".join(lists[s]) + "\n", encoding="utf-8")
        stats[s]["групп"] = sum(1 for gid in split_of if split_of[gid] == s)
    (OUT / "SOURCE.txt").write_text(
        f"{LICENSE}\nhttps://github.com/PengBo0/Home-fire-dataset (release v1.0.0: train/val/test.zip)\n"
        f"Своё деление по группам похожести (cos >= {args.group_cos}, ResNet-18), seed {args.seed}; "
        f"классы переставлены: 0=smoke 1=fire.\n", encoding="utf-8")
    print("| | картинок | групп | с огнём | с дымом | пустых |\n|---|---|---|---|---|---|")
    for s in ("train", "val", "test"):
        st = stats[s]
        print(f"| {s} | {st['картинок']} | {st['групп']} | {st['с огнём']} | {st['с дымом']} | {st['пустых']} |")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
