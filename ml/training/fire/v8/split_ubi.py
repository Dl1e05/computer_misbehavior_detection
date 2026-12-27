"""v8: обычные записи UBI-Fights (CCTV с YouTube, огня не видели) -> новый dev и отложенная часть для огня.

Роли UBI (data/splits/fight_ubi_roles.csv, группы камер) сделаны для драки. Для огня:
  train/normal -> mine   — трудные негативы для второй ступени;
  dev/normal   -> dev8 (выбор) и hold8 (один раз в конце), целыми группами;
  test/normal  — не трогаем, это test другой темы.
Группы дополнительно склеиваются, если кадры похожи (ResNet-18, cos >= 0.85): у UBI бывает один магазин в двух группах.
Ролики mine, похожие на dev8/hold8 (cos >= 0.85), выкидываются.

    python training/fire/v8/split_ubi.py      # CPU; -> training/fire/v8/videos_ubi.csv
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                 # видеокарта может быть занята другой темой
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from vision.eval.leaks import Embedder  # noqa: E402

COS, N_FR = 0.85, 5


def trim(im: np.ndarray) -> np.ndarray:
    """Чёрные поля у роликов YouTube делают разные сцены «похожими» — обрезаем."""
    g = im.max(2)
    ys, xs = np.where(g.max(1) > 24)[0], np.where(g.max(0) > 24)[0]
    return im[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] if len(ys) > 20 and len(xs) > 20 else im


def main() -> None:
    rows = [r for r in csv.DictReader((ROOT / "data/splits/fight_ubi_roles.csv").open(encoding="utf-8"))
            if r["label"] == "normal" and r["role"] in ("train", "dev")]
    emb, feats = Embedder(), []
    for i, r in enumerate(rows):
        cap = cv2.VideoCapture(str(ROOT / r["file"]))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30
        r["duration_s"] = round(n / fps, 1)
        ims = []
        for k in range(N_FR):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 0.5) / N_FR))
            ok, im = cap.read()
            if ok:
                ims.append(trim(im))
        cap.release()
        feats.append(emb(ims) if ims else np.zeros((1, 512), np.float32))
        if i % 100 == 0:
            print(i, len(rows), flush=True)
    own = np.concatenate([[i] * len(f) for i, f in enumerate(feats)])
    F = np.concatenate(feats)
    S = F @ F.T

    dev = [i for i, r in enumerate(rows) if r["role"] == "dev"]
    parent = {i: i for i in dev}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for i in dev:
        parent[find(i)] = find(first.setdefault(rows[i]["group72"], i))
    dset = set(dev)
    for a, b in zip(*np.where(S >= COS)):
        i, j = int(own[a]), int(own[b])
        if i < j and i in dset and j in dset:
            parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in dev:
        groups[find(i)].append(i)
    hours = {"dev8": 0.0, "hold8": 0.0}
    for g in sorted(groups.values(), key=lambda v: -sum(rows[i]["duration_s"] for i in v)):
        side = min(hours, key=hours.get)                  # жадно уравниваем часы
        for i in g:
            rows[i]["set"], rows[i]["group"] = side, f"ubi8-{rows[g[0]]['video_id'][4:]}"
            hours[side] += rows[i]["duration_s"] / 3600
    dmask = np.isin(own, dev)
    dropped = 0
    for i, r in enumerate(rows):
        if r["role"] == "train":
            r["group"] = r["group72"]
            r["set"] = "drop" if S[own == i][:, dmask].max() >= COS else "mine"
            dropped += r["set"] == "drop"
    with (Path(__file__).parent / "videos_ubi.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video_id", "file", "set", "group", "duration_s"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for s in ("dev8", "hold8", "mine"):
        v = [r for r in rows if r["set"] == s]
        print(s, len(v), "роликов", len({r["group"] for r in v}), "групп",
              round(sum(r["duration_s"] for r in v) / 3600, 2), "ч")
    print("mine выкинуто как похожие:", dropped)


if __name__ == "__main__":
    main()
