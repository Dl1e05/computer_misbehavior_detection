"""M1 v3: огонь в помещениях — чтобы фон CCTV из v2 не подавлял настоящий огонь в комнатах.

    python scripts/prepare_fire_v3.py      # -> data/processed/fire/v3/indoor/{images,labels,train.txt,val.txt}

v2 выучила «светлое пятно в комнате = фон» (пропуск kmu-flame3, FIRE_V2.md): в обучении было много
комнат без огня и ни одной комнаты с огнём. Добавляем размеченный огонь в помещениях:

  IFireSmoke (CC BY 4.0, копия Stevebirth/fire-ulm-indoor-fs-grouped, байты не менялись) —
    пожары и дым в комнатах, 0=smoke 1=fire как у нас. Выкидываем FireDataV8 (2259 картинок
    нарисованного дыма) и df-* (копии D-Fire — могли бы протащить D-Fire test в обучение).
  Flame, Barman (Kaggle, CC BY-NC-SA 4.0 — только некоммерческое) — свеча, зажигалка, спичка,
    мелкий огонь. Roboflow сохранил до 28 повёрнутых копий кадра — берём одну. Класс 0=Fire -> 1.

Проверка утечки: эмбеддинги ResNet-18 каждой картинки против кадров (1 в секунду) ВСЕХ роликов
задачи fire (dev и test: D-Fire, FURG, KMU) и картинок D-Fire test. Похожая картинка выкидывается
вместе со всей своей группой (соседние кадры). Train/val — по группам, 15% в val.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.eval.datasets import read_manifest  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "fire" / "v3" / "indoor"
IFS = RAW / "ifiresmoke" / "indoor_fs_grouped"
BARMAN = RAW / "flame_barman" / "Flame"
DFIRE_TEST = ROOT / "data" / "processed" / "fire" / "v1" / "test.txt"


def _num(s: str) -> int:
    m = re.search(r"\d+", s)
    return int(m.group()) if m else 0


def ifs_items() -> list[dict]:
    out = []
    for img in sorted(IFS.glob("*/images/*.jpg")):
        base = img.stem.split("_jpg")[0].split(".rf.")[0]
        if base.startswith("FireDataV8") or base.startswith("df-"):
            continue
        m = re.match(r"FireDataV(\d+)_1_(\d+)", base)
        group = f"ifs-V{m.group(1)}-{int(m.group(2)) // 100}" if m else \
            f"ifs-{re.sub(r'[0-9]+', '#', base)}-{_num(base) // 50}"
        lab = img.parent.parent / "labels" / f"{img.stem}.txt"
        lines = [l for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        out.append({"src": img, "name": f"ifs_{img.stem}", "group": group, "labels": lines})
    return out


def barman_items() -> list[dict]:
    by_base: dict[str, Path] = {}
    for img in sorted(BARMAN.glob("*/images/*.jpg")):
        base = img.stem.split(".rf.")[0]
        by_base.setdefault(base, img)                      # одна копия на исходный кадр
    out = []
    for base, img in sorted(by_base.items()):
        lab = img.parent.parent / "labels" / f"{img.stem}.txt"
        lines = []
        for l in (lab.read_text().splitlines() if lab.exists() else []):
            p = l.split()
            if len(p) >= 5:
                lines.append(" ".join(["1"] + p[1:5]))     # 0=Fire -> наш 1=fire
        group = f"barman-{re.sub(r'[0-9]+', '#', base)}-{_num(base) // 50}"
        out.append({"src": img, "name": f"barman_{base}", "group": group, "labels": lines})
    return out


def reference_images(step_s: float = 1.0):
    """Кадры всех роликов задачи fire (dev + test) и картинки D-Fire test."""
    for r in read_manifest(ROOT / "data" / "manifest.csv"):
        if r.task != "fire":
            continue
        cap = cv2.VideoCapture(str(ROOT / r.file))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(0, n, max(1, int(round(fps * step_s)))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if ok:
                yield f"{r.video_id}@{i}", fr
        cap.release()
    for p in DFIRE_TEST.read_text(encoding="utf-8").splitlines():          # в путях пробелы
        if not p.strip():
            continue
        im = cv2.imread(p)
        if im is not None:
            yield f"dfire-test:{Path(p).name}", im


class Embedder:
    def __init__(self):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        self.m = m.eval().to(self.dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, bgr_list: list[np.ndarray]) -> np.ndarray:
        x = np.stack([cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2RGB), (224, 224)) for b in bgr_list])
        t = self.torch.from_numpy(x).to(self.dev).permute(0, 3, 1, 2).float() / 255
        with self.torch.no_grad():
            f = self.m((t - self.mean) / self.std)
        f = self.torch.nn.functional.normalize(f, dim=1)
        return f.cpu().numpy()


def embed_all(emb: Embedder, items, batch: int = 128) -> tuple[list[str], np.ndarray]:
    keys, feats, buf, kbuf = [], [], [], []
    for k, im in items:
        buf.append(im)
        kbuf.append(k)
        if len(buf) == batch:
            feats.append(emb(buf)); keys += kbuf; buf, kbuf = [], []
    if buf:
        feats.append(emb(buf)); keys += kbuf
    return keys, np.concatenate(feats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--leak-cos", type=float, default=0.90, help="cos >= порога -> считаем тем же кадром")
    args = ap.parse_args()

    items = ifs_items() + barman_items()
    print(f"кандидатов: IFireSmoke {sum(i['name'].startswith('ifs_') for i in items)}, "
          f"Barman {sum(i['name'].startswith('barman_') for i in items)}")

    emb = Embedder()
    ref_keys, ref = embed_all(emb, reference_images())
    print(f"эталон для проверки утечки: {len(ref_keys)} кадров/картинок (ролики fire dev+test, D-Fire test)")
    cand_keys, cand = embed_all(emb, ((i["name"], cv2.imread(str(i["src"]))) for i in items))
    best = np.zeros(len(cand_keys)); best_ref = [""] * len(cand_keys)
    for s in range(0, len(cand_keys), 1024):
        sim = cand[s:s + 1024] @ ref.T
        j = sim.argmax(1)
        best[s:s + 1024] = sim[np.arange(len(j)), j]
        for k, jj in enumerate(j):
            best_ref[s + k] = ref_keys[jj]
    leaked_groups = {items[i]["group"] for i in np.where(best >= args.leak_cos)[0]}
    top = np.argsort(-best)[:40]
    print("самые похожие на dev/test (cos, картинка, эталон):")
    for i in top:
        print(f"  {best[i]:.3f}  {items[i]['name'][:50]:50s}  {best_ref[i]}")
    print(f"утечка (cos >= {args.leak_cos}): групп {len(leaked_groups)}, картинок "
          f"{sum(i['group'] in leaked_groups for i in items)} — выкидываем")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)
    with (OUT / "leak_check.csv").open("w", encoding="utf-8") as f:     # для проверки глазами и отчёта
        f.write("cos,image,group,nearest_ref,dropped\n")
        for i in np.argsort(-best):
            if best[i] < 0.80:
                break
            f.write(f"{best[i]:.3f},{items[i]['src']},{items[i]['group']},{best_ref[i]},"
                    f"{int(items[i]['group'] in leaked_groups)}\n")
    (OUT / "labels").mkdir()
    lists = {"train": [], "val": []}
    stats = defaultdict(lambda: defaultdict(int))
    for it in items:
        if it["group"] in leaked_groups:
            continue
        h = int(hashlib.sha256(f"0:{it['group']}".encode()).hexdigest()[:12], 16) / 16 ** 12
        split = "val" if h < args.val else "train"
        dst = OUT / "images" / f"{it['name']}.jpg"
        shutil.copyfile(it["src"], dst)
        (OUT / "labels" / f"{it['name']}.txt").write_text("\n".join(it["labels"]) + ("\n" if it["labels"] else ""))
        lists[split].append(str(dst.resolve()))
        src = it["name"].split("_")[0]
        cls = {l.split()[0] for l in it["labels"]}
        stats[(src, split)]["картинок"] += 1
        stats[(src, split)]["с огнём"] += "1" in cls
        stats[(src, split)]["с дымом"] += "0" in cls
    for split, paths in lists.items():
        (OUT / f"{split}.txt").write_text("\n".join(sorted(paths)) + "\n", encoding="utf-8")
    (OUT / "SOURCE.txt").write_text(
        "IFireSmoke (CC BY 4.0): https://huggingface.co/datasets/shahriar-5/IFireSmoke, "
        "копия https://huggingface.co/datasets/Stevebirth/fire-ulm-indoor-fs-grouped "
        "(indoor_fs_grouped_yolo_20261016.zip, sha256 ab40bf5e...); без FireDataV8 и df-*.\n"
        "Flame (Candle, Lighter, Match), Sreemanta Barman, Kaggle, CC BY-NC-SA 4.0: "
        "https://www.kaggle.com/datasets/sreemantabarman/flame-dataset-candlelightermatch-stick-flames "
        "(зеркало baizhanquan/FireDetectionDataset-flame-indoor-characteristic-flame-barman); одна копия на кадр, 0=Fire -> 1=fire.\n"
        f"Утечка: ResNet-18 cos >= {args.leak_cos} к кадрам роликов fire dev/test и D-Fire test -> группа выкинута "
        f"({len(leaked_groups)} групп).\n", encoding="utf-8")
    for (src, split), s in sorted(stats.items()):
        print(f"{src:7s} {split:5s} " + ", ".join(f"{k} {v}" for k, v in s.items()))


if __name__ == "__main__":
    main()
