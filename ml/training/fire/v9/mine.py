"""v9: новые вырезки «не огонь» и мелкое пламя (reports/eval/FIRE_V9.md). Код — v8/build_crops.py, модели v7, v5 и 1.0.0.

    python training/fire/v9/mine.py [источник ...]    # -> data/processed/fire/v9/crops/<источник>.npz; готовые пропускает
    python training/fire/v9/mine.py drop              # после просмотра глазами: убрать drop.txt
Test (SAFER-Test, весь UCF Normal) сюда не попадает: ucf_role().
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v8"))
import build_crops as B  # noqa: E402

ROOT = B.ROOT
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed/fire/v9/crops"


def ucf_role(p: Path) -> str:
    """Весь Normal — test: деление пополам по именам дало одну камеру в обеих половинах (leaks.py, 25.12)."""
    return "test" if "Normal" in p.parent.name else "mine"


def skip() -> set[str]:
    """Ролики и картинки, похожие на записи проверки (leaks.py report). Без этого файла не собираем."""
    return set((HERE / "skip.txt").read_text(encoding="utf-8").split("\n"))


def vids(name: str) -> list[tuple[str, str, str, float]]:
    """(файл, группа, crop, шаг, с): группа целиком уходит в обучение или в val."""
    g = lambda pat: sorted(RAW.glob(pat))  # noqa: E731
    rel = lambda p: str(p.relative_to(ROOT))  # noqa: E731
    if name == "ucf":
        return [(rel(p), p.stem, "", 2.0) for p in g("ucf_crime/UCF_Crimes/Videos/*/*.mp4") if ucf_role(p) == "mine"]
    if name == "bus":            # камер мало, групп в наборе нет: весь источник в обучение (val — остальные источники)
        return [(rel(p), "bus-train", "", 0.5) for p in g("busviolence/*/*.mp4")]
    if name == "airtlab":
        return [(rel(p), "airtlab-train", "", 0.5) for p in g("airtlab/**/*.mp4")]
    if name == "scf":
        return [(rel(p), p.stem, "", 0.5) for p in g("scf/repo/**/*.mp4")]
    if name == "youtube":
        return [(rel(p), p.stem, "", 1.0) for p in g("youtube/*.mp4")]
    if name == "hare":
        fs = [p for p in g("hare/videos/HARE/DAY/**/*") if p.suffix.lower() in (".mp4", ".mov")]
        return [(rel(p), "hare-train", "", 1.0) for p in fs[::4]]
    if name in ("le2i", "gmdcsa24"):
        rows = [r for r in csv.DictReader((ROOT / "data/manifest.csv").open(encoding="utf-8")) if r["source"] == name and r["split"] == "dev"]
        return [(r["file"], r["group_id"], r["crop"], 0.5) for r in rows]
    raise SystemExit(f"нет источника {name}")


def lfw(models) -> B.Sink:
    """Лица крупно: вебка 23.12 дала ложный огонь на лице. Фото из LFW вписано в серый кадр разного размера."""
    s, rng = B.Sink(), np.random.default_rng(0)
    paths = sorted((RAW / "lfw").rglob("*.jpg"))
    paths = [paths[i] for i in rng.permutation(len(paths))[:4000]]
    for i in range(0, len(paths), 16):
        ims = []
        for p in paths[i:i + 16]:
            im, side = cv2.imread(str(p)), int(rng.integers(200, 480))
            bg = np.full((480, 640, 3), int(rng.integers(40, 200)), np.uint8)
            y, x = int(rng.integers(0, 481 - side)), int(rng.integers(0, 641 - side))
            bg[y:y + side, x:x + side] = cv2.resize(im, (side, side))
            ims.append(bg)
        for p, im, det in zip(paths[i:i + 16], ims, B.detect(models, ims)):
            for b, conf, c, _ in sorted(det, key=lambda d: -d[1])[:2]:
                s.add(im, b, 0, c, conf, p.name, B.in_val(p.parent.name))
    return s


def flames(name: str) -> B.Sink:
    """Размеченное пламя и дым. Почти копии Home Fire val/test (dHash) выкидываем."""
    s, rng = B.Sink(), np.random.default_rng(0)
    root = RAW / {"flame": "flame_barman", "ifs": "ifiresmoke"}[name]
    names = {}
    for y in root.rglob("*.yaml"):
        import yaml
        n = (yaml.safe_load(y.read_text(encoding="utf-8")) or {}).get("names")
        if n:
            names = dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}
    cls = {k: (2 if any(w in str(v).lower() for w in ("fire", "flame", "candle", "match")) else 1 if "smoke" in str(v).lower() else None)
           for k, v in names.items()}
    print(name, "классы", names, "->", cls, flush=True)

    def dh(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
        return np.packbits(g[:, 1:] > g[:, :-1])
    hold = [Path(x) for sp in ("val", "test") for x in (ROOT / f"data/processed/fire/v5/homefire/{sp}.txt").read_text(encoding="utf-8").split("\n") if x.strip()]
    hh = np.stack([dh(cv2.imread(str(p))) for p in hold])
    paths, drop = sorted(root.rglob("*.jpg")), 0
    paths = [paths[i] for i in rng.permutation(len(paths))[:5000]]
    bad = skip()
    paths = [p for p in paths if p.name not in bad]
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        if np.unpackbits(hh ^ dh(im), axis=1).sum(1).min() <= 20:
            drop += 1
            continue
        h, w = im.shape[:2]
        for c, b in B.labels_of(p, w, h)[:4]:
            if cls.get(c) and min(b[2] - b[0], b[3] - b[1]) >= 6:
                s.add(im, b, cls[c], -1, 1.0, p.name, False)          # val по огню — Home Fire и D-Fire, как в v8
    print(name, "почти копий Home Fire val/test выкинуто", drop, flush=True)
    return s


def drop() -> None:
    """Убрать из готовых вырезок «не огонь» то, где глазами видно или похоже на настоящее пламя (drop.txt)."""
    bad = set((HERE / "drop.txt").read_text(encoding="utf-8").split())
    for f in sorted(OUT.glob("*.npz")):
        z = dict(np.load(f))
        fake = f.stem == "ifs"                          # дым IFireSmoke нарисован поверх фото (просмотрено 25.12)
        m = np.array([not (fake and y == 1) and not (y == 0 and str(r).split("@")[0].removesuffix(".jpg") in bad) for y, r in zip(z["y"], z["ref"])])
        if m.all():
            continue
        jpg = [z["jpg"][a:b] for a, b, k in zip(z["off"][:-1], z["off"][1:], m) if k]
        out = {k: z[k][m] for k in ("y", "det", "conf", "ref", "val", "px")}
        tmp = f.with_suffix(".part.npz")
        np.savez(tmp, jpg=np.concatenate(jpg), off=np.cumsum([0] + [len(j) for j in jpg]), **out)
        tmp.replace(f)
        print(f.stem, "убрано вырезок", int((~m).sum()), flush=True)


def main() -> None:
    from ultralytics import YOLO

    if sys.argv[1:] == ["drop"]:
        return drop()
    todo = sys.argv[1:] or ["flame", "ifs", "lfw", "bus", "airtlab", "scf", "youtube", "le2i", "gmdcsa24", "hare", "ucf"]
    OUT.mkdir(parents=True, exist_ok=True)
    models = [YOLO(str(ROOT / w)) for w in ("weights/fire_yolo26n_v7.pt", "weights/fire_yolo26n_v5.pt", "weights/fire/1.0.0/model.pt")]
    for n in todo:
        out = OUT / f"{n}.npz"
        if out.exists():
            continue
        t0 = time.time()
        s = flames(n) if n in ("flame", "ifs") else lfw(models) if n == "lfw" else B.videos(models, [v for v in vids(n) if Path(v[0]).name not in skip()])
        s.save(out)
        print(f"{n}: ничего/дым/огонь {np.bincount(np.array(s.y, int), minlength=3).tolist()}, val {int(np.sum(s.val))}, {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
