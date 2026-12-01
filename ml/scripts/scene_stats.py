"""Сколько в данных огня помещений и сколько маленького огня в помещениях (CLIP без обучения, без ручной разметки).

Берёт случайную выборку из каждого списка train/val (data.yaml) или из папки картинок, CLIP ViT-B-32 решает
«помещение / улица» по набору подписей, рамки — из YOLO-разметки. Ничего не меняет, пишет отчёт.

    pip install open_clip_torch          # один раз; веса ~600 МБ скачаются с HF при первом запуске
    python scripts/scene_stats.py --data training/fire/data_v4.yaml --per-list 1500
    python scripts/scene_stats.py --images data/raw/homefire --name homefire --fire-class 0   # новый набор

Отчёт: reports/data/scene_stats_{name}.md и .csv (по картинке: список, путь, p_indoor, огонь, мин. доля рамки огня).
Порог «маленький» — рамка огня < 1% кадра (как в FIRE_V4.md).
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

INDOOR = ["a photo of a room inside a building", "an indoor scene", "a photo of an office", "a photo of a corridor",
          "a photo of a kitchen", "a photo of a classroom", "a photo of a living room", "a CCTV view of a room"]
OUTDOOR = ["an outdoor scene", "a photo of a forest", "a photo of a street", "a photo of a field and sky",
           "a photo of a mountain", "an aerial photo of land", "a photo of a building from outside", "a CCTV view of a street"]
SMALL = 0.01


def fire_boxes(img: Path, fire_cls: str = "1") -> list[float] | None:
    """Доли площади рамок огня (класс fire_cls); None — нет файла разметки."""
    from ultralytics.data.utils import img2label_paths
    lab = Path(img2label_paths([str(img)])[0])
    if not lab.exists():
        return None
    out = []
    for line in lab.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 5 and p[0] == fire_cls:
            out.append(float(p[3]) * float(p[4]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="data.yaml: берём все списки train/val")
    src.add_argument("--images", help="папка с картинками (рекурсивно)")
    p.add_argument("--name", help="имя отчёта (по умолчанию — имя yaml или папки)")
    p.add_argument("--per-list", type=int, default=1500, help="картинок из каждого списка (0 — все)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--fire-class", default="1", help="номер класса огня в разметке (у нас 1; Home Fire, FASDD — 0)")
    args = p.parse_args()

    import numpy as np
    import open_clip
    import torch
    from PIL import Image

    groups: dict[str, list[Path]] = {}
    if args.data:
        from vision.eval.leaks import data_lists
        _, lists, _ = data_lists(ROOT / args.data, ROOT)
        for split, txts in lists.items():
            for t in txts:
                groups[f"{split}:{t.relative_to(ROOT).as_posix()}"] = [
                    Path(x.strip()) for x in t.read_text(encoding="utf-8").splitlines() if x.strip()]
        name = args.name or Path(args.data).stem
    else:
        d = ROOT / args.images if not Path(args.images).is_absolute() else Path(args.images)
        groups[d.name] = sorted(x for x in d.rglob("*") if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        name = args.name or d.name
    rng = random.Random(args.seed)
    for k, v in groups.items():
        if args.per_list and len(v) > args.per_list:
            groups[k] = rng.sample(v, args.per_list)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=dev)
    tok = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    with torch.no_grad():
        t = model.encode_text(tok(INDOOR + OUTDOOR).to(dev)).float()
        t = t / t.norm(dim=-1, keepdim=True)
        t = torch.stack([t[:len(INDOOR)].mean(0), t[len(INDOOR):].mean(0)])
        t = t / t.norm(dim=-1, keepdim=True)

    rows = []
    for g, paths in groups.items():
        print(f"{g}: {len(paths)} картинок", flush=True)
        for i in range(0, len(paths), args.batch):
            chunk, ims = [], []
            for x in paths[i:i + args.batch]:
                try:
                    ims.append(prep(Image.open(x).convert("RGB")))
                    chunk.append(x)
                except Exception:                                  # битая картинка — пропускаем
                    pass
            if not ims:
                continue
            with torch.no_grad():
                f = model.encode_image(torch.stack(ims).to(dev)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                pr = (100 * f @ t.T).softmax(-1)[:, 0].cpu().numpy()
            for x, pi in zip(chunk, pr):
                b = fire_boxes(x, args.fire_class)
                rows.append({"group": g, "image": str(x), "p_indoor": round(float(pi), 3),
                             "fire": int(bool(b)), "min_fire_area": round(min(b), 5) if b else ""})

    out = ROOT / "reports" / "data"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"scene_stats_{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# Помещение или улица: {name}", "",
             f"CLIP ViT-B-32 (laion2b), без обучения; «помещение» — p_indoor ≥ 0.5. Выборка: до {args.per_list} "
             f"картинок из каждого списка, seed {args.seed}. Маленький огонь — рамка < {SMALL:.0%} кадра.", "",
             "| список | картинок | помещение | с огнём | огонь в помещении | маленький огонь в помещении |",
             "|---|---|---|---|---|---|"]
    for g in groups:
        r = [x for x in rows if x["group"] == g]
        if not r:
            continue
        ind = np.array([x["p_indoor"] >= 0.5 for x in r])
        fire = np.array([x["fire"] == 1 for x in r])
        small = np.array([x["fire"] == 1 and x["min_fire_area"] != "" and x["min_fire_area"] < SMALL for x in r])
        n = len(r)
        lines.append(f"| {g} | {n} | {ind.mean():.0%} | {fire.mean():.0%} | {(ind & fire).sum()} ({(ind & fire).mean():.1%}) "
                     f"| {(ind & small).sum()} ({(ind & small).mean():.1%}) |")
    lines += ["", f"По картинкам — `reports/data/scene_stats_{name}.csv`. CLIP ошибается на неоднозначных кадрах "
              "(окно, навес, ночь) — доля приблизительная; спорные можно посмотреть глазами, сортируя по p_indoor."]
    (out / f"scene_stats_{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
