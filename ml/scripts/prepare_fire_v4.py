"""M1 v4: больше разного огня из FASDD_CV — прежде всего маленький огонь, на котором слабы v1–v3.

    python scripts/prepare_fire_v4.py      # -> data/processed/fire/v4/fasdd/{images,labels,train.txt,val.txt}

FASDD_CV (Wang et al., Geo-spatial Information Science 2024; Science Data Bank doi 10.57760/sciencedb.j00104.00103,
CC BY 4.0, в новых версиях CC BY-SA 4.0). Копия: HF seawsurf/fire_smoke_dataset_fasdd_cv (экспорт Roboflow,
картинки уменьшены до 640). Классы у них 0=fire 1=smoke -> у нас 0=smoke 1=fire.

Весь FASDD (95 тыс.) — это 4–5 ч обучения, поэтому берём подвыборку (seed 0):
  все картинки с маленьким огнём (самая маленькая рамка огня < 1% кадра) — до --small;
  остальной огонь (fire, bothFireAndSmoke) — --fire; только дым — --smoke; без огня и дыма — --null.
Только train/valid FASDD (их test не берём). Train/val у нас — по группам соседних номеров CV (15% в val).

Утечка (сначала по ВСЕМУ FASDD, потом подвыборка) — как в v3: ResNet-18 против кадров всех роликов задачи fire
(dev, test v1/v2 и новый test v3 = FIRESENSE) и картинок D-Fire test. cos >= 0.85 -> картинка выкидывается;
cos >= 0.90 к кадру ролика -> выкидываются и соседние номера того же вида (±25: соседние кадры того же видео).
Первый вариант (вся группа num//25 по всем видам) выкидывал 65 из 85 тыс. — номера в FASDD общие для 4 видов.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_fire_v3 import Embedder, embed_all, reference_images  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FASDD = ROOT / "data" / "raw" / "fasdd" / "FASDD_CV"
OUT = ROOT / "data" / "processed" / "fire" / "v4" / "fasdd"
CACHE = ROOT / "data" / "processed" / "fire" / "v4" / "embed_cache"   # кэш эмбеддингов для проверки утечки
REMAP = {"0": "1", "1": "0"}                      # FASDD 0=fire 1=smoke -> наш 0=smoke 1=fire


def fasdd_items() -> list[dict]:
    """Список FASDD с разметкой; чтение 85 тыс. файлов долгое -> кэш в CACHE/items.json."""
    import json

    cache = CACHE / "items.json"
    if cache.exists():
        out = json.loads(cache.read_text(encoding="utf-8"))
        for it in out:
            it["src"] = Path(it["src"])
        return out
    seen, out = set(), []
    for sp in ("train", "valid"):
        for e in sorted(os.scandir(FASDD / sp / "labels"), key=lambda e: e.name):
            stem = e.name[:-4]
            base = stem.split("_jpg")[0]                          # fire_CV005622
            if base in seen:                                      # одна копия на исходную картинку
                continue
            seen.add(base)
            lines, min_fire = [], 1.0
            for l in Path(e.path).read_text().splitlines():
                p = l.split()
                if len(p) >= 5 and p[0] in REMAP:
                    lines.append(" ".join([REMAP[p[0]]] + p[1:5]))
                    if p[0] == "0":
                        min_fire = min(min_fire, float(p[3]) * float(p[4]))
            kind = base.split("_")[0]                             # fire / smoke / bothFireAndSmoke / neitherFireNorSmoke
            num = int(re.search(r"(\d+)$", base).group(1))
            out.append({"src": FASDD / sp / "images" / f"{stem}.jpg", "name": f"fasdd_{base}", "num": num,
                        "group": f"fasdd-{kind}-{num // 25}", "labels": lines, "kind": kind, "min_fire": min_fire})
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([{**it, "src": str(it["src"])} for it in out]), encoding="utf-8")
    return out


def pick(items: list[dict], args) -> list[dict]:
    rng = random.Random(0)
    small = [i for i in items if i["min_fire"] < 0.01]
    fire = [i for i in items if i["kind"] in ("fire", "bothFireAndSmoke") and i["min_fire"] >= 0.01]
    smoke = [i for i in items if i["kind"] == "smoke"]
    null = [i for i in items if i["kind"] == "neitherFireNorSmoke" and not i["labels"]]
    out = []
    for pool, n in ((small, args.small), (fire, args.fire), (smoke, args.smoke), (null, args.null)):
        out += rng.sample(pool, min(n, len(pool)))
    print(f"FASDD: всего {len(items)}; мелкий огонь {len(small)}, остальной огонь {len(fire)}, "
          f"только дым {len(smoke)}, пустые {len(null)} -> берём {len(out)}")
    return out


def place(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)                                         # тот же диск: без копии байтов
    except OSError:
        shutil.copyfile(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", type=int, default=12000)
    ap.add_argument("--fire", type=int, default=7000)
    ap.add_argument("--smoke", type=int, default=5000)
    ap.add_argument("--null", type=int, default=6000)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--leak-cos", type=float, default=0.90, help="совпадение с кадром ролика -> выкинуть и соседей")
    ap.add_argument("--drop-cos", type=float, default=0.85, help="картинка с cos >= этого к эталону выкидывается")
    ap.add_argument("--video-window", type=int, default=25, help="± номеров FASDD вокруг совпадения с кадром ролика")
    args = ap.parse_args()

    # сначала утечка по ВСЕМУ FASDD (train+valid), потом подвыборка из чистого остатка:
    # в FASDD лежат D-Fire (и его test), кадры FURG и FIRESENSE — целыми диапазонами номеров
    pool = fasdd_items()
    emb = Embedder()
    # эмбеддинги кэшируются на диск кусками: оборвалось — следующий запуск продолжит с того же места
    CACHE.mkdir(parents=True, exist_ok=True)
    if (CACHE / "ref.npz").exists():
        z = np.load(CACHE / "ref.npz")
        ref_keys, ref = list(z["keys"]), z["feats"]
    else:
        ref_keys, ref = embed_all(emb, reference_images())
        np.savez(CACHE / "ref.npz", keys=np.array(ref_keys), feats=ref)
    print(f"эталон для проверки утечки: {len(ref_keys)} (ролики fire dev+test v1/v2/v3, D-Fire test)", flush=True)
    chunk, parts = 4096, []
    for c in range(0, len(pool), chunk):
        f = CACHE / f"cand_{c // chunk:03d}.npy"
        if not f.exists():
            _, x = embed_all(emb, ((i["name"], cv2.imread(str(i["src"]))) for i in pool[c:c + chunk]))
            np.save(f, x.astype(np.float16))
            print(f"  эмбеддинги FASDD: {min(c + chunk, len(pool))}/{len(pool)}", flush=True)
        parts.append(np.load(f).astype(np.float32))
    cand_keys, cand = [i["name"] for i in pool], np.concatenate(parts)
    best = np.zeros(len(cand_keys)); best_ref = [""] * len(cand_keys)
    for s in range(0, len(cand_keys), 1024):
        sim = cand[s:s + 1024] @ ref.T
        j = sim.argmax(1)
        best[s:s + 1024] = sim[np.arange(len(j)), j]
        for k, jj in enumerate(j):
            best_ref[s + k] = ref_keys[jj]
    # Правило утечки (первый вариант «вся группа num//25» выкидывал 65 из 85 тыс.: номера общие для 4 видов):
    # 1) любая картинка с cos >= --drop-cos к эталону — вон (копии D-Fire test — отдельные фото, соседей нет);
    # 2) совпала (cos >= --leak-cos) с КАДРОМ РОЛИКА (FURG, KMU, FIRESENSE) — вон и соседи того же вида
    #    в пределах ±--video-window номеров: соседние кадры того же видео, которые чуть менее похожи.
    print("самые похожие на dev/test (cos, картинка, эталон):")
    for i in np.argsort(-best)[:20]:
        print(f"  {best[i]:.3f}  {pool[i]['name'][:40]:40s}  {best_ref[i]}")
    video_hits = defaultdict(list)
    for i in np.where(best >= args.leak_cos)[0]:
        if not best_ref[i].startswith("dfire-test:"):
            video_hits[pool[i]["kind"]].append(pool[i]["num"])
    hits = {k: np.array(sorted(v)) for k, v in video_hits.items()}
    for i, it in enumerate(pool):
        it["cos"], it["ref"] = float(best[i]), best_ref[i]
        h = hits.get(it["kind"])
        near = False
        if h is not None and len(h):                              # ближайший номер совпадения того же вида
            j = np.searchsorted(h, it["num"])
            near = any(abs(it["num"] - h[k]) <= args.video_window for k in (j - 1, j) if 0 <= k < len(h))
        it["dropped"] = best[i] >= args.drop_cos or near
    src = lambda r: "dfire-test" if r.startswith("dfire") else r.split("@")[0].rsplit("-", 1)[0]  # noqa: E731
    hit_src = Counter(src(it["ref"]) for it in pool if it["cos"] >= args.drop_cos)
    n_drop = sum(it["dropped"] for it in pool)
    print(f"утечка: cos >= {args.drop_cos} — {sum(it['cos'] >= args.drop_cos for it in pool)} картинок "
          f"(по эталонам {dict(hit_src.most_common(8))}); с соседями кадров роликов выкидываем {n_drop} из {len(pool)}",
          flush=True)
    items = pick([i for i in pool if not i["dropped"]], args)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir()
    with (OUT / "leak_check.csv").open("w", encoding="utf-8") as f:
        f.write("cos,image,group,nearest_ref,dropped\n")
        for it in sorted(pool, key=lambda x: -x["cos"]):
            if it["cos"] < 0.80:
                break
            f.write(f"{it['cos']:.3f},{it['src']},{it['group']},{it['ref']},{int(it['dropped'])}\n")
    lists = {"train": [], "val": []}
    stats = defaultdict(Counter)
    for it in items:
        h = int(hashlib.sha256(f"0:{it['group']}".encode()).hexdigest()[:12], 16) / 16 ** 12
        split = "val" if h < args.val else "train"
        dst = OUT / "images" / f"{it['name']}.jpg"
        place(it["src"], dst)
        (OUT / "labels" / f"{it['name']}.txt").write_text("\n".join(it["labels"]) + ("\n" if it["labels"] else ""))
        lists[split].append(str(dst.resolve()))
        cls = {l.split()[0] for l in it["labels"]}
        stats[split]["картинок"] += 1
        stats[split]["с огнём"] += "1" in cls
        stats[split]["мелкий огонь"] += it["min_fire"] < 0.01
        stats[split]["с дымом"] += "0" in cls
        stats[split]["пустых"] += not cls
    for split, paths in lists.items():
        (OUT / f"{split}.txt").write_text("\n".join(sorted(paths)) + "\n", encoding="utf-8")
    (OUT / "SOURCE.txt").write_text(
        "FASDD_CV (Wang et al. 2024, doi 10.57760/sciencedb.j00104.00103), CC BY 4.0 (новые версии — CC BY-SA 4.0); "
        "копия https://huggingface.co/datasets/seawsurf/fire_smoke_dataset_fasdd_cv (FASDD_CV.zip, экспорт Roboflow, 640). "
        "Классы 0=fire 1=smoke -> 1/0.\n"
        f"Подвыборка seed 0: small {args.small}, fire {args.fire}, smoke {args.smoke}, null {args.null}; только train/valid FASDD.\n"
        f"Утечка: ResNet-18 к кадрам роликов fire dev/test v1-v3 и D-Fire test: cos >= {args.drop_cos} -> картинка "
        f"выкинута; cos >= {args.leak_cos} к кадру ролика -> выкинуты и соседи того же вида ±{args.video_window} "
        f"номеров (всего выкинуто {n_drop} из {len(pool)}).\n", encoding="utf-8")
    for split, s in stats.items():
        print(split, dict(s))


if __name__ == "__main__":
    main()
