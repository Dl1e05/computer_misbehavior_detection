"""v9: сверка кадров — нет ли записей проверки (dev и test) в обучении 1.0.0, v7, c2 и в новых источниках v9.

    python training/fire/v9/leaks.py embed <группа ...>   # признаки ResNet-18 на диск (CPU); без имён — все
    python training/fire/v9/leaks.py report               # пары cos >= COS, листы для просмотра глазами
Test-дни MmodalFire не открываем: комната и камера те же, что в dev-дни, поэтому сверяем dev-дни.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "v8")]
import mine as M  # noqa: E402

ROOT, RAW = M.ROOT, M.RAW
OUT = ROOT / "data/processed/fire/v9/leaks"
COS = 0.84             # пары просмотрены глазами 25.12: одна камера — от 0.85, ниже 0.85 — все разные
CHECK = ("ucf_normal", "safer_test", "mmodal")            # то, на чём проверяем
DEV = ("dev8", "old_dev", "hf_val")                       # то, по чему выбираем
OLD = ("dfire", "homefire", "hardneg", "ubi_mine", "rwf", "urfall", "meva_mine")   # на этом уже учились 1.0.0, v5, v7, c2


def trim(im: np.ndarray) -> np.ndarray:
    """Обрезать чёрные и белые поля (UBI хранит вертикальные ролики с белыми полями)."""
    g = im.astype(np.int16)
    for ax in (0, 1):
        m = g.mean(axis=(1 - ax, 2))
        lo, hi = np.percentile(g, 8, axis=(1 - ax, 2)), np.percentile(g, 92, axis=(1 - ax, 2))
        ok = np.where(~((hi < 24) | (lo > 245)) & (m >= 0))[0]
        if len(ok) > 20:
            g = g[ok[0]:ok[-1] + 1] if ax == 0 else g[:, ok[0]:ok[-1] + 1]
    return g.astype(np.uint8)


def items(g: str) -> list[tuple[str, int]]:
    """(файл, кадров): видео — 5 кадров на ролик (короткие — 2), картинка — 0."""
    F = ROOT / "data/processed/fire"
    lines = lambda p: [x for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]  # noqa: E731
    man = lambda f: [r["file"] for r in csv.DictReader((ROOT / "data/manifest.csv").open(encoding="utf-8")) if f(r)]  # noqa: E731
    if g == "ucf_normal":
        return [(str(p), 5) for p in sorted(RAW.glob("ucf_crime/UCF_Crimes/Videos/Testing_Normal*/*.mp4"))]
    if g == "ucf_other":
        return [(str(p), 5) for p in sorted(RAW.glob("ucf_crime/UCF_Crimes/Videos/*/*.mp4")) if "Normal" not in p.parent.name]
    if g == "safer_test":
        return [(str(p), 5) for p in sorted(RAW.glob("safer/raw/SAFER-Activites-Test-Dataset/Videos/*.mp4"))]
    if g == "mmodal":
        return [(str(p), 5) for p in sorted(RAW.glob("mmodalfire/x/orig/Video/*.mp4")) if int(p.stem.split("_")[-1]) <= 14000000]
    if g in ("dev8", "old_dev"):
        from cache import video_list
        return [(v["file"], 5) for v in video_list() if v["set"] == {"dev8": "dev8", "old_dev": "old"}[g]]
    if g == "hf_val":
        return [(x, 0) for x in lines(F / "v5/homefire/val.txt")]
    if g == "dfire":
        return [(x, 0) for part in ("train", "val") for x in lines(F / f"v1/{part}.txt")]
    if g == "homefire":
        return [(x, 0) for x in lines(F / "v5/homefire/train.txt")]
    if g == "hardneg":
        return [(x, 0) for v in ("v6", "v7") for part in ("train", "val") for x in lines(F / f"{v}/hardneg/{part}.txt")] + \
               [(x, 0) for part in ("train", "val") for x in lines(F / f"v2/rwf_neg/{part}.txt")]
    if g == "ubi_mine":
        return [(r["file"], 5) for r in csv.DictReader((HERE.parent / "v8/videos_ubi.csv").open(encoding="utf-8")) if r["set"] == "mine"]
    if g == "rwf":
        return [(f, 2) for f in man(lambda r: r["source"] == "rwf2000" and r["split"] == "dev")]
    if g == "urfall":
        return [(f, 2) for f in man(lambda r: r["source"] == "urfall" and r["split"] == "dev")]
    if g == "meva_mine":
        a = [r["file"] for r in csv.DictReader((RAW / "meva/selection.csv").open(encoding="utf-8")) if r["role"] == "mine"]
        return [(f, 3) for f in a + [r["file"] for r in csv.DictReader((RAW / "meva/selection_mine2.csv").open(encoding="utf-8"))]]
    if g in ("flame", "ifs"):
        ps = sorted((RAW / {"flame": "flame_barman", "ifs": "ifiresmoke"}[g]).rglob("*.jpg"))
        return [(str(ps[i]), 0) for i in np.random.default_rng(0).permutation(len(ps))[:5000]]     # те же, что mine.flames
    if g in ("bus", "airtlab", "scf", "youtube", "le2i", "gmdcsa24", "hare"):
        return [(v[0], 5 if g == "youtube" else 2) for v in M.vids(g)]
    raise SystemExit(g)


GROUPS = {"mmodal": 1, "safer_test": 1, "ucf_normal": 1, "ucf_other": 1, "hardneg": 1, "ubi_mine": 1, "urfall": 1, "meva_mine": 1, "rwf": 1,
          "homefire": 1, "youtube": 1, "scf": 1, "le2i": 1, "gmdcsa24": 1, "hare": 1, "bus": 1, "airtlab": 1, "ifs": 1, "flame": 1, "dfire": 1, "dev8": 1, "old_dev": 1, "hf_val": 1}


def read(f: str, n: int):
    p = f if Path(f).is_absolute() else str(ROOT / f)
    if not n:
        im = cv2.imread(p)
        return [] if im is None else [(0, trim(im))]
    cap, out = cv2.VideoCapture(p), []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for k in range(n):
        i = int(total * (k + 0.5) / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if ok:
            out.append((i, trim(im)))
    cap.release()
    return out


def embed(names: list[str]) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from vision.eval.leaks import Embedder
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    emb = Embedder()
    with ThreadPoolExecutor(4) as pool:
        for g in names or list(GROUPS):
            if (OUT / f"{g}.npz").exists():
                continue
            it, F, own, fr = items(g), [], [], []
            for a in range(0, len(it), 32):
                res = list(pool.map(lambda x: read(*x), it[a:a + 32]))
                ims = [im for r in res for _, im in r]
                own += [a + i for i, r in enumerate(res) for _ in r]
                fr += [k for r in res for k, _ in r]
                if ims:
                    F.append(emb(ims))
            np.savez(OUT / f"{g}.npz", F=np.concatenate(F).astype(np.float32), own=np.array(own), fr=np.array(fr), files=np.array([x[0] for x in it]))
            print(g, "файлов", len(it), "прочитано", len(set(own)), "кадров", len(own), flush=True)


def report() -> None:
    """Печатает совпадения, пишет skip.txt (что выкинуть из новых источников) и pairs.json (что смотреть глазами)."""
    L = {g: np.load(OUT / f"{g}.npz") for g in GROUPS}                  # нет признаков — ошибка, а не тихий пропуск
    skip, pairs = set(), []
    # записи проверки, похожие на уже использованное обучение: по ним 1.0.0, v7 и v8 выглядят лучше, чем есть
    clean = {}
    meas = set((ROOT / "data/splits/fire_rwf_measure_v2.txt").read_text(encoding="utf-8").split())
    mf = {r["file"] for r in csv.DictReader((ROOT / "data/manifest.csv").open(encoding="utf-8")) if r["video_id"] in meas}
    for q in CHECK + DEV:
        Q, worst = L[q], np.zeros(len(L[q]["files"]))
        for g in OLD + (DEV if q == "ucf_normal" else ()):
            use = np.array([g != "rwf" or str(L[g]["files"][o]) not in mf for o in L[g]["own"]])      # measure в обучение не шёл
            S = Q["F"] @ L[g]["F"][use].T
            np.maximum.at(worst, Q["own"], S.max(1))
        if q == "safer_test":
            worst[:] = 0                               # совпали только чёрные кадры и чужие комнаты (просмотрено 25.12)
        clean[q] = sorted(str(f).replace("\\", "/").rsplit("/", 1)[-1] for f, w in zip(Q["files"], worst) if w < COS)
        print(f"проверка {q:10}: чистых {len(clean[q])} из {len(worst)}")
    (HERE / "clean.json").write_text(json.dumps(clean, ensure_ascii=False, indent=0), encoding="utf-8")
    for g in [x for x in GROUPS if x not in CHECK + DEV]:
        T, line = L[g], []
        for q in CHECK + DEV:
            Q = L[q]
            S = T["F"] @ Q["F"].T
            best, arg = S.max(1), S.argmax(1)
            hit = {}
            for i in np.argsort(-best)[:3000]:
                o = int(T["own"][i])
                if o in hit or (best[i] < COS and len(hit) >= 4):
                    continue
                hit[o] = (round(float(best[i]), 3), g, str(T["files"][o]), int(T["fr"][i]), q, str(Q["files"][Q["own"][arg[i]]]), int(Q["fr"][arg[i]]))
            pairs += sorted(hit.values(), reverse=True)[:40]
            bad = {int(o) for o in T["own"][best >= COS]}
            if g not in OLD:
                skip |= {Path(str(T["files"][o])).name for o in bad}
            line.append(f"{q} {best.max():.2f}/{len(bad)}")
        print(f"{'учились ' if g in OLD else 'новое   '}{g:10} из {len(T['files']):5} | макс/похожих: " + "; ".join(line), flush=True)
    (HERE / "skip.txt").write_text("\n".join(sorted(skip)) + "\n", encoding="utf-8")
    (OUT / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    print("из новых источников выкинуть файлов:", len(skip))


if __name__ == "__main__":
    embed(sys.argv[2:]) if sys.argv[1] == "embed" else report()
