"""Узнаёт ли внешность хозяина вещи: OSNet против цвета одежды (reports/eval/REID_V1.md). Видеокарта не нужна.

    python training/theft/reid_eval.py prep --jobs 3      # список роликов, вырезки людей по разметке MEVA -> runs/reid/
    python training/theft/reid_eval.py embed --model osnet_x1_0      # признаки; так же osnet_ain_x1_0, можно параллельно
    python training/theft/reid_eval.py run                # сторож утечек, пары свой/чужой, порог на школе, проверка на автовокзале

Модели — training/theft/osnet/ и src/vision/inference/osnet_ain.py (Kaiyang Zhou, MIT), веса weights/reid/ с huggingface.co/kaiyangzhou/osnet, обучены на MSMT17.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse
import csv
import json
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]
MEVA, RUNS, LIST = ROOT / "data/raw/meva", ROOT / "runs/reid", ROOT / "data/splits/reid_meva.csv"
ROLE = {"G299": "tune", "G330": "tune", "G331": "check", "G508": "check"}     # школа — порог, автовокзал — проверка
# сторож утечек 25.12: по кадрам похожи на ролик проверки (0.858) — порог по ним не выбираем
DROP = {"meva-2018-03-09.10-15-00.school.G330",
        "meva-2018-03-11.13-55-00.school.G330",
        "meva-2018-03-11.14-15-00.school.G330",
        "meva-2018-03-11.16-35-00.school.G330",
        "meva-2018-03-11.17-10-00.school.G330",
        "meva-2018-03-11.17-15-00.school.G330",
        "meva-2018-03-11.17-20-00.school.G330",
        "meva-2018-03-11.17-25-00.school.G330",
        "meva-2018-03-12.10-05-00.school.G330",
        "meva-2018-03-12.10-45-00.school.G330",
        "meva-2018-03-12.10-50-00.school.G330"}
SRC_FPS, STEP_S, GAP_S, PER_TRACK, MIN_H = 30.0, 10.0, 20.0, 8, 60
GEOM = re.compile(r"'g0': '([\d. -]+)'.*?'id1': (\d+).*?'ts0': (\d+)")
MODELS = {"osnet_x1_0": "weights/reid/osnet_x1_0_msmt17.pt", "osnet_ain_x1_0": "weights/reid/1.0.0/model.pt"}


def clips() -> list[dict]:
    ann = {}
    for g in (MEVA / "ann_repo/annotation").rglob("*.geom.yml"):
        q = g.name.split(".")
        ann[(q[0], q[1], q[-3])] = g
    out = []
    for d in ("dev", "theft", "mine", "mine2"):
        for v in sorted((MEVA / d).glob("*.mp4")):
            q = v.stem.split(".")
            if q[-1] in ROLE and (q[0], q[1], q[-1]) in ann:
                out.append({"video_id": f"meva-{v.stem}", "file": v.relative_to(ROOT).as_posix(), "cam": q[-1],
                            "role": "drop" if f"meva-{v.stem}" in DROP else ROLE[q[-1]], "geom": ann[(q[0], q[1], q[-1])].relative_to(ROOT).as_posix()})
    return out


def cut(c: dict) -> dict:
    """Вырезки людей ролика и какие треки видны одновременно."""
    geom = ROOT / c["geom"]
    types = geom.with_name(geom.name.replace(".geom.yml", ".types.yml")).read_text(encoding="utf-8")
    people = {int(re.search(r"'id1': (\d+)", ln).group(1)) for ln in types.splitlines() if "'person'" in ln}
    tr: dict[int, dict[int, list]] = defaultdict(dict)
    for m in GEOM.finditer(geom.read_text(encoding="utf-8")):
        if int(m[2]) in people:
            tr[int(m[2])][int(m[3])] = [float(v) for v in m[1].split()]
    cap = cv2.VideoCapture(str(ROOT / c["file"]))
    fps, w, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_WIDTH), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    k, need = w / 1920.0, defaultdict(list)                      # разметка — в пикселях 1920x1080
    for t, fr in tr.items():
        last, got = -1e9, 0
        for f in sorted(fr):
            b = [v * k for v in fr[f]]
            if f / SRC_FPS - last >= STEP_S and got < PER_TRACK and b[3] - b[1] >= MIN_H and round(f / SRC_FPS * fps) < n:
                need[round(f / SRC_FPS * fps)].append((t, f / SRC_FPS, b))
                last, got = f / SRC_FPS, got + 1
    out, i, stem = [], 0, Path(c["file"]).stem
    end = max(need, default=-1)
    while i <= end and cap.grab():
        if i in need:
            ok, im = cap.retrieve()
            for t, s, b in need[i] if ok else []:
                x1, y1, x2, y2 = (max(0, int(v)) for v in b)
                crop = im[y1:y2, x1:x2]
                if crop.shape[0] >= MIN_H * 0.8 and crop.shape[1] >= 12:
                    name = f"{stem}_{t}_{s:.0f}.png"
                    cv2.imwrite(str(RUNS / "crops" / name), crop)
                    out.append({"img": name, "track": t, "t": s})
        i += 1
    both, twice = together(tr)
    return {"clip": c["video_id"], "role": c["role"], "cam": c["cam"], "crops": out, "together": both, "twice": twice}


def together(tr: dict[int, dict[int, list]]) -> tuple[list, int]:
    """Пары треков, которые видны одновременно и нигде не накладываются: это точно разные люди.

    Одного человека в MEVA бывает обводят дважды (по треку на действие) — такие пары накладываются, их считаем отдельно."""
    at: dict[int, list] = defaultdict(list)
    for t, fr in tr.items():
        for f, b in fr.items():
            if f % 15 == 0:                                       # дважды в секунду хватает
                at[f].append((t, b))
    seen, clash = set(), set()
    for people in at.values():
        ids, B = [t for t, _ in people], np.array([b for _, b in people])
        w = np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0])
        h = np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1])
        hit = (w > 0) & (h > 0)
        for i, j in zip(*np.triu_indices(len(ids), 1)):
            key = (min(ids[i], ids[j]), max(ids[i], ids[j]))
            (clash if hit[i, j] else seen).add(key)
    return sorted(map(list, seen - clash)), len(clash)


def cmd_prep(jobs: int) -> None:
    (RUNS / "crops").mkdir(parents=True, exist_ok=True)
    cl = clips()
    with LIST.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["video_id", "file", "cam", "role", "geom"])
        w.writeheader()
        w.writerows(cl)
    with ProcessPoolExecutor(jobs) as pool:
        got = list(pool.map(cut, cl))
    (RUNS / "crops.json").write_text(json.dumps(got), encoding="utf-8")
    for r in ("tune", "check"):
        g = [x for x in got if x["role"] == r]
        print(f"{r}: роликов {len(g)}, вырезок {sum(len(x['crops']) for x in g)}, людей-треков "
              f"{sum(len({c['track'] for c in x['crops']}) for x in g)}")


def pairs(got: list[dict], role: str, seed: int = 0, cap: int = 40) -> list[tuple[str, str, int]]:
    """(вырезка, вырезка, свой?) — до 3 пар «свой» на трек и по одной на пару людей; с ролика не больше cap тех и других."""
    rng, out = random.Random(seed), []
    for g in got:
        if g["role"] != role:
            continue
        by = defaultdict(list)
        for c in g["crops"]:
            by[c["track"]].append(c)
        own = []
        for cs in by.values():
            far = [(a["img"], b["img"], 1) for a, b in combinations(cs, 2) if abs(a["t"] - b["t"]) >= GAP_S]
            own += rng.sample(far, min(3, len(far)))
        other = [(rng.choice(by[a])["img"], rng.choice(by[b])["img"], 0) for a, b in g["together"] if by.get(a) and by.get(b)]
        out += rng.sample(own, min(cap, len(own))) + rng.sample(other, min(cap, len(other)))
    return out


def embed(name: str, imgs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float]:
    import torch
    torch.set_num_threads(6)
    torch.set_flush_denormal(True)                              # без этого на процессоре в 8 раз медленнее
    from osnet import osnet
    from vision.inference.osnet_ain import osnet_ain_x1_0
    model = osnet_ain_x1_0() if name == "osnet_ain_x1_0" else osnet.osnet_x1_0(num_classes=1, pretrained=False)
    d = torch.load(ROOT / MODELS[name], map_location="cpu", weights_only=True)
    d = {k.removeprefix("module."): v for k, v in d.get("state_dict", d).items() if "classifier" not in k}
    miss = model.load_state_dict(d, strict=False)
    assert not miss.unexpected_keys and all("classifier" in k for k in miss.missing_keys), miss
    model.eval()
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    keys, out, t0 = list(imgs), {}, time.time()
    with torch.inference_mode():
        for i in range(0, len(keys), 32):
            x = np.stack([(cv2.cvtColor(cv2.resize(imgs[k], (128, 256)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std
                          for k in keys[i:i + 32]]).transpose(0, 3, 1, 2)
            f = torch.nn.functional.normalize(model(torch.from_numpy(x))).numpy()
            out.update(zip(keys[i:i + 32], f))
    return out, 1000 * (time.time() - t0) / max(len(keys), 1)


def auc(s: np.ndarray, y: np.ndarray) -> float:
    r = np.argsort(np.argsort(s)) + 1.0
    p = y.sum()
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def crops_in_use() -> tuple[dict, dict[str, np.ndarray]]:
    got = json.loads((RUNS / "crops.json").read_text(encoding="utf-8"))
    P = {"tune": pairs(got, "tune", cap=20), "check": pairs(got, "check")}      # на школе роликов вчетверо больше
    use = sorted({x for p in P.values() for a, b, _ in p for x in (a, b)})
    return P, {k: cv2.imread(str(RUNS / "crops" / k)) for k in use}


def cmd_embed(name: str) -> None:
    _, imgs = crops_in_use()
    e, ms = embed(name, imgs)
    np.savez(RUNS / f"{name}.npz", names=np.array(list(e)), f=np.stack(list(e.values())), ms=ms)
    print(name, len(e), f"{ms:.0f} мс на человека")


def cmd_run() -> None:
    from vision.eval.leakguard import guard
    from vision.rules import RULES  # noqa: F401  (порядок импорта)
    from vision.analytics.objects import appearance
    guard("reid-v1", kind="dev", select=["data/splits/reid_meva.csv[role=tune]"], check=["data/splits/reid_meva.csv[role=check]"],
          parents=["osnet-msmt17"])
    P, imgs = crops_in_use()
    hist = {k: appearance(im, (0, 0, im.shape[1], im.shape[0])) for k, im in imgs.items()}
    sim = {"цвет одежды": lambda a, b: 1.0 - cv2.compareHist(hist[a], hist[b], cv2.HISTCMP_BHATTACHARYYA)}
    ms = {}
    for m in MODELS:
        z = np.load(RUNS / f"{m}.npz")
        e, ms[m] = dict(zip(z["names"].tolist(), z["f"])), float(z["ms"])
        assert set(e) >= set(imgs), "сначала embed"
        sim[m] = lambda a, b, e=e: float(e[a] @ e[b])
    y = {r: np.array([p[2] for p in P[r]]) for r in P}
    S = {n: {r: np.array([f(a, b) for a, b, _ in P[r]]) for r in P} for n, f in sim.items()}
    rate = lambda s, y, thr: (float((s[y == 1] > thr).mean()), float((s[y == 0] > thr).mean()))  # noqa: E731
    rep = {"пар": {r: {"свой": int(y[r].sum()), "чужой": int((y[r] == 0).sum())} for r in P}, "мс на человека": ms, "модели": {}}
    print(rep["пар"], {k: round(v, 1) for k, v in ms.items()})
    for n in S:
        neg = np.sort(S[n]["tune"][y["tune"] == 0])
        thr = {"подобран": float(neg[int(np.ceil(0.95 * len(neg))) - 1])}
        if n == "цвет одежды":
            thr["рабочий 0.2"] = 0.8
        for what, t in thr.items():
            row = {"порог": round(t, 3)}
            for r in P:
                own, other = rate(S[n][r], y[r], t)
                row[r] = {"AUC": round(auc(S[n][r], y[r]), 3), "узнал своего": round(own, 3), "принял чужого": round(other, 3)}
            rep["модели"][f"{n}, {what}"] = row
            print(f"{n + ', ' + what:28s} порог {t:.3f} | " + " | ".join(
                f"{r}: AUC {row[r]['AUC']:.3f}, своего {row[r]['узнал своего']:.0%}, чужого {row[r]['принял чужого']:.0%}" for r in P))
    (ROOT / "reports/eval/reid_v1.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "embed", "run"])
    ap.add_argument("--model", choices=list(MODELS), default="osnet_x1_0")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    {"prep": lambda: cmd_prep(a.jobs), "embed": lambda: cmd_embed(a.model), "run": cmd_run}[a.cmd]()
