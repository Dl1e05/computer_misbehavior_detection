"""STRIKE_V1, рецепт 3: 3D-точки NTU RGB+D 60/120 прямо из zip -> один массив. Архив не распаковываем.

    python training/strike/ntu3d.py --dir D:/Загрузки
Выход: data/processed/strike/ntu3d/{xyz.npy (кадры, 25, 3) float16, 15 кадр/с; index.npz: vid, start, len, body}.
Условия NTU: только учёба и наука, данные и веса не публиковать (docs/SOURCES.txt).
"""
from __future__ import annotations

import argparse
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/strike/ntu3d"
NAME = re.compile(r"(S\d{3}C(\d{3})P\d{3}R\d{3}A(\d{3}))\.skeleton$")
STRIKE = (24, 50, 51, 102, 106)
SKIP = (7, 52, 63, 65, 107, 108, 111)              # спорные: ни удар, ни «не удар»
PAIR = {*range(50, 61), *range(106, 121)}          # действия двоих: берём обоих


def parse(text: str) -> dict[str, tuple[list, list]]:
    """-> {id тела: ([кадр], [точки (25, 3)])}."""
    it = iter(text.split("\n"))
    out: dict[str, tuple[list, list]] = {}
    for f in range(int(next(it))):
        for _ in range(int(next(it))):
            b = next(it).split()[0]
            pts = [next(it).split(" ", 3)[:3] for _ in range(int(next(it)))]
            if len(pts) == 25:
                fr, xs = out.setdefault(b, ([], []))
                fr.append(f), xs.append(pts)
    return out


def bodies(text: str, pair: bool) -> list[np.ndarray]:
    """Настоящие люди ролика: видны >= 0.8 с, выше, чем шире (Kinect иногда находит «тело» в мебели); больше всех движутся — первыми."""
    good = []
    for fr, xs in parse(text).values():
        if len(fr) < 24:
            continue
        x, fr = np.asarray(xs, np.float32), np.asarray(fr)
        size = np.ptp(x, axis=1)                                  # (кадры, 3)
        if np.median(size[:, 1]) < 0.6 or np.median(size[:, 0]) > np.median(size[:, 1]) * 1.2 or not np.isfinite(x).all():
            continue
        t = np.arange(fr[0], fr[-1] + 1, 2)                       # 30 -> 15 кадр/с, короткие пропуски — прямой линией
        j = np.clip(np.searchsorted(fr, t), 1, len(fr) - 1)
        a = ((t - fr[j - 1]) / (fr[j] - fr[j - 1]))[:, None, None].clip(0, 1)
        good.append((float(x.std(0).sum()), (x[j - 1] * (1 - a) + x[j] * a).astype(np.float16)))
    good.sort(key=lambda g: -g[0])
    return [x for _, x in good[:2 if pair else 1]]


def work(job):
    path, names = job
    out = []
    with zipfile.ZipFile(path) as z:
        for vid, act, n in names:
            out += [(vid, i, x) for i, x in enumerate(bodies(z.read(n).decode(), act in PAIR))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    jobs, total = [], 0
    for path in sorted(Path(a.dir).glob("nturgbd_skeletons_s*.zip")):
        with zipfile.ZipFile(path) as z:
            names = [(m[1], int(m[3]), n) for n in z.namelist() if (m := NAME.search(n))
                     and int(m[3]) not in SKIP and (int(m[3]) in STRIKE or m[2] == "001")]
        names = names[:a.limit or None]
        total += len(names)
        jobs += [(path, names[i:i + 200]) for i in range(0, len(names), 200)]
    t0, V, B, X = time.time(), [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for n, part in enumerate(ex.map(work, jobs), 1):
            for vid, i, x in part:
                V.append(vid), B.append(i), X.append(x)
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)}  {time.time() - t0:.0f} с", flush=True)
    ln = np.array([len(x) for x in X])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "xyz.npy", np.concatenate(X))
    np.savez(OUT / "index.npz", vid=np.array(V), body=np.array(B), len=ln, start=np.r_[0, ln.cumsum()[:-1]])
    print(f"роликов {total}, с человеком {len(set(V))}, людей {len(V)}, кадров {ln.sum()}, {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
