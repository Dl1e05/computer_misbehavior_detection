"""M3 v7: нет ли в UBI-Fights тех же записей, что в SCF test и RWF val (все три собраны с YouTube).

Два признака совпадения (после training/fight/ubi_windows.py и ubi_windows.py --ref):
1. отпечатки кадров (dHash 64 бита без чёрных полос, 3 масштаба центра; расстояние кадров — минимум по 3x3
   парам масштабов): кадр клипа «совпал», если у видео UBI есть кадр на расстоянии <= HAM бит; пара (клип, видео UBI) — кандидат, если совпало >= MIN_FRAMES кадров клипа и >= 25%
   его кадров. Тёмные/пустые кадры (разброс яркости < MIN_STD) не сравниваем — они похожи у всех;
2. признаки Swin3D-T: косинус среднего окна клипа и лучшего окна видео UBI >= COS — только в список «посмотреть»
   (пересжатая копия — 0.98, обрезанная/с полосами — 0.81–0.92, чужие клипы — до 0.84: порог мягкий, решают глаза).

Кандидатов смотрим глазами (картинки «клип | UBI» в --out). Итог просмотра (03.12, FIGHT_M3_V3.md): совпадают
не только сами клипы, но и КАМЕРЫ — многие видео UBI сняты той же камерой, что клипы RWF val (одни и те же подборки
с YouTube). Доля совпадений по полосам косинуса: >= 0.85 — почти все, 0.78–0.85 — ~половина, 0.75–0.78 — ~13%,
0.72–0.75 — ~7%. Поэтому исключаем с запасом: все видео UBI с косинусом >= EXCLUDE_COS к любому клипу + пары по
отпечаткам, подтверждённые глазами (CONFIRMED). --write-exclude -> data/raw/ubi_fights/exclude.csv (видео UBI
целиком не берём в обучение).

    python scripts/check_ubi_leaks.py --out <папка для картинок>     # кандидаты + картинки
    python scripts/check_ubi_leaks.py --write-exclude                # только список исключений (быстро)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "fight"))

from ubi_windows import OUT, RAW, frames  # noqa: E402

HAM, MIN_FRAMES, MIN_STD, COS = 6, 3, 12.0, 0.85
EXCLUDE_COS = 0.72
# пары по отпечаткам, где кадры — та же запись/камера (просмотр 03.12); остальные пары по отпечаткам — тёмные/fisheye
# кадры разных мест (4–6 бит), не совпадения
CONFIRMED = {"ubi-f_25_1_2_0_0", "ubi-f_144_0_0_1_0", "ubi-f_145_1_1_1_0", "ubi-f_191_1_1_1_1",
             "ubi-n_281_0_0_1_0", "ubi-n_357_0_0_1_0"}


def popcount(a: np.ndarray) -> np.ndarray:
    return np.bitwise_count(a)


def frame_at(path: Path, t: float) -> np.ndarray | None:
    for i, (img, _) in enumerate(frames(path)):
        if i / 8 >= t - 1e-6:
            return img
    return None


def write_exclude() -> None:
    """Видео UBI с косинусом >= EXCLUDE_COS к любому клипу SCF test / RWF val + CONFIRMED -> exclude.csv."""
    ref = np.load(OUT / "ref.npz")
    rx = ref["x"] / (np.linalg.norm(ref["x"], axis=1, keepdims=True) + 1e-6)
    rows = []
    for p in sorted(OUT.glob("ubi-*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        d = np.load(p)
        c, best = -1, 0.0
        if len(d["x"]):
            ux = d["x"].astype(np.float32)
            ux /= np.linalg.norm(ux, axis=1, keepdims=True) + 1e-6
            sim = (rx @ ux.T).max(1)
            c, best = int(sim.argmax()), float(sim.max())
        if best >= EXCLUDE_COS or p.stem in CONFIRMED:
            reason = "hash+глаза" if p.stem in CONFIRMED else f"cos>={EXCLUDE_COS}"
            rows.append([p.stem, reason, str(ref["video_id"][c]) if c >= 0 else "", round(best, 4)])
    with (RAW / "exclude.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ubi_video", "reason", "ref_clip", "cos"])
        w.writerows(rows)
    nf = sum(r[0].startswith("ubi-f") for r in rows)
    print(f"исключено видео UBI: {len(rows)} (fight {nf}, normal {len(rows) - nf}) -> {(RAW / 'exclude.csv').relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="папка для картинок кандидатов")
    ap.add_argument("--write-exclude", action="store_true", help="только записать exclude.csv")
    ap.add_argument("--show", type=int, default=40, help="сколько лучших пар по косинусу показать")
    args = ap.parse_args()
    if args.write_exclude:
        write_exclude()
        return
    if not args.out:
        ap.error("--out или --write-exclude")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = np.load(OUT / "ref.npz")
    keep = ref["hs"] >= MIN_STD
    rh, rid, rt = ref["h"][keep], ref["hid"][keep], ref["ht"][keep]
    rx = ref["x"] / (np.linalg.norm(ref["x"], axis=1, keepdims=True) + 1e-6)
    n_ref_frames = np.bincount(ref["hid"], minlength=len(ref["video_id"]))
    ubi = sorted(p for p in OUT.glob("ubi-*.npz") if not p.name.endswith(".tmp.npz"))
    print(f"клипов SCF+RWF val: {len(ref['video_id'])}, видео UBI: {len(ubi)}", flush=True)

    hits, cos_rows = [], []
    for p in ubi:
        d = np.load(p)
        ok = d["hs"] >= MIN_STD
        uh, ut = d["h"][ok], d["ht"][ok]
        if len(uh):
            best = np.full(len(rh), 65, np.int64)
            arg = np.zeros(len(rh), np.int64)
            for i in range(0, len(uh), 512):                            # min расстояние каждого кадра клипов
                dist = popcount(rh[:, None, :, None] ^ uh[None, i:i + 512, None, :]).min((2, 3)).astype(np.int64)
                j = dist.argmin(1)
                m = dist[np.arange(len(rh)), j]
                better = m < best
                best[better], arg[better] = m[better], j[better] + i
            match = best <= HAM
            for c in np.unique(rid[match]):
                sel = match & (rid == c)
                k = int(sel.sum())
                if k >= MIN_FRAMES and k >= 0.25 * n_ref_frames[c]:
                    f = np.flatnonzero(sel)[0]
                    hits.append((str(ref["video_id"][c]), p.stem, k, int(n_ref_frames[c]), int(best[sel].min()),
                                 float(rt[f]), float(ut[arg[f]])))
        if len(d["x"]):
            ux = d["x"].astype(np.float32)
            ux /= np.linalg.norm(ux, axis=1, keepdims=True) + 1e-6
            sim = rx @ ux.T
            j = sim.argmax(1)
            for c in np.flatnonzero(sim.max(1) >= COS):
                cos_rows.append((float(sim[c, j[c]]), str(ref["video_id"][c]), p.stem, float(d["t"][j[c]])))

    rep = ROOT / "reports" / "eval" / "fight_ubi_leaks.csv"
    with rep.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "ref_clip", "ubi_video", "frames_matched", "ref_frames", "min_ham_or_cos", "t_ref", "t_ubi"])
        w.writerows(["hash", *h] for h in hits)
        w.writerows(["cos", r, u, "", "", round(c, 4), "", t] for c, r, u, t in sorted(cos_rows, reverse=True))
    print(f"по отпечаткам — пар-кандидатов: {len(hits)}; по признакам (cos >= {COS}): {len(cos_rows)} -> "
          f"{rep.relative_to(ROOT)}", flush=True)

    files = dict(zip(ref["video_id"], ref["path"]))
    ubi_file = {f"ubi-{q.stem.lower()}": q for k in ("fight", "normal") for q in (RAW / k).glob("*.mp4")}
    show = [(r, u, tr, tu, f"hash{k}of{n}_ham{hm}") for r, u, k, n, hm, tr, tu in hits]
    show += [(r, u, 1.0, t, f"cos{c:.3f}") for c, r, u, t in sorted(cos_rows, reverse=True)[:args.show]]
    for n, (r, u, tr, tu, tag) in enumerate(show):
        if u not in ubi_file:
            continue
        a, b = frame_at(ROOT / files[r], tr), frame_at(ubi_file[u], tu)
        if a is not None and b is not None:
            cv2.imwrite(str(out / f"{n:03d}_{tag}_{r}__{u}.jpg"), cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_RGB2BGR))
    print(f"картинок: {len(show)} -> {out}")


if __name__ == "__main__":
    main()
