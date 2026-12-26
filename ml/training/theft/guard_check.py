"""Порча камеры поверх записей MEVA dev: не «крадёт» ли правило вещи (reports/eval/OBJECTS_V2.md). Рамки из кэша, без видеокарты.

    python training/theft/guard_check.py --jobs 4

Каждые 40 с на 8 с камеру закрывают, засвечивают, размывают или поворачивают; рамок при этом нет, при повороте они сдвинуты.
Всё это нарисовано, краж в таких роликах не прибавляется: лишние события против чистой записи — ошибки правила.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import replay as R

EVERY, HOLD, KINDS = 40.0, 8.0, ("covered", "glare", "defocused", "moved")


def kind_at(t: float) -> str | None:
    n = int(t // EVERY)
    return KINDS[(n - 1) % 4] if n >= 1 and t % EVERY < HOLD else None


def spoil(im: np.ndarray, kind: str) -> np.ndarray:
    h, w = im.shape[:2]
    if kind == "defocused":
        return cv2.resize(cv2.GaussianBlur(cv2.resize(im, (w // 4, h // 4)), (0, 0), w / 400), (w, h))
    if kind == "moved":
        return np.roll(im, (h // 4, w // 3), (0, 1))
    return np.full_like(im, 28 if kind == "covered" else 255)


def one(job: tuple) -> dict[str, list]:
    path, tag, variants, app = job
    real_frames, real_load = R.frames, np.load
    z = dict(real_load(R.TRACE / tag / f"{path.stem}.npz"))
    step = int(z["step"])
    h, w = next(real_frames(path))[1].shape[:2]
    for key, num, every in (("pb", "pn", 1), ("ob", "on", step)):
        parts = np.split(z[key], np.cumsum(z[num])[:-1])
        for i, b in enumerate(parts):
            k = kind_at(float(z["ts"][min(i * every, len(z["ts"]) - 1)]))
            if k == "moved":
                b = b + np.array([w // 3, h // 4, w // 3, h // 4, 0, 0], b.dtype)
                parts[i] = b[(b[:, 2] < w) & (b[:, 3] < h)]
            elif k:
                parts[i] = b[:0]
        z[key], z[num] = np.concatenate(parts), np.array([len(p) for p in parts])
    out = {}
    clean, _, _ = R.replay(path, tag, variants, app)
    R.frames = lambda p: ((t, spoil(im, kind_at(t)) if kind_at(t) else im) for t, im in real_frames(p))
    R.np.load = lambda *_a, **_k: z
    try:
        bad, _, pause = R.replay(path, tag, variants, app)
    finally:
        R.frames, R.np.load = real_frames, real_load
    for v in variants:
        n = v["name"]
        out[n] = [len(clean[n]), len(bad[n]), [(e["t"], e["cls"]) for e in bad[n]], pause.get(n)]
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--clips", type=int, default=12, help="ролики с наибольшим числом рамок вещей")
    args = ap.parse_args()
    app = R.yaml.safe_load((R.ROOT / "configs/app.yaml").read_text(encoding="utf-8"))
    V = [v for v in json.loads((R.ROOT / "training/theft/variants_guard.json").read_text(encoding="utf-8")) if v["name"] != "equip_guard_l60"]
    files = sorted(R.clips("meva_dev") + R.clips("theft_dev"),
                   key=lambda p: -len(np.load(R.TRACE / "x1280" / f"{p.stem}.npz")["ob"]))[:args.clips]
    with ProcessPoolExecutor(args.jobs, initializer=R._quiet) as pool:
        got = list(pool.map(one, [(p, "x1280", V, app) for p in files]))
    rep = {"ролики": [p.stem for p in files], "порч": sum(kind_at(t) is not None and kind_at(t - 1) is None for _ in files for t in range(1, 300))}
    for v in V:
        n = v["name"]
        rep[n] = {"событий на чистой записи": sum(g[n][0] for g in got), "с порчей": sum(g[n][1] for g in got),
                  "события": {p.stem: g[n][2] for p, g in zip(files, got) if g[n][2]}}
        print(f"{n:14s} событий: чистая запись {rep[n]['событий на чистой записи']}, с порчей {rep[n]['с порчей']}", flush=True)
    print("порч камеры:", rep["порч"])
    (R.ROOT / "reports/eval/objects_guard_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
