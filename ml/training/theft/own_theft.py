"""Свои ролики из лекционного класса (reports/eval/OWN_THEFT_V1.md). Видеокарта не нужна.

    python training/theft/own_theft.py trace --part 0/3      # рамки людей и вещей на процессоре, части независимы
    python training/theft/own_theft.py run                   # правило краж: зачётный прогон и справки, вещи на размеченных кадрах
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

import replay as R

ROOT, TAG = R.ROOT, "own_cpu"
ANN = ROOT / "data/annotations/own_theft.csv"


def rows() -> list[dict]:
    with ANN.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def files() -> dict[str, Path]:
    return {r["video_id"]: ROOT / r["file"] for r in sorted(rows(), key=lambda r: r["video_id"])}


def app() -> dict:
    return yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))


def trace(part: str) -> None:
    import torch
    from vision.inference.detector import BatchDetector
    from vision.inference.objects import ObjectDetector
    torch.set_num_threads(5)
    k, n = map(int, part.split("/"))
    a, out = app(), R.TRACE / TAG
    out.mkdir(parents=True, exist_ok=True)
    people = BatchDetector(**{**a["detector"], "weights": str(ROOT / a["detector"]["weights"]), "device": "cpu", "half": False})
    keys = ("weights", "imgsz", "conf", "min_conf", "max_area")
    things = ObjectDetector(**{x: a["objects"][x] for x in keys}, device="cpu", half=False)
    step = R.FPS // int(a["objects"]["run_hz"])
    for i, (vid, p) in enumerate(files().items()):
        dst = out / f"{p.stem}.npz"
        if i % n != k or dst.exists():
            continue
        ts, P, O = [], [], []
        for j, (t, im) in enumerate(R.frames(p)):
            ts.append(t)
            P += people([im])
            if j % step == 0:
                O += things([im])
        pack = lambda L: (np.concatenate(L), np.array([len(x) for x in L]))  # noqa: E731
        (pb, pn), (ob, on) = pack(P), pack(O)
        np.savez_compressed(dst, ts=np.array(ts), pb=pb, pn=pn, ob=ob, on=on, step=step)
        print(vid, len(ts), "кадров, рамок вещей", len(ob), flush=True)


def steady_view(path: Path) -> list[np.ndarray]:
    """Для каждого кадра — сдвиг, поворот и масштаб к первому кадру по неподвижному фону."""
    orb, bf = cv2.ORB_create(2000), cv2.BFMatcher(cv2.NORM_HAMMING, True)
    out, ref, last = [], None, np.float32([[1, 0, 0], [0, 1, 0]])
    for _, im in R.frames(path):
        k, d = orb.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
        if ref is None:
            ref = (k, d)
        elif d is not None:
            m = bf.match(d, ref[1])
            if len(m) >= 30:
                M, inl = cv2.estimateAffinePartial2D(np.float32([k[x.queryIdx].pt for x in m]), np.float32([ref[0][x.trainIdx].pt for x in m]),
                                                     ransacReprojThreshold=3)
                if M is not None and inl.sum() >= 25:
                    last = M.astype(np.float32)
        out.append(last)
    return out


def move(b: np.ndarray, M: np.ndarray) -> np.ndarray:
    if not len(b):
        return b
    c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, np.ones(len(b))])
    k, wh = float(np.hypot(M[0, 0], M[1, 0])), (b[:, 2:4] - b[:, :2]) / 2
    x, y = M @ c
    out = b.copy()
    out[:, 0], out[:, 1] = x - wh[:, 0] * k, y - wh[:, 1] * k
    out[:, 2], out[:, 3] = x + wh[:, 0] * k, y + wh[:, 1] * k
    return out


def rule(path: Path, variants: list[dict], a: dict, steady: bool):
    if not steady:
        return R.replay(path, TAG, variants, a)
    Ms, real_frames, real_load = steady_view(path), R.frames, np.load
    z = dict(real_load(R.TRACE / TAG / f"{path.stem}.npz"))
    for key, num, every in (("pb", "pn", 1), ("ob", "on", int(z["step"]))):
        parts = np.split(z[key], np.cumsum(z[num])[:-1])
        z[key] = np.concatenate([move(b, Ms[min(i * every, len(Ms) - 1)]) for i, b in enumerate(parts)]).astype(np.float32)
    R.frames = lambda p: ((t, cv2.warpAffine(im, M, im.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)) for (t, im), M in zip(real_frames(p), Ms))
    R.np.load = lambda *_a, **_k: z
    try:
        return R.replay(path, TAG, variants, a)
    finally:
        R.frames, R.np.load = real_frames, real_load


def job(x: tuple) -> dict:
    vid, path, variants, a = x
    out = {}
    for steady in (False, True):
        ev, _, pause = rule(path, variants, a, steady)
        out["выровнено" if steady else "как есть"] = {v["name"]: {"события": ev[v["name"]], "пауза": pause.get(v["name"])} for v in variants}
    return {vid: out}


def things() -> list[dict]:
    """Размеченные вещи: нашёл ли детектор в том же кадре (IoU >= 0.3) и сколько рамок лишних."""
    from vision.analytics.objects import _iou
    from vision.inference.objects import NAMES
    out = []
    for vid, p in files().items():
        want = [r for r in rows() if r["video_id"] == vid and r["box_t"]]
        if not want:
            continue
        z = np.load(R.TRACE / TAG / f"{p.stem}.npz")
        O, step = np.split(z["ob"], np.cumsum(z["on"])[:-1]), int(z["step"])
        t = float(want[0]["box_t"])
        near = sorted(range(len(O)), key=lambda i: abs(z["ts"][min(i * step, len(z["ts"]) - 1)] - t))[0]
        used = set()
        for r in want:
            box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            hit = max(range(len(O[near])), key=lambda j: _iou(O[near][j], box), default=None)
            ok = hit is not None and _iou(O[near][hit], box) >= 0.3
            name = NAMES[int(O[near][hit][5])] if ok else None
            used |= {hit} if ok else set()
            out.append({"ролик": vid, "вещь": r["item"], "вид": r["kind"], "ширина": round(box[2] - box[0]), "найдена как": name,
                        "уверенность": round(float(O[near][hit][4]), 2) if ok else None})
        out.append({"ролик": vid, "лишних рамок": [[NAMES[int(b[5])], round(float(b[4]), 2), *map(int, b[:4])] for j, b in enumerate(O[near]) if j not in used]})
    return out


def run() -> None:
    from concurrent.futures import ProcessPoolExecutor
    cfg = yaml.safe_load((ROOT / "configs/cameras.yaml").read_text(encoding="utf-8"))["backend_rules_next"]["object_taken"]
    cfg = {**cfg, "reid": {**cfg["reid"], "weights": str(ROOT / cfg["reid"]["weights"])}}
    a, conf = app(), float(app()["objects"]["tracker"]["track_thresh"])
    V = [{"name": "зачёт", "rule": "object_taken", "conf": conf, "params": cfg},
         {"name": "справка known_s 5", "rule": "object_taken", "conf": conf, "params": {**cfg, "known_s": 5}}]
    rep: dict = {"ролики": {}, "вещи": things()}
    with ProcessPoolExecutor(3, initializer=R._quiet) as pool:
        for x in pool.map(job, [(v, p, V, a) for v, p in files().items()]):
            rep["ролики"].update(x)
    for vid, x in rep["ролики"].items():
        th = [r for r in rows() if r["video_id"] == vid and r["kind"] == "theft"]
        print(vid, "| кража:", f"{th[0]['item']} {th[0]['start_s']}–{th[0]['end_s']}" if th else "нет")
        for view, y in x.items():
            for n, z in y.items():
                print(f"   {view:10s} {n:18s} пауза {z['пауза']} события", [(e["t"], e["cls"], [round(v, 2) for v in e["bbox"]]) for e in z["события"]])
    for t in rep["вещи"]:
        print(t)
    (ROOT / "reports/eval/own_theft_v1.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["trace", "run"])
    ap.add_argument("--part", default="0/1")
    args = ap.parse_args()
    trace(args.part) if args.cmd == "trace" else run()
