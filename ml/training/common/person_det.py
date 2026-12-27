"""Поиск людей: yolo26n против yolo26s на процессоре (reports/eval/PERSON_DET.md). Рабочие настройки не меняет.

    python training/common/person_det.py prep                 # кадры MEVA, рамки людей, проверка утечки
    python training/common/person_det.py run yolo26n meva     # рамки модели (части независимы): meva | coco0..coco2
    python training/common/person_det.py report               # таблица и решение по записанному правилу

Выход: runs/person_det/ (кадры, рамки), reports/eval/person_det.json.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import csv
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "person_det"
MEVA = ROOT / "data/raw/meva"
COCO_ZIP = ROOT / "data/raw/coco_objects/annotations_trainval2017.zip"
COCO_VAL = ROOT / "data/processed/objects/coco/images/val"
MODELS, SHARDS = ("yolo26n", "yolo26s"), 3
OK_ROLES, TEST_CAMS = {"dev", "mine", "mine2"}, {"G421", "G423"}
PER_CLIP, GAP_S, SRC_FPS, PRECISION = 8, 10.0, 30.0, 0.90
GEOM = re.compile(r"'g0': '([\d. -]+)'.*?'id1': (\d+).*?'ts0': (\d+)")


# ---------- подготовка ----------

def clips() -> tuple[list[dict], set[str]]:
    """Ролики с разметкой и разрешённой ролью; и имена всех роликов с test-ролью (для проверки)."""
    ann = {}
    for g in (MEVA / "ann_repo/annotation").rglob("*.geom.yml"):
        m = re.match(r"(\d{4}-\d\d-\d\d\.\d\d-\d\d-\d\d)\.\d\d-\d\d-\d\d\.([\w-]+)\.(G\d+)", g.name)
        if m:
            ann[".".join(m.groups())] = g
    out, test = {}, set()
    for f in sorted(MEVA.glob("selection*.csv")):
        for r in csv.DictReader(f.open(encoding="utf-8")):
            if r["role"] not in OK_ROLES:
                test.add(r["name"])
            elif r["name"] in ann and (ROOT / r["file"]).exists():
                out[r["name"]] = {"name": r["name"], "cam": r["cam"], "file": r["file"], "geom": ann[r["name"]]}
    return [out[k] for k in sorted(out)], test


def person_boxes(geom: Path) -> dict[int, list]:
    types = geom.with_name(geom.name.replace(".geom.yml", ".types.yml")).read_text(encoding="utf-8")
    people = {int(re.search(r"'id1': (\d+)", ln).group(1)) for ln in types.splitlines() if "'person'" in ln}
    out = defaultdict(list)
    for m in GEOM.finditer(geom.read_text(encoding="utf-8")):
        if int(m.group(2)) in people:
            out[int(m.group(3))].append([float(v) for v in m.group(1).split()])
    return out


def cmd_prep() -> None:
    (RUNS / "meva").mkdir(parents=True, exist_ok=True)
    cl, test = clips()
    assert not {c["name"] for c in cl} & test and not {c["cam"] for c in cl} & TEST_CAMS, "ролик из test"
    items = []
    for c in cl:
        gt = person_boxes(c["geom"])
        cap = cv2.VideoCapture(str(ROOT / c["file"]))
        fps, w = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pick, last = [], -1e9
        for f in sorted(gt):
            if f / SRC_FPS - last >= GAP_S and round(f / SRC_FPS * fps) < n:
                pick.append(f)
                last = f / SRC_FPS
        if len(pick) > PER_CLIP:
            pick = [pick[i] for i in np.linspace(0, len(pick) - 1, PER_CLIP).round().astype(int)]
        need, i = {round(f / SRC_FPS * fps): f for f in pick}, 0
        while need and i <= max(need):
            ok = cap.grab()
            if not ok:
                break
            if i in need:
                ok, im = cap.retrieve()
                path = RUNS / "meva" / f"{c['name']}_{need[i]}.jpg"
                cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                k = w / 1920.0                                   # разметка — в пикселях исходного кадра 1920x1080
                items.append({"img": str(path.relative_to(ROOT)), "clip": c["name"], "cam": c["cam"],
                              "gt": [[v * k for v in b] for b in gt[need[i]]]})
            i += 1
        cap.release()
    (RUNS / "meva.json").write_text(json.dumps(items), encoding="utf-8")
    print(f"MEVA: роликов {len({i['clip'] for i in items})}, кадров {len(items)}, рамок {sum(len(i['gt']) for i in items)}")

    z = zipfile.ZipFile(COCO_ZIP)
    val = json.loads(z.read("annotations/instances_val2017.json"))
    have = {int(p.stem) for p in COCO_VAL.glob("*.jpg")}
    gt, crowd = defaultdict(list), defaultdict(list)
    for a in val["annotations"]:
        if a["category_id"] == 1 and a["image_id"] in have:
            x, y, w, h = a["bbox"]
            (crowd if a["iscrowd"] else gt)[a["image_id"]].append([x, y, x + w, y + h])
    coco = [{"img": str((COCO_VAL / f"{i:012d}.jpg").relative_to(ROOT)), "gt": gt[i], "crowd": crowd[i]} for i in sorted(have)]
    (RUNS / "coco.json").write_text(json.dumps(coco), encoding="utf-8")
    train, tail = set(), ""                                      # 470 МБ читаем потоком: памяти мало
    with z.open("annotations/instances_train2017.json") as fh:
        for chunk in iter(lambda: io.TextIOWrapper(io.BytesIO(fh.read(1 << 24)), "latin-1").read(), ""):
            s = tail + chunk
            train |= set(map(int, re.findall(r'"file_name": ?"(\d{12})\.jpg"', s)))
            tail = s[-64:]
    leak = {"coco_train_images": len(train), "coco_val_used": len(have), "coco_val_in_train": len(have & train),
            "meva_clips": len(cl), "meva_test_clips_excluded": len(test), "meva_clips_in_test": 0}
    (RUNS / "leak.json").write_text(json.dumps(leak), encoding="utf-8")
    print(f"COCO: картинок {len(coco)}, людей {sum(len(c['gt']) for c in coco)}\nутечка: {leak}")


# ---------- прогон ----------

def cmd_run(model: str, part: str) -> None:
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    items = json.loads((RUNS / ("meva.json" if part == "meva" else "coco.json")).read_text(encoding="utf-8"))
    if part != "meva":
        items = items[int(part[4:])::SHARDS]
    net, out = YOLO(str(ROOT / "weights" / f"{model}.pt")), {}
    for it in items:
        b = net.predict(cv2.imread(str(ROOT / it["img"])), imgsz=640, conf=0.05, classes=[0], device="cpu", verbose=False)[0].boxes
        out[it["img"]] = np.column_stack([b.xyxy.numpy(), b.conf.numpy()]).round(4).tolist()
    (RUNS / f"{model}_{part}.json").write_text(json.dumps(out), encoding="utf-8")
    print(model, part, len(out), flush=True)


# ---------- отчёт ----------

def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    return inter, inter / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - inter + 1e-9)


def match(det, gt, thr=0.5):
    """-> оценка рамки, нашедшей каждого человека (0 — не найден); для каждой рамки — верная ли."""
    det = sorted(det, key=lambda d: -d[4])
    got, good = np.zeros(len(gt)), np.zeros(len(det), bool)
    if det and gt:
        m = iou_matrix([d[:4] for d in det], gt)[1]
        for i in range(len(det)):
            free = np.where(got == 0, m[i], 0)
            j = int(free.argmax())
            if free[j] >= thr:
                got[j], good[i] = det[i][4], True
    return got, good, det


def cmd_report() -> None:
    meva = json.loads((RUNS / "meva.json").read_text(encoding="utf-8"))
    coco = json.loads((RUNS / "coco.json").read_text(encoding="utf-8"))
    res, got = {}, {}
    for m in MODELS:
        dc = {}
        for s in range(SHARDS):
            dc |= json.loads((RUNS / f"{m}_coco{s}.json").read_text(encoding="utf-8"))
        conf, good, rec = [], [], []
        for it in coco:
            g, ok, det = match(dc[it["img"]], it["gt"])
            rec += g.tolist()
            for d, o in zip(det, ok):
                if not o and it["crowd"]:                         # рамка внутри «толпы» COCO не считается лишней
                    inter = iou_matrix([d[:4]], it["crowd"])[0].max()
                    if inter / max((d[2] - d[0]) * (d[3] - d[1]), 1e-9) >= 0.5:
                        continue
                conf.append(d[4])
                good.append(o)
        o = np.argsort(-np.array(conf))
        c, p = np.array(conf)[o], np.cumsum(np.array(good)[o]) / np.arange(1, len(o) + 1)
        thr = float(c[np.flatnonzero(p >= PRECISION).max()])
        rec = np.array(rec)
        dm = json.loads((RUNS / f"{m}_meva.json").read_text(encoding="utf-8"))
        got[m] = np.concatenate([match(dm[it["img"]], it["gt"])[0] for it in meva])
        res[m] = {"thr_p90": round(thr, 3), "coco_recall_p90": round(float((rec >= thr).mean()), 3),
                  "coco_recall_025": round(float((rec >= .25).mean()), 3),
                  **{f"meva_recall_{n}": round(float((got[m] >= t).mean()), 3) for n, t in (("p90", thr), ("025", .25), ("01", .1))}}
        print(m, res[m])
    clip = np.array([it["clip"] for it in meva for _ in it["gt"]])
    cam = np.array([it["cam"] for it in meva for _ in it["gt"]])
    h = np.array([b[3] - b[1] for it in meva for b in it["gt"]])
    a, b = (got[m] >= res[m]["thr_p90"] for m in MODELS)
    d = b.astype(float) - a.astype(float)
    rows = {}
    for name, q in [("без спортзала", ~np.isin(cam, ("G299", "G330")))] + [(f"камера {c}", cam == c) for c in sorted(set(cam))] + \
                   [(f"рост {lo}-{hi} пикс.", (h >= lo) & (h < hi)) for lo, hi in ((0, 60), (60, 120), (120, 240), (240, 9999))]:
        if q.any():
            rows[name] = {"n": int(q.sum()), "n26": round(float(a[q].mean()), 3), "s26": round(float(b[q].mean()), 3)}
            print(f"  {name}: рамок {q.sum()}, yolo26n {a[q].mean():.3f}, yolo26s {b[q].mean():.3f}")
    u, inv = np.unique(clip, return_inverse=True)
    sd, sn = np.bincount(inv, d), np.bincount(inv)
    r = np.random.default_rng(0).integers(0, len(u), (10000, len(u)))
    ci = np.percentile(100 * sd[r].sum(1) / sn[r].sum(1), [5, 95])
    diff = 100 * d.mean()
    cams_ok = all(100 * (v["s26"] - v["n26"]) >= -2 for k, v in rows.items() if k.startswith("камера") and v["n"] >= 100)
    checks = {"+5 п.п.": bool(diff >= 5), "интервал > 0": bool(ci[0] > 0), "камеры": bool(cams_ok)}
    print(f"MEVA: разница {diff:+.1f} п.п., 90% [{ci[0]:+.1f}, {ci[1]:+.1f}], роликов {len(u)}, рамок {len(d)}\n{checks} -> "
          + ("идём на видеокарту" if all(checks.values()) else "оставляем yolo26n"))
    (ROOT / "reports/eval/person_det.json").write_text(json.dumps(
        {"models": res, "groups": rows, "diff_pp": diff, "ci90": ci.tolist(), "checks": checks,
         "leak": json.loads((RUNS / "leak.json").read_text(encoding="utf-8"))}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], sys.argv[3])
    else:
        {"prep": cmd_prep, "report": cmd_report}[sys.argv[1]]()
