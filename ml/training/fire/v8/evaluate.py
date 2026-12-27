"""v8: оценка по сохранённым рамкам (cache.py) без повторного прогона YOLO. Правило — настоящее FireRule из src.

    python training/fire/v8/evaluate.py homefire --split val       # рамки v2/v7 на картинках Home Fire -> кэш (GPU)
    python training/fire/v8/evaluate.py probs --cls runs/fire/v8/c1/best.pt   # вероятности второй ступени (GPU)
    python training/fire/v8/evaluate.py table --cls runs/fire/v8/c1/best.pt   # варианты на dev (CPU)
hold8 и test — только с --final (один раз).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]
from cache import CACHE, CROP, FINAL, MODELS, video_list  # noqa: E402
from vision.eval.datasets import read_intervals  # noqa: E402
from vision.eval.matching import match_video, summarize  # noqa: E402
from vision.inference.fire import FireVerifier, crop_square  # noqa: E402
from vision.rules import RuleContext  # noqa: E402
from vision.rules.fire import FireRule, SmokeRule, _iou  # noqa: E402

RULE = dict(window_runs=5, min_hits=4, clear_s=10, per_place=True, repeat_s=300)
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
HF = CACHE.parent / "homefire"
PROBS = CACHE.parent / "probs"


class Offline:
    """Добавка к правилу: яркость рамки берём из кэша, кадра под рукой нет."""
    br: dict = {}

    def _flickers(self, matched):
        return super()._flickers([(b, self.br[tuple(map(float, b))]) for b, _ in matched])


class OffFire(Offline, FireRule):
    pass


class OffSmoke(Offline, SmokeRule):
    pass


def load_video(vid: str, cls: str | None) -> dict | None:
    f = CACHE / f"{vid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    d = {k: z[k] for k in ("ts", "hw", "boxes", "people")}
    d["dur"] = float(d["ts"][-1]) + 0.375 if len(d["ts"]) else 0.0
    d["p"] = np.full((len(d["boxes"]), 3), np.nan, np.float32)
    if cls:
        d["p"][z["crop_of"]] = np.load(PROBS / cls / f"{vid}.npy")
    return d


def select_boxes(b: np.ndarray, p: np.ndarray, var: dict) -> np.ndarray:
    """Маска рамок варианта. var: model (v2|v7), det (порог YOLO), cls: {smoke, fire} (пороги второй ступени) или None."""
    m = (b[:, 1] == list(MODELS).index(var["model"])) & (b[:, 6] >= var["det"])
    if var.get("cls"):
        thr = np.where(b[:, 7] == 1, var["cls"]["fire"], var["cls"]["smoke"])
        score = np.where(b[:, 7] == 1, p[:, 2], p[:, 1])
        if var.get("fuse"):
            score = (score + b[:, 6]) / 2
        m &= np.nan_to_num(score, nan=-1) >= thr
    return m


def events_of(d: dict, var: dict) -> dict[str, list[tuple]]:
    """{fire|smoke: [(t, bbox)]}"""
    b = d["boxes"][select_boxes(d["boxes"], d["p"], var)]
    h, w = (int(x) for x in d["hw"])
    nctx = RuleContext("c", T0, w, h, [])
    prm = {**RULE, "min_conf": 0.0, **var.get("rule", {})}
    rules = [OffFire("c", prm), OffSmoke("c", {**prm, **var.get("rule_smoke", {})})]
    by, ppl, out = defaultdict(list), defaultdict(list), {"fire": [], "smoke": []}
    for r in b:
        by[int(r[0])].append(r)
    for r in d["people"]:
        ppl[int(r[0])].append(SimpleNamespace(bbox=tuple(r[1:5])))
    br = {}
    for r in b:
        br[(*map(float, nctx.norm_bbox(r[2:6])), float(r[6]))] = float(r[8])      # нет ключа — ошибка, а не тихий пропуск
    for i, t in enumerate(d["ts"]):
        rows = np.array([[*r[2:6], r[6], r[7]] for r in by.get(i, [])], np.float32).reshape(-1, 6)
        ctx = RuleContext("c", T0 + timedelta(seconds=float(t)), int(w), int(h), ppl.get(i, []), image=None, fire=rows,
                          fire_names={0: "smoke", 1: "fire"})
        for r in rules:
            r.br = br
            for e in r.update(ctx):
                out[e.incident_type].append((round(float(t), 2), e.bbox))
    return out


def homefire_cache(split: str) -> None:
    from ultralytics import YOLO
    paths = [Path(x) for x in (ROOT / f"data/processed/fire/v5/homefire/{split}.txt").read_text(encoding="utf-8").split("\n") if x.strip()]
    models = [YOLO(str(ROOT / w)) for w in MODELS.values()]
    rows, crops, hw = [], [], []
    for i in range(0, len(paths), 16):
        ims = [cv2.imread(str(p)) for p in paths[i:i + 16]]
        hw += [im.shape[:2] for im in ims]
        for mi, m in enumerate(models):
            for j, r in enumerate(m.predict(ims, conf=0.05, imgsz=640, device=0, quantize=16, verbose=False)):
                for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    rows.append([i + j, mi, *b, c, k, 0])
                    crops.append(crop_square(ims[j], b, CROP))
    from build_crops import labels_of
    gt = [[n, c, *b] for n, (p, (h, w)) in enumerate(zip(paths, hw)) for c, b in labels_of(p, w, h)]
    HF.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(HF / f"{split}.npz", boxes=np.array(rows, np.float32), crops=np.array(crops), hw=np.array(hw),
                        gt=np.array(gt, np.float32))
    print(split, "картинок", len(paths), "рамок", len(rows), "очагов огня", sum(g[1] == 1 for g in gt))


def homefire_recall(split: str, var: dict, cls: str | None, iou: float = 0.5) -> dict:
    """Доля размеченных рамок, на которые пришлась оставшаяся рамка того же класса (каждая рамка — к одной разметке)."""
    z = np.load(HF / f"{split}.npz")
    b, gt, hw = z["boxes"], z["gt"], z["hw"]
    p = np.load(PROBS / cls / f"homefire_{split}.npy") if cls else np.full((len(b), 3), np.nan)
    b = b[select_boxes(b, p, var)]
    out = {}
    for c, name in ((1, "fire"), (0, "smoke")):
        bb, gg = defaultdict(list), defaultdict(list)
        for r in b[b[:, 7] == c]:
            bb[int(r[0])].append(r[2:7])
        for g in gt[gt[:, 1] == c]:
            gg[int(g[0])].append(g[2:6])
        hit = small = small_hit = img = 0
        for i, gs in gg.items():
            pairs = sorted(((_iou(x, g), u, v) for u, x in enumerate(bb[i]) for v, g in enumerate(gs)), reverse=True)
            ub, ug = set(), set()
            for q, u, v in pairs:
                if q >= iou and u not in ub and v not in ug:
                    ub.add(u)
                    ug.add(v)
            hit += len(ug)
            img += bool(bb[i])
            area = hw[i][0] * hw[i][1]
            sm = {v for v, g in enumerate(gs) if (g[2] - g[0]) * (g[3] - g[1]) < 0.01 * area}
            small += len(sm)
            small_hit += len(sm & ug)
        n, nb = sum(map(len, gg.values())), sum(map(len, bb.values()))
        out[name] = {"recall": round(hit / n, 4), "precision": round(hit / max(nb, 1), 4), "n": n,
                     "small": round(small_hit / max(small, 1), 4), "n_small": small, "images": round(img / len(gg), 4)}
    return out


def run_parts(parts: dict[str, list[str]], var: dict, cls: str | None, store: dict) -> dict:
    """{набор: {fire: сводка, smoke: сводка, events: [...]}}"""
    ivs = defaultdict(list)
    for iv in read_intervals(ROOT / "data/annotations/events.csv") + read_intervals(ROOT / "data/annotations/manual.csv"):
        ivs[(iv.video_id, iv.type)].append(iv)
    res = {}
    for part, vids in parts.items():
        rr, log = {"fire": [], "smoke": []}, []
        for v in vids:
            if v not in store:
                store[v] = load_video(v, cls)
            d = store[v]
            if d is None:
                continue
            ev = events_of(d, var)
            for inc in rr:
                iv = [(i.start_s, d["dur"] if i.to_end else i.end_s) for i in ivs[(v, inc)]]
                r = match_video(v, d["dur"], iv, [t for t, _ in ev[inc]])
                rr[inc].append(r)
                log += [(v, inc, t, box, t in r.fp_times) for t, box in ev[inc]]
        res[part] = {**{k: summarize(x) for k, x in rr.items()}, "events": log}
    return res


def parts_of(sets: set[str]) -> dict[str, list[str]]:
    out = defaultdict(list)
    for v in video_list():
        if v["set"] in sets:
            out[v["part"]].append(v["video_id"])
    return dict(out)


def short(res: dict, hf: dict) -> str:
    c = [f"HF огонь {hf['fire']['recall']:.3f} (мал. {hf['fire']['small']:.2f}, P {hf['fire']['precision']:.2f}) дым {hf['smoke']['recall']:.2f}"]
    for part, r in res.items():
        f, s = r["fire"], r["smoke"]
        if part == "old-flame":
            c.append(f"{part}: огонь {f['tp']}/{f['tp'] + f['fn']} дым {s['tp']}/{s['tp'] + s['fn']} лож {f['fp']}/{s['fp']}")
        else:
            c.append(f"{part}: лож огонь {f['fp']} дым {s['fp']} ({f['calm_hours']:.2f} ч)")
    return " | ".join(c)


def grid(name: str, out: str, fuse: bool = False) -> None:
    """Сетка из FIRE_V8.md: огонь и дым считаются независимо, общий только порог YOLO."""
    parts, store, rows = parts_of({"dev8", "old"}), {}, []
    for det in (0.10, 0.15, 0.25):
        for thr in ((0.3, 0.4, 0.5, 0.6) if fuse else (0.3, 0.5, 0.7, 0.85)):
            for fl in (False, True):
                var = {"model": "v7", "det": det, "cls": {"fire": thr, "smoke": thr}, "rule": {"flicker": fl}, "fuse": fuse}
                hf, res = homefire_recall("val", var, name), run_parts(parts, var, name, store)
                for inc in ("fire", "smoke"):
                    r = {p: x[inc] for p, x in res.items()}
                    d8 = [r["dev8-ubi"], r["dev8-meva"]]
                    row = {"inc": inc, "det": det, "thr": thr, "flicker": fl, "hf": hf[inc]["recall"],
                           "hf_small": hf[inc]["small"], "dev8_ubi": d8[0]["fp"], "dev8_meva": d8[1]["fp"],
                           "dev8_per_h": round((d8[0]["fp"] + d8[1]["fp"]) / (d8[0]["calm_hours"] + d8[1]["calm_hours"]), 2),
                           "old_tp": r["old-flame"]["tp"], "old_fp": r["old-flame"]["fp"], "rwf": r["old-rwf"]["fp"], "meva": r["old-meva"]["fp"]}
                    n = row["dev8_ubi"] + row["dev8_meva"]
                    row["ok"] = bool(row["hf"] >= 0.80 and n <= 4 and row["old_tp"] >= 16 and row["rwf"] <= 3 and row["meva"] <= 1) \
                        if inc == "fire" else bool(row["dev8_per_h"] <= 3 and row["old_tp"] >= 22 and row["rwf"] <= 2 and row["meva"] <= 1)
                    rows.append(row)
    for inc in ("fire", "smoke"):
        print(f"\n{inc}: det thr flicker | HF (мал.) | dev8 ubi+meva (/ч) | старый dev найдено, ложных | RWF MEVA | проходит")
        for r in (x for x in rows if x["inc"] == inc):
            print(f"  {r['det']:.2f} {r['thr']:.2f} {'да ' if r['flicker'] else 'нет'} | {r['hf']:.3f} ({r['hf_small']:.2f}) | "
                  f"{r['dev8_ubi']}+{r['dev8_meva']} ({r['dev8_per_h']}) | {r['old_tp']}, {r['old_fp']} | {r['rwf']} {r['meva']} | {'ДА' if r['ok'] else '-'}")
    (ROOT / out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["homefire", "probs", "table", "grid"])
    ap.add_argument("--cls")
    ap.add_argument("--split", default="val")
    ap.add_argument("--variants", help="json-файл {имя: вариант}; без него — базовые")
    ap.add_argument("--sets", nargs="+", default=["dev8", "old"])
    ap.add_argument("--out", default="")
    ap.add_argument("--fuse", action="store_true", help="оценка = среднее классификатора и уверенности YOLO")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if (FINAL & set(a.sets) or a.split == "test") and not a.final:
        ap.error("hold8/test — один раз после выбора: --final")
    if a.cmd == "homefire":
        return homefire_cache(a.split)
    name = Path(a.cls).parent.name if a.cls else None
    if a.cmd == "probs":
        ver, out = FireVerifier(str(ROOT / a.cls)), PROBS / name
        out.mkdir(parents=True, exist_ok=True)
        hf = out / f"homefire_{a.split}.npy"
        if not hf.exists():
            np.save(hf, ver.probs(list(np.load(HF / f"{a.split}.npz")["crops"])))
        vids = [v for vs in parts_of(set(a.sets)).values() for v in vs]
        for v in vids:
            f = CACHE / f"{v}.npz"
            if f.exists() and not (out / f"{v}.npy").exists():
                z = np.load(f)
                off, jpg = z["crop_off"], z["crop_jpg"]
                np.save(out / f"{v}.npy", ver.probs([cv2.imdecode(jpg[x:y], 1) for x, y in zip(off[:-1], off[1:])]))
        return print("готово", name, len(vids))
    if a.cmd == "grid":
        return grid(name, a.out or f"runs/fire/v8/grid_{name}{'_fuse' if a.fuse else ''}.json", a.fuse)
    variants = json.loads(Path(a.variants).read_text(encoding="utf-8")) if a.variants else {
        "1.0.0": {"model": "v2", "det": 0.25}, "v7": {"model": "v7", "det": 0.25},
        "1.0.0+flicker": {"model": "v2", "det": 0.25, "rule": {"flicker": True}},
        "v7+flicker": {"model": "v7", "det": 0.25, "rule": {"flicker": True}},
        "v7+person": {"model": "v7", "det": 0.25, "rule": {"person_mask": True}},
        "v7+flicker+person": {"model": "v7", "det": 0.25, "rule": {"flicker": True, "person_mask": True}}}
    parts, store, full = parts_of(set(a.sets)), {}, {}
    miss = [v for vs in parts.values() for v in vs if not (CACHE / f"{v}.npz").exists()]
    if miss:
        print("ВНИМАНИЕ: нет в кэше роликов:", len(miss), miss[:3])
    for n, var in variants.items():
        c = name if var.get("cls") else None
        if var.get("cls") and store.get("_cls") != name:
            store.clear()
            store["_cls"] = name
        hf, res = homefire_recall(a.split, var, c), run_parts(parts, var, name, store)
        full[n] = {"variant": var, "homefire": hf, "parts": res}
        print(f"{n:22s}", short(res, hf), flush=True)
    if a.out:
        (ROOT / a.out).write_text(json.dumps(full, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
