"""v9: варианты на dev по правилу FIRE_V9.md. Ложные считаем только на роликах, чистых от обучения (clean.json).

    python training/fire/v9/select9.py probs --cls runs/fire/v8/v9c1/best.pt     # GPU: вероятности на всех dev
    python training/fire/v9/select9.py base                                      # 1.0.0, 1.0.0+flicker, v8
    python training/fire/v9/select9.py grid --cls runs/fire/v8/v9c1/best.pt      # сетка, 4 процесса
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import timedelta
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "v8")]
import evaluate as E  # noqa: E402

V8_CACHE, V8_PROBS = E.CACHE, E.PROBS
import mmodal as M  # noqa: E402  (меняет E.CACHE и E.PROBS на MmodalFire)

MM_CACHE, MM_PROBS = E.CACHE, E.PROBS
ROOT, P = E.ROOT, {"person_mask": True}
BASE = {"1.0.0": {"model": "v2", "det": 0.25, "rule": P}, "1.0.0+flicker": {"model": "v2", "det": 0.25, "rule": {**P, "flicker": True}},
        "v8": {"model": "v7", "det": 0.15, "cls": {"fire": 0.3, "smoke": 0.6}, "fuse": True, "rule": {**P, "flicker": True}}}
# пробные поджоги, найденные 24.12: тревоги в эти минуты — настоящее пламя
TRIALS = [("02 10:24:00", "02 10:33:40"), ("02 11:13:00", "02 11:22:00"), ("02 14:14:30", "02 14:16:00"), ("02 16:00:00", "02 16:07:00"),
          ("03 10:08:00", "03 10:09:00")]
_store: dict = {}


def use(mm: bool) -> None:
    E.CACHE, E.PROBS = (MM_CACHE, MM_PROBS) if mm else (V8_CACHE, V8_PROBS)
    E.HF = V8_CACHE.parent / "homefire"


def mmodal(var: dict, cls: str | None, box=(0, 0, 0, 0)) -> dict:
    use(True)
    fires = [(r["name"], M.clock(r["start"]), M.clock(r["end"])) for r in csv.DictReader(M.LABELS.open(encoding="utf-8")) if r["set"] == "dev"]
    trials = [(M.clock(a), M.clock(b)) for a, b in TRIALS]
    found, fp = {}, 0
    for v, (_, t0) in M.ids("dev").items():
        d = _store.setdefault(("mm", v, cls), None) or E.load_video(v, cls)
        _store[("mm", v, cls)] = d
        for t, _b in E.events_of(d, var)["fire"]:
            at = t0 + timedelta(seconds=t)
            hit = next((n for n, a, b in fires if a - timedelta(seconds=M.BEFORE) <= at <= b + timedelta(seconds=M.AFTER)), None)
            if hit:
                found.setdefault(hit, (at - next(a for n, a, _ in fires if n == hit)).total_seconds())
            elif not any(a <= at <= b for a, b in trials):
                fp += 1
    return {"mm_found": len(found), "mm_n": len(fires), "mm_delay": float(np.median(list(found.values()))) if found else None, "mm_fp": fp}


def score(job) -> dict:
    name, var, cls = job
    clean = {k: set(v) for k, v in json.loads((HERE / "clean.json").read_text(encoding="utf-8")).items()}
    r = {"name": name, "var": var, **mmodal(var, cls)}
    use(False)
    files = {v["video_id"]: Path(v["file"]).name for v in E.video_list()}
    parts = E.parts_of({"dev8", "old"})
    for part, vids in list(parts.items()):
        if part != "old-flame":
            parts[part] = [v for v in vids if files[v] in clean["dev8" if part.startswith("dev8") else "old_dev"]]
    res = E.run_parts(parts, var, cls, _store.setdefault(("v8", cls), {}))      # свой набор на каждую вторую ступень
    for part, x in res.items():
        r[part] = x["fire"]["tp"] if part == "old-flame" else x["fire"]["fp"]
        r[part + "_h"] = round(x["fire"]["calm_hours"], 2)
    hf = E.homefire_recall("val", var, cls)["fire"]
    r["hf"], r["hf_small"] = hf["recall"], hf["small"]
    r["fp_sum"] = r["mm_fp"] + r["dev8-ubi"] + r["dev8-meva"] + r["old-rwf"] + r["old-meva"]
    return r


def show(rows: list[dict]) -> None:
    for r in rows:
        print(f"{r['name']:32} пожары {r['mm_found']}/{r['mm_n']} ({r['mm_delay']:.0f} с) лож {r['mm_fp']:3} | dev8 {r['dev8-ubi']}+{r['dev8-meva']} "
              f"({r['dev8-ubi_h']}+{r['dev8-meva_h']} ч) | пламя {r['old-flame']}/18 RWF {r['old-rwf']} ({r['old-rwf_h']} ч) MEVA {r['old-meva']} | "
              f"HF {r['hf']:.3f} ({r['hf_small']:.2f}) | сумма ложных {r['fp_sum']}" + (" | ДА" if r.get("ok") else ""), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probs", "base", "grid"])
    ap.add_argument("--cls")
    a = ap.parse_args()
    if a.cmd == "probs":
        import cv2
        from vision.inference.fire import FireVerifier
        name, ver = Path(a.cls).parent.name, FireVerifier(str(ROOT / a.cls))
        for mm, vids in ((False, [v for vs in E.parts_of({"dev8", "old"}).values() for v in vs]), (True, list(M.ids("dev")))):
            use(mm)
            out = E.PROBS / name
            out.mkdir(parents=True, exist_ok=True)
            for v in vids:
                if (out / f"{v}.npy").exists() or not (E.CACHE / f"{v}.npz").exists():
                    continue
                z = np.load(E.CACHE / f"{v}.npz")
                off, jpg, res = z["crop_off"], z["crop_jpg"], []
                for i in range(0, len(off) - 1, 512):
                    res.append(ver.probs([cv2.imdecode(jpg[x:y], 1) for x, y in zip(off[i:i + 512], off[i + 1:i + 513])]))
                np.save(out / f"{v}.npy", np.concatenate(res) if res else np.zeros((0, 3), np.float32))
            if not mm:
                np.save(out / "homefire_val.npy", ver.probs(list(np.load(E.HF / "val.npz")["crops"])))
        return print("вероятности готовы", name)
    if a.cmd == "base":
        return show([score((n, v, "c2" if v.get("cls") else None)) for n, v in BASE.items()])
    name = Path(a.cls).parent.name
    jobs = [(f"det {d} thr {t} {'ср' if fu else 'кл'} {'flicker' if fl else ''}",
             {"model": "v7", "det": d, "cls": {"fire": t, "smoke": 0.99}, "fuse": fu, "rule": {**P, "flicker": fl}}, name)
            for d in (0.10, 0.15, 0.25) for t in (0.3, 0.4, 0.5, 0.6, 0.7) for fu in (True, False) for fl in (False, True)]
    with Pool(4) as pool:
        rows = pool.map(score, jobs, chunksize=3)
    for r in rows:
        r["ok"] = r["hf"] >= 0.80 and r["mm_found"] >= 12 and r["mm_fp"] <= 21 and r["dev8-ubi"] + r["dev8-meva"] <= 2 \
            and r["old-flame"] >= 16 and r["old-rwf"] <= 2 and r["old-meva"] <= 1
    rows.sort(key=lambda r: (-r["ok"], r["fp_sum"], -r["hf"]))
    show(rows)
    (ROOT / f"runs/fire/v8/grid_{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
