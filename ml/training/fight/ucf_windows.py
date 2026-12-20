"""Драка V9: признаки окон «весь кадр» и отпечатки кадров для UCF-Crime — проверка повторов и группы камер (FIGHT_V9.md).

То же, что ubi_windows.py (Swin3D-T K400, 8 к/с, окно 16 кадров, dHash 3 масштаба), для роликов UCF-Crime
(training/fight/fetch_ucf_fights.py) и клипов RWF train (с ними J2 учился; RWF val и SCF уже в ubi/ref.npz).

    python training/fight/ucf_windows.py --hash       # только отпечатки кадров (CPU, без видеокарты)
    python training/fight/ucf_windows.py --ucf        # Fighting, Assault (окно каждую 1 с), Testing_Normal (4 с)
    python training/fight/ucf_windows.py --rwf-ref    # клипы RWF train -> ucf/ref_rwf_train.npz
    python training/fight/ucf_windows.py --leaks      # повторы UCF ↔ UBI / RWF / SCF + группы похожих роликов UCF

Выход: data/processed/fight/ucf/<video_id>.npz; --leaks -> runs/fight/v9/ucf_leaks.csv (лучшее совпадение каждого
ролика UCF с чужими наборами и группа похожих роликов внутри UCF при косинусе >= 0.72 — как деление UBI).
Повторный запуск докачивает.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ML / "training" / "fight"), str(ML / "src")]

import ubi_windows as U  # noqa: E402

UCF_RAW = ML / "data" / "raw" / "ucf_crime" / "UCF_Crimes" / "Videos"
OUT = ML / "data" / "processed" / "fight" / "ucf"
CLASSES = {"Fighting": 1, "Assault": 1, "Testing_Normal_Videos_Anomaly": 4}   # класс -> шаг окна, с
SAME_COS = 0.72            # «та же камера / запись» — планка деления UBI (FIGHT_UBI.md)
HAM, MIN_FRAMES, MIN_STD = 6, 3, 12.0     # как scripts/check_ubi_leaks.py


def ucf_id(path: Path) -> str:
    return "ucf-" + path.stem.lower().replace("_x264", "")


def ucf_files() -> list[tuple[str, Path]]:
    out = []
    for c in CLASSES:
        out += [(c, f) for f in sorted((UCF_RAW / c).glob("*.mp4"))]
    return out


def cmd_ucf() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(c, f) for c, f in ucf_files() if not (OUT / f"{ucf_id(f)}.npz").exists()]
    print(f"UCF: осталось {len(todo)}", flush=True)
    enc = U.Encoder()
    for n, (c, f) in enumerate(todo, 1):
        d = U.process(f, enc, CLASSES[c])
        tmp = OUT / f"{ucf_id(f)}.tmp.npz"
        np.savez(tmp, label=np.int8(c != "Testing_Normal_Videos_Anomaly"), cls=c, **d)
        tmp.replace(OUT / f"{ucf_id(f)}.npz")
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}", flush=True)


def cmd_hash() -> None:
    """Отпечатки кадров без признаков — CPU; cmd_ucf потом допишет признаки в тот же файл."""
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(c, f) for c, f in ucf_files()
            if not (OUT / f"{ucf_id(f)}.npz").exists() and not (OUT / f"{ucf_id(f)}.hash.npz").exists()]
    print(f"UCF отпечатки: осталось {len(todo)}", flush=True)
    for n, (c, f) in enumerate(todo, 1):
        h, ht, hs = [], [], []
        for i, (img, box) in enumerate(U.frames(f)):
            if i % U.HASH_EVERY == 0:
                v, sd = U.dhash(img, box)
                h.append(v)
                ht.append(i / U.FPS)
                hs.append(sd)
        np.savez(OUT / f"{ucf_id(f)}.hash.npz", cls=c, h=np.array(h, np.uint64).reshape(-1, len(U.HASH_SCALES)),
                 ht=np.array(ht, np.float32), hs=np.array(hs, np.float32))
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}", flush=True)


def cmd_rwf_ref() -> None:
    from vision.eval.datasets import read_manifest

    want = set((ML / "data/splits/fight_m2_train.txt").read_text(encoding="utf-8").split())
    rows = [(r.video_id, ML / r.file) for r in read_manifest(ML / "data/manifest.csv")
            if r.task == "fight" and r.video_id in want and r.video_id.startswith("rwf-")]
    enc = U.Encoder()
    ids, x, h, hid, hs = [], [], [], [], []
    for n, (vid, path) in enumerate(rows, 1):
        d = U.process(path, enc, stride_s=1)
        ids.append(vid)
        x.append(d["x"].astype(np.float32).mean(0) if len(d["x"]) else np.zeros(768, np.float32))
        h += list(d["h"])
        hs += list(d["hs"])
        hid += [len(ids) - 1] * len(d["h"])
        if n % 100 == 0:
            print(f"  {n}/{len(rows)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ref_rwf_train.npz", video_id=np.array(ids), x=np.stack(x),
             h=np.array(h, np.uint64).reshape(-1, 3), hid=np.array(hid, np.int32), hs=np.array(hs, np.float32))
    print(f"RWF train: {len(ids)} клипов")


def _norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _hash_hits(ha: np.ndarray, hsa: np.ndarray, hb: np.ndarray, hsb: np.ndarray, chunk: int = 512) -> int:
    """Сколько кадров A имеют кадр B на расстоянии <= HAM бит (минимум по 3x3 масштабам; тёмные не считаем).
    Частями по chunk кадров A: память ~ chunk x len(B) x 1 байт (раньше unpackbits раздувал её в 64 раза)."""
    a, b = ha[hsa >= MIN_STD], hb[hsb >= MIN_STD]
    if not len(a) or not len(b):
        return 0
    hits = 0
    for k in range(0, len(a), chunk):
        best = np.full((min(chunk, len(a) - k), len(b)), 64, np.uint8)
        for i in range(3):
            for j in range(3):
                d = np.bitwise_count(np.bitwise_xor(a[k:k + chunk, i][:, None], b[:, j][None, :]))
                np.minimum(best, d, out=best)
        hits += int((best.min(1) <= HAM).sum())
    return hits


def cmd_leaks() -> None:
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ucf = {f.stem: np.load(f) for f in sorted(OUT.glob("ucf-*.npz")) if not f.name.endswith(".hash.npz")}
    # чужие наборы: окна UBI (все видео) и средние признаки клипов RWF train / RWF val / SCF test
    ref_ids, ref_x, ref_h = [], [], {}
    for f in sorted(U.OUT.glob("ubi-*.npz")):
        d = np.load(f)
        if len(d["x"]):
            ref_ids += [f.stem] * len(d["x"])
            ref_x.append(d["x"])
            ref_h[f.stem] = (d["h"], d["hs"])
    for name in (U.OUT / "ref.npz", OUT / "ref_rwf_train.npz"):
        if not name.exists():
            print(f"нет {name} — пропускаю")
            continue
        d = np.load(name)
        ref_ids += list(d["video_id"])
        ref_x.append(d["x"])
        for k, vid in enumerate(d["video_id"]):
            m = d["hid"] == k
            ref_h[str(vid)] = (d["h"][m], d["hs"][m])
    R = torch.from_numpy(_norm(np.concatenate(ref_x))).to(dev).half()
    ref_ids = np.array(ref_ids)
    rows, uid = [], list(ucf)
    for vid in uid:
        d = ucf[vid]
        if not len(d["x"]):
            rows.append({"video_id": vid, "cls": str(d["cls"]), "best_cos": 0, "best_ref": "", "hash_frames": 0})
            continue
        X = torch.from_numpy(_norm(d["x"])).to(dev).half()
        best, arg = (X @ R.T).max(0)                     # по каждому окну чужих — лучшее окно этого ролика
        j = int(best.argmax())
        ref = str(ref_ids[j])
        hits = _hash_hits(d["h"], d["hs"], *ref_h[ref]) if ref in ref_h else 0
        rows.append({"video_id": vid, "cls": str(d["cls"]), "best_cos": round(float(best[j]), 3),
                     "best_ref": ref, "hash_frames": hits})
    # группы внутри UCF: max косинус окон пары >= SAME_COS -> одна группа (связные компоненты)
    feats = {v: torch.from_numpy(_norm(ucf[v]["x"])).to(dev).half() for v in uid if len(ucf[v]["x"])}
    parent = {v: v for v in uid}

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    keys = list(feats)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if float((feats[a] @ feats[b].T).max()) >= SAME_COS:
                parent[root(a)] = root(b)
    comp = defaultdict(list)
    for v in uid:
        comp[root(v)].append(v)
    gid = {v: f"g{n:03d}" for n, vs in enumerate(sorted(comp.values(), key=lambda z: z[0])) for v in vs}
    for r in rows:
        r["ucf_group"] = gid[r["video_id"]]
        r["group_size"] = len(comp[root(r["video_id"])])
    out = ML / "runs" / "fight" / "v9" / "ucf_leaks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hi = sum(r["best_cos"] >= SAME_COS for r in rows)
    print(f"-> {out}: роликов {len(rows)}, похожих на чужие (>= {SAME_COS}) {hi}, групп UCF {len(comp)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hash", action="store_true")
    g.add_argument("--ucf", action="store_true")
    g.add_argument("--rwf-ref", action="store_true")
    g.add_argument("--leaks", action="store_true")
    a = ap.parse_args()
    cmd_hash() if a.hash else cmd_ucf() if a.ucf else cmd_rwf_ref() if a.rwf_ref else cmd_leaks()
