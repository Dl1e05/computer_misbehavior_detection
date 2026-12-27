"""Проба V-JEPA 2 против Swin3D-T на окнах UBI «весь кадр» (правило — reports/eval/FIGHT_VJEPA.md, записано до замера).

    python training/fight/vjepa_pilot.py --extract [--limit 40]   # признаки обеих моделей, можно прервать и продолжить
    python training/fight/vjepa_pilot.py --speed                  # мс на клип
    python training/fight/vjepa_pilot.py --fit                    # головы и сравнение на dev

Нужен transformers (в рабочем окружении его нет — отдельное окружение). Выход: runs/fight/vjepa/pilot/.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training" / "fight"))

from ubi_sets import MARGIN_S, POS_OVERLAP, WIN_S  # noqa: E402

MODEL = ROOT / "runs" / "fight" / "vjepa" / "vjepa2-vitl-fpc16-256-ssv2"
OUT = ROOT / "runs" / "fight" / "vjepa" / "pilot"
SIZE, FPS, STEPS, SEED = 256, 8, 16, 0
CAP = {1: 20, 0: 10, 2: 15}                    # драка, вне драки в видео с дракой, обычное видео
GATE_PP, FPR = 0.05, 0.01


def even(ix: np.ndarray, n: int) -> np.ndarray:
    return ix if len(ix) <= n else ix[np.linspace(0, len(ix) - 1, n).round().astype(int)]


def plan() -> list[dict]:
    """Видео -> концы окон и метки; времена — из ubi_windows (там же признаки Swin для сверки)."""
    def rd(p):
        return list(csv.DictReader((ROOT / p).open(encoding="utf-8")))
    roles = [r for r in rd("data/splits/fight_ubi_roles.csv") if r["role"] in ("train", "dev")]
    status = {r["video_id"]: r["status"] for r in rd("data/annotations/ubi_fight_status.csv")}
    ivs: dict[str, list] = {}
    for r in rd("data/annotations/ubi_fight_intervals.csv"):
        ivs.setdefault(r["video_id"], []).append((float(r["start_s"]), float(r["end_s"])))
    dev_groups = {r["group72"] for r in roles if r["role"] == "dev"}
    out = []
    for r in sorted(roles, key=lambda r: r["video_id"]):
        v, fight = r["video_id"], r["label"] == "fight"
        p = ROOT / "data/processed/fight/ubi" / f"{v}.npz"
        if (fight and status.get(v) != "done") or not p.exists() or \
                (r["role"] == "train" and r["group72"] in dev_groups):
            continue
        t = np.load(p)["t"]
        if not len(t):
            continue
        if fight:
            iv = ivs.get(v, [])
            ov = np.array([max([max(0.0, min(te, e) - max(te - WIN_S, s)) for s, e in iv] or [0.0]) for te in t])
            far = np.array([all(te < s - MARGIN_S or te - WIN_S > e + MARGIN_S for s, e in iv) for te in t])
            ix = np.concatenate([even(np.flatnonzero(ov >= POS_OVERLAP), CAP[1]),
                                 even(np.flatnonzero(far & (ov < POS_OVERLAP)), CAP[0])])
            lab = (ov[ix] >= POS_OVERLAP).astype(int)
        else:
            ix = even(np.arange(len(t)), CAP[2])
            lab = np.zeros(len(ix), int)
        if len(ix):
            out.append({"vid": v, "file": ROOT / r["file"], "role": r["role"], "group": r["group72"], "ix": ix,
                        "t": t[ix], "lab": lab, "fight": fight})
    return out


def read_clip(path: Path, t_end: float) -> np.ndarray | None:
    """16 кадров, 8 к/с, весь кадр вписан в квадрат 256 (как ubi_windows, там 224)."""
    vf = (f"fps={FPS},pad='max(iw,ih)':'max(iw,ih)':(ow-iw)/2:(oh-ih)/2:black,scale={SIZE}:{SIZE}:flags=area")
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{max(0.0, t_end - STEPS / FPS):.3f}", "-i", str(path), "-vf", vf,
           "-frames:v", str(STEPS), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    buf = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    n = len(buf) // (SIZE * SIZE * 3)
    if n < STEPS // 2:
        return None
    x = np.frombuffer(buf[:n * SIZE * SIZE * 3], np.uint8).reshape(n, SIZE, SIZE, 3)
    return np.concatenate([np.repeat(x[:1], STEPS - n, 0), x]) if n < STEPS else x


class Encoders:
    def __init__(self):
        import torch
        from torch import nn
        from transformers import VJEPA2ForVideoClassification

        from vision.analytics.fight_video import ARCHS, build_model

        self.t = torch
        self.vj = VJEPA2ForVideoClassification.from_pretrained(MODEL, dtype=torch.float16, low_cpu_mem_usage=True,
                                                               attn_implementation="sdpa").cuda().eval()
        sw = build_model(pretrained=True, arch="swin3d_t")
        sw.head = nn.Identity()
        self.sw = sw.cuda().eval().half()
        _, mean, std = ARCHS["swin3d_t"]                 # ImageNet mean/std — те же и у V-JEPA 2
        self.mean = torch.tensor(mean, device="cuda").view(1, 3, 1, 1, 1)
        self.std = torch.tensor(std, device="cuda").view(1, 3, 1, 1, 1)

    def norm(self, clips):                               # (B, T, H, W, 3) uint8 -> (B, 3, T, H, W)
        x = self.t.from_numpy(np.stack(clips)).cuda().permute(0, 4, 1, 2, 3).float().div_(255)
        return x.sub_(self.mean).div_(self.std)

    def swin(self, x):
        b, c, n, h, w = x.shape
        y = self.t.nn.functional.interpolate(x.transpose(1, 2).reshape(b * n, c, h, w), size=(224, 224), mode="area")
        return self.sw(y.reshape(b, n, c, 224, 224).transpose(1, 2).half()).float()

    def vjepa(self, x):
        h = self.vj.vjepa2(pixel_values_videos=x.transpose(1, 2).half(), skip_predictor=True).last_hidden_state
        return h.float().mean(1), self.vj.pooler(h).float()


def extract(limit: int, batch: int, workers: int) -> None:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    pl = plan()
    print("видео", len(pl), "окон", sum(len(p["ix"]) for p in pl),
          {(r, y): int(sum((p["lab"] == y).sum() for p in pl if p["role"] == r)) for r in ("train", "dev") for y in (0, 1)})
    todo = [p for p in pl if not (OUT / f"{p['vid']}.npz").exists()][:limit or None]
    enc, t0, done = Encoders(), time.monotonic(), 0
    with ThreadPoolExecutor(workers) as ex, torch.inference_mode():
        jobs, nxt = deque(), iter(todo)

        def feed():
            while sum(len(j[1]) for j in jobs) < 48:     # не больше ~50 клипов (600 КБ каждый кадр-набор ~3 МБ) в памяти
                p = next(nxt, None)
                if p is None:
                    return
                jobs.append((p, [ex.submit(read_clip, p["file"], float(t)) for t in p["t"]]))
        feed()
        while jobs:
            p, fs = jobs.popleft()
            clips = [f.result() for f in fs]
            ok = np.array([c is not None for c in clips])
            good, res = [c for c in clips if c is not None], ([], [], [])
            for i in range(0, len(good), batch):
                x = enc.norm(good[i:i + batch])
                for lst, v in zip(res, (enc.swin(x), *enc.vjepa(x))):
                    lst.append(v.cpu().numpy())
            if good:
                sw, vm, vp = (np.concatenate(r).astype(np.float32) for r in res)
                assert np.isfinite(vm).all() and np.isfinite(vp).all(), p["vid"]
                np.savez(OUT / f"{p['vid']}.npz", sw=sw, vm=vm, vp=vp, lab=p["lab"][ok], t=p["t"][ok], ix=p["ix"][ok],
                         role=p["role"], group=p["group"], fight=p["fight"])
            done += len(good)
            n = todo.index(p) + 1
            if n % 20 == 0 or not jobs:
                el = time.monotonic() - t0
                print(f"{n}/{len(todo)} видео, {done} окон, {el / 60:.1f} мин, осталось ~{el / n * (len(todo) - n) / 60:.0f}",
                      flush=True)
            feed()


def speed() -> None:
    import torch

    enc = Encoders()
    x = enc.norm([np.random.default_rng(0).integers(0, 255, (STEPS, SIZE, SIZE, 3), np.uint8)])
    with torch.inference_mode():
        for name, f in (("swin3d_t", enc.swin), ("vjepa2_vitl", enc.vjepa)):
            ts = []
            for _ in range(40):
                torch.cuda.synchronize(); a = time.perf_counter(); f(x); torch.cuda.synchronize()
                ts.append(1000 * (time.perf_counter() - a))
            print(name, "мс/клип p50", round(float(np.median(ts[10:])), 1), "p95", round(float(np.percentile(ts[10:], 95)), 1))
    print("память видеокарты, МБ", torch.cuda.max_memory_allocated() // 2**20)


def recall_auc(s, y, w=None):
    """Доля окон драки выше порога, при котором FPR окон «не драка» выше него; AUC. w — вес окна (бутстрап)."""
    w = np.ones(len(y)) if w is None else w
    o = np.argsort(-s)
    s, y, w = s[o], y[o], w[o]
    fp, tp = np.cumsum(w * (y == 0)) / (w * (y == 0)).sum(), np.cumsum(w * (y == 1)) / (w * (y == 1)).sum()
    return float(tp[max(0, np.searchsorted(fp, FPR, side="right") - 1)]), float(np.trapezoid(tp, fp))


def fit() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ds = [np.load(f) for f in sorted(OUT.glob("ubi-*.npz"))]
    cat = {k: np.concatenate([d[k] for d in ds]) for k in ("sw", "vm", "vp", "lab")}
    rep = {k: np.concatenate([np.repeat(d[k][()], len(d["lab"])) for d in ds]) for k in ("role", "group", "fight")}
    tr, de = rep["role"] == "train", rep["role"] == "dev"
    y, g = cat["lab"], rep["group"]
    print("train", np.bincount(y[tr]), "dev", np.bincount(y[de]), "групп dev", len(set(g[de])))
    # сверка чтения кадров: признаки Swin против посчитанных раньше в ubi_windows
    cos = []
    for f, d in zip(sorted(OUT.glob("ubi-*.npz")), ds):
        a, b = d["sw"], np.load(ROOT / "data/processed/fight/ubi" / f.name)["x"][d["ix"]].astype(np.float32)
        cos += list((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))
    print("сверка Swin со старым кэшем: косинус медиана", round(float(np.median(cos)), 3), "p5", round(float(np.percentile(cos, 5)), 3))
    X = {"swin": cat["sw"], "vj_mean": cat["vm"], "vj_pool": cat["vp"],
         "swin+vj_mean": np.concatenate([cat["sw"], cat["vm"]], 1), "swin+vj_pool": np.concatenate([cat["sw"], cat["vp"]], 1)}
    res, sc = {}, {}
    for n, x in X.items():
        best = None
        for c in (1e-4, 1e-3, 1e-2, 1e-1):
            oof = np.zeros(tr.sum())
            for a, b in GroupKFold(5).split(x[tr], y[tr], g[tr]):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=300))
                oof[b] = m.fit(x[tr][a], y[tr][a]).decision_function(x[tr][b])
            r, au = recall_auc(oof, y[tr])
            if best is None or (r, au) > best[:2]:
                best = (r, au, c)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best[2], class_weight="balanced", max_iter=300)).fit(x[tr], y[tr])
        sc[n] = m.decision_function(x[de])
        r, au = recall_auc(sc[n], y[de])
        res[n] = {"C": best[2], "train_oof_recall": round(best[0], 3), "train_oof_auc": round(best[1], 4),
                  "dev_recall": round(r, 3), "dev_auc": round(au, 4)}
        print(n, res[n], flush=True)
    pick = max((n for n in X if n != "swin"), key=lambda n: (res[n]["train_oof_recall"], res[n]["train_oof_auc"]))
    gd, yd = g[de], y[de]
    ids, inv = np.unique(gd, return_inverse=True)
    rng, dr, da = np.random.default_rng(SEED), [], []
    for _ in range(1000):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inv].astype(float)
        a, b = recall_auc(sc[pick], yd, w), recall_auc(sc["swin"], yd, w)
        dr.append(a[0] - b[0]); da.append(a[1] - b[1])
    d = res[pick]["dev_recall"] - res["swin"]["dev_recall"]
    lo, hi = np.percentile(dr, [5, 95])
    ok = d >= GATE_PP and lo > 0
    out = {"variants": res, "pick": pick, "diff_recall": round(d, 3), "ci90": [round(float(lo), 3), round(float(hi), 3)],
           "diff_auc_ci90": [round(float(v), 4) for v in np.percentile(da, [5, 95])], "go": bool(ok)}
    (OUT.parent / "pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "variants"}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("extract", "speed", "fit"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.extract:
        extract(args.limit, args.batch, args.workers)
    if args.speed:
        speed()
    if args.fit:
        fit()
