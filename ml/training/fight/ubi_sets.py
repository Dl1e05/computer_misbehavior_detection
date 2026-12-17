"""M3 v7: наборы обучения из UBI-Fights без разметки по кадрам (после ubi_windows.py и check_ubi_leaks.py).

Правило — FIGHT_M3_V3.md, «M3 v7» (записано до обучения):
- исключаем видео из data/raw/ubi_fights/exclude.csv (совпали с SCF test / RWF val);
- откладываем 20% видео (по номеру: id % 5 == 0, отдельно fight и normal) — только для сведения;
- «не драка»: окна обычных видео, не больше MAX_NEG на видео (случайно, seed 0);
- «драка»: окна видео с дракой с наибольшей оценкой модели TEACHER (F): top-10% окон (не меньше 1),
  и только с оценкой >= POS_MIN; остальные окна видео с дракой не берём.

    python training/fight/ubi_sets.py
    python training/fight/ubi_sets.py --v8   # M3 v8: окна по нашей разметке интервалов (FIGHT_UBI.md, «M3 v8»)

Выход: data/processed/fight/feats_swin3d_t/{m3_ubi_neg,m3_ubi_pos,m3_ubi_holdout}.npz (как кэш cache_features:
video_id, label, x, x_flip — у UBI без отражения, x_flip = x) и сводка.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training" / "fight"))

from ubi_windows import OUT, RAW  # noqa: E402

FEATS = ROOT / "data" / "processed" / "fight" / "feats_swin3d_t"
TEACHER = ROOT / "weights" / "fight_video_m3_v5m_mlp.pt"
MAX_NEG, TOP, POS_MIN, SEED = 200, 0.10, 0.5, 0


def teacher():
    """Голова F на признаках (Swin3D-T заморожена — признаки те же)."""
    import torch

    from vision.analytics.fight_video import make_head

    ck = torch.load(TEACHER, map_location="cpu", weights_only=False)
    head = make_head(768, int(ck.get("head_hidden", 0)))
    head.load_state_dict({k[5:]: v for k, v in ck["state_dict"].items() if k.startswith("head.")})
    head.eval()

    def score(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(head(torch.from_numpy(x.astype(np.float32))), 1)[:, 1].numpy()
    return score


def save(name: str, vids: list, labels: list, xs: list) -> None:
    x = np.concatenate(xs).astype(np.float32) if xs else np.zeros((0, 768), np.float32)
    np.savez(FEATS / f"{name}.npz", video_id=np.array(vids), label=np.array(labels, np.int64), x=x, x_flip=x,
             split=np.array(["train"] * len(vids)))


WIN_S, POS_OVERLAP, MARGIN_S = 2.0, 1.0, 3.0


def v8() -> None:
    """Окна train/dev UBI по интервалам: «драка» — пересечение с интервалом >= 1 с; «не драка» — обычные видео
    (train: <= MAX_NEG на видео) и окна видео с дракой вне интервалов с запасом >= 3 с (трудные негативы)."""
    ml = ROOT
    roles = {r["video_id"]: r["role"] for r in csv.DictReader((ml / "data/splits/fight_ubi_roles.csv").open(encoding="utf-8"))}
    status = {r["video_id"]: r["status"] for r in csv.DictReader((ml / "data/annotations/ubi_fight_status.csv").open(encoding="utf-8"))}
    ivs: dict[str, list] = {}
    for r in csv.DictReader((ml / "data/annotations/ubi_fight_intervals.csv").open(encoding="utf-8")):
        ivs.setdefault(r["video_id"], []).append((float(r["start_s"]), float(r["end_s"])))
    rng = np.random.default_rng(SEED)
    sets = {k: ([], [], []) for k in ("m3_ubi8_pos", "m3_ubi8_neg", "m3_ubi8_hneg", "m3_ubi8_dev")}
    dev_kind = []
    skipped = 0
    for vid, role in sorted(roles.items()):
        if role not in ("train", "dev"):
            continue
        p = OUT / f"{vid}.npz"
        if not p.exists():
            skipped += 1
            continue
        d = np.load(p)
        x, t = d["x"], d["t"]
        if not len(x):
            continue
        fight = vid.startswith("ubi-f_")
        if fight and status.get(vid) != "done":
            continue
        if not fight:
            lab = np.zeros(len(x), np.int64)
            kind = np.zeros(len(x), np.int64)                         # 0 — обычное видео
        else:
            iv = ivs.get(vid, [])
            ov = np.array([max([max(0.0, min(te, e) - max(te - WIN_S, s)) for s, e in iv] or [0.0]) for te in t])
            far = np.array([all(te < s - MARGIN_S or te - WIN_S > e + MARGIN_S for s, e in iv) for te in t])
            lab = np.where(ov >= POS_OVERLAP, 1, np.where(far, 0, -1))
            kind = np.where(lab == 1, 2, 1)                           # 1 — вне драки в видео с дракой, 2 — драка
        keep = lab >= 0
        if role == "dev":
            tgt = sets["m3_ubi8_dev"]
            tgt[0].extend([vid] * int(keep.sum())); tgt[1].extend(lab[keep].tolist()); tgt[2].append(x[keep])
            dev_kind += kind[keep].tolist()
            continue
        if not fight:
            idx = np.sort(rng.choice(len(x), min(MAX_NEG, len(x)), replace=False))
            tgt = sets["m3_ubi8_neg"]
            tgt[0].extend([vid] * len(idx)); tgt[1].extend([0] * len(idx)); tgt[2].append(x[idx])
            continue
        for name, m in (("m3_ubi8_pos", lab == 1), ("m3_ubi8_hneg", lab == 0)):
            tgt = sets[name]
            tgt[0].extend([vid] * int(m.sum())); tgt[1].extend(lab[m].tolist()); tgt[2].append(x[m])
    for name, (v, lb, xs) in sets.items():
        save(name, v, lb, xs)
        print(f"{name}: окон {len(v)} (драка {sum(1 for q in lb if q == 1)}), видео {len(set(v))}")
    np.save(FEATS / "m3_ubi8_dev_kind.npy", np.array(dev_kind, np.int64))
    if skipped:
        print(f"нет окон (ubi_windows.py не прошёл): {skipped} видео")


def main() -> None:
    if "--v8" in sys.argv:
        v8()
        return
    exclude = set()
    ex = RAW / "exclude.csv"
    if ex.exists():
        exclude = {r["ubi_video"] for r in csv.DictReader(ex.open(encoding="utf-8"))}
    score = teacher()
    rng = np.random.default_rng(SEED)
    neg, pos, hold = ([], [], []), ([], [], []), ([], [], [])
    stats = {"videos": 0, "excluded": 0, "holdout": 0, "fight_no_pos": 0}
    pos_scores = []
    for p in sorted(OUT.glob("ubi-*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        vid = p.stem
        stats["videos"] += 1
        if vid in exclude:
            stats["excluded"] += 1
            continue
        d = np.load(p)
        x, fight = d["x"], bool(d["label"])
        if not len(x):
            continue
        if int(vid.split("_")[1]) % 5 == 0:                         # отложенные 20%: одна строка на окно
            stats["holdout"] += 1
            hold[0].extend([vid] * len(x))
            hold[1].extend([int(fight)] * len(x))
            hold[2].append(x)
            continue
        if not fight:
            idx = np.sort(rng.choice(len(x), min(MAX_NEG, len(x)), replace=False))
            neg[0].extend([vid] * len(idx))
            neg[1].extend([0] * len(idx))
            neg[2].append(x[idx])
            continue
        s = score(x)
        k = max(1, math.ceil(TOP * len(x)))
        idx = np.argsort(-s)[:k]
        idx = idx[s[idx] >= POS_MIN]
        if not len(idx):
            stats["fight_no_pos"] += 1
            continue
        pos[0].extend([vid] * len(idx))
        pos[1].extend([1] * len(idx))
        pos[2].append(x[idx])
        pos_scores += list(s[idx])
    save("m3_ubi_neg", *neg)
    save("m3_ubi_pos", *pos)
    save("m3_ubi_holdout", *hold)
    print(f"видео UBI: {stats['videos']}, исключено (утечки) {stats['excluded']}, отложено {stats['holdout']}")
    print(f"«не драка»: {len(neg[0])} окон из {len(set(neg[0]))} видео; «драка»: {len(pos[0])} окон из "
          f"{len(set(pos[0]))} видео (без окон >= {POS_MIN}: {stats['fight_no_pos']}), оценка учителя: медиана "
          f"{np.median(pos_scores) if pos_scores else float('nan'):.3f}")
    print(f"отложено: {len(set(hold[0]))} видео, окон {len(hold[0])} -> {FEATS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
