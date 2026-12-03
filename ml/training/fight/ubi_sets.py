"""M3 v7: наборы обучения из UBI-Fights без разметки по кадрам (после ubi_windows.py и check_ubi_leaks.py).

Правило — FIGHT_M3_V3.md, «M3 v7» (записано до обучения):
- исключаем видео из data/raw/ubi_fights/exclude.csv (совпали с SCF test / RWF val);
- откладываем 20% видео (по номеру: id % 5 == 0, отдельно fight и normal) — только для сведения;
- «не драка»: окна обычных видео, не больше MAX_NEG на видео (случайно, seed 0);
- «драка»: окна видео с дракой с наибольшей оценкой модели TEACHER (F): top-10% окон (не меньше 1),
  и только с оценкой >= POS_MIN; остальные окна видео с дракой не берём.

    python training/fight/ubi_sets.py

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


def main() -> None:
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
