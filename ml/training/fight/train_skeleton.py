"""M2: скелетная модель подозрения драки — обучение на RWF-2000 dev (метки на уровне ролика).

Данные: скелеты из training/common/extract_poses.py (тот же конвейер, что в работе). Для каждого ролика
проходим кадры так же, как правило fight: окно window_s, группы близких людей (find_groups), и каждые
--stride кадров берём тензор группы (fight_features.group_tensor). Ролик = «мешок» окон.

Метка есть только у ролика (драка / нет), а в ролике с дракой есть и окна без драки (зрители, начало).
Поэтому обучаем как multiple-instance: оценка ролика = среднее top-k логитов его окон, BCE с меткой ролика.
Так же правило и работает: подозрение, если хоть одно окно выше порога.

Деление: источники RWF (видео YouTube, из которого нарезаны клипы) целиком в train или val, seed 0.
test (авторский val RWF, fight_test_v1) — не трогаем: один раз после выбора.

    python training/fight/train_skeleton.py --name m2_v1

Выход: weights/fight_skeleton_<name>.pt (веса + настройки признаков + метрики val),
data/splits/fight_m2_{train,val}.txt, строка в reports/experiments_fight.csv, runs/fight/<name>/val_scores.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vision.analytics.fight_features import FEAT, PERSONS, T_STEPS, flip_x, group_tensor  # noqa: E402
from vision.analytics.fight_scorer import FrameObs, candidate_groups  # noqa: E402
from vision.eval.datasets import read_manifest  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def source_of(file: str) -> str:
    return Path(file).stem.rsplit("_", 1)[0]


def clip_windows(npz: Path, window_s: float, close_k: float, stride: int, max_win: int,
                 rng: random.Random, solo: bool = False) -> np.ndarray:
    """Окна группы так, как их видит правило fight. -> (n, T, P, F) float16."""
    d = np.load(npz)
    per_frame: list[list[int]] = [[] for _ in range(len(d["t"]))]
    for j, f in enumerate(d["fi"]):
        per_frame[f].append(j)
    window: deque[FrameObs] = deque()
    out = []
    for i, t in enumerate(d["t"]):
        ts = T0 + timedelta(seconds=float(t))
        idx = per_frame[i]
        boxes = {int(d["tid"][j]): tuple(map(float, d["box"][j])) for j in idx}
        poses = {int(d["tid"][j]): d["kpt"][j] for j in idx if d["has_kpt"][j]}
        window.append(FrameObs(ts, boxes, poses))
        while (ts - window[0].ts).total_seconds() > window_s:
            window.popleft()
        if i % stride or len(window) < 3:
            continue
        for g in candidate_groups(boxes, close_k, solo):
            out.append(group_tensor(list(window), g))
    if len(out) > max_win:
        out = rng.sample(out, max_win)
    return np.asarray(out, np.float16).reshape(-1, T_STEPS, PERSONS, FEAT)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def recall_at_fpr(scores, labels, fpr: float) -> tuple[float, float]:
    """Порог, при котором ложных роликов (не драк с подозрением) не больше fpr, и полнота при нём."""
    neg = np.sort(scores[labels == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    thr = float(neg[k]) + 1e-6 if k < len(neg) else 0.0
    return thr, float((scores[labels == 1] >= thr).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32, help="роликов в батче")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--stride", type=int, default=2, help="окно каждые N кадров (8 кадр/с: 2 = 4 раза в с)")
    ap.add_argument("--max-win", type=int, default=24, help="не больше окон с ролика (память)")
    ap.add_argument("--window-s", type=float, default=2.0)
    ap.add_argument("--close-k", type=float, default=1.0)
    ap.add_argument("--solo", action="store_true", help="окна и для одиночек (правило fight с solo: true)")
    ap.add_argument("--val-stride", type=int, default=1,
                    help="val: окна каждые N кадров без ограничения числа — как правило на каждом кадре")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    import torch
    from torch import nn

    from vision.analytics.fight_model import FightGRU

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    poses_dir = ROOT / "data" / "processed" / "fight" / "poses"
    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv") if r.task == "fight" and r.split == "dev"]
    rows = [r for r in rows if (poses_dir / f"{r.video_id}.npz").exists()]
    if not rows:
        sys.exit("нет скелетов: сначала training/common/extract_poses.py --task fight --split dev")

    srcs = sorted({source_of(r.file) for r in rows})
    rng.shuffle(srcs)
    val_src = set(srcs[:round(len(srcs) * args.val)])
    split = {r.video_id: "val" if source_of(r.file) in val_src else "train" for r in rows}
    for s in ("train", "val"):
        ids = sorted(v for v, x in split.items() if x == s)
        (ROOT / "data" / "splits" / f"fight_m2_{s}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    solo = "_solo" if args.solo else ""
    cache = ROOT / "data" / "processed" / "fight" / f"bags_s{args.stride}_w{args.max_win}_vs{args.val_stride}{solo}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        bags = dict(zip(z["ids"], z["bags"]))
    else:
        print(f"окна групп из {len(rows)} роликов...", flush=True)
        bags = {}
        for n, r in enumerate(rows, 1):
            is_val = split[r.video_id] == "val"                # val — как правило: все окна, без ограничения
            bags[r.video_id] = clip_windows(poses_dir / f"{r.video_id}.npz", args.window_s, args.close_k,
                                            args.val_stride if is_val else args.stride,
                                            10 ** 6 if is_val else args.max_win, rng, args.solo)
            if n % 200 == 0:
                print(f"  {n}/{len(rows)}", flush=True)
        arr = np.empty(len(bags), object)
        arr[:] = list(bags.values())
        np.savez(cache, ids=np.array(list(bags)), bags=arr)
    label = {r.video_id: int(r.label == "positive") for r in rows}
    empty = {s: sum(1 for v in bags if split[v] == s and len(bags[v]) == 0) for s in ("train", "val")}
    print(f"роликов: train {sum(1 for v in split.values() if v == 'train')}, val {sum(1 for v in split.values() if v == 'val')}; "
          f"без групп (модель их не видит): {empty}; окон: {sum(len(b) for b in bags.values())}", flush=True)

    train = [v for v in bags if split[v] == "train" and len(bags[v])]
    val = [v for v in bags if split[v] == "val"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = FightGRU().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    def clip_logits(ids, augment: bool):
        xs, owner = [], []
        for k, v in enumerate(ids):
            b = bags[v].astype(np.float32)
            if augment:
                if rng.random() < 0.5:
                    b = flip_x(b)
                if rng.random() < 0.5:                         # порядок людей — не главное
                    b = b[:, :, rng.sample(range(PERSONS), PERSONS)]
                b = b * np.float32(rng.uniform(0.9, 1.1))      # масштаб группы
                b[..., -1] = (b[..., -1] > 0).astype(np.float32)   # «есть» остаётся 0/1
            xs.append(b)
            owner += [k] * len(b)
        logits = model(torch.from_numpy(np.concatenate(xs)).to(dev))
        owner_t = torch.tensor(owner, device=dev)
        out = []
        for k in range(len(ids)):
            lk = logits[owner_t == k]
            out.append(lk.topk(min(args.topk, len(lk))).values.mean())
        return torch.stack(out)

    def evaluate():
        model.eval()
        scores = []
        with torch.no_grad():
            for v in val:
                if not len(bags[v]):
                    scores.append(0.0)                           # нет групп — правило не сработает
                    continue
                p = torch.sigmoid(model(torch.from_numpy(bags[v].astype(np.float32)).to(dev)))
                scores.append(float(p.max()))                    # как правило: хоть одно окно выше порога
        s, y = np.array(scores), np.array([label[v] for v in val])
        return s, y

    best, best_state, bad, log = -1.0, None, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        tot = 0.0
        for i in range(0, len(train), args.batch):
            ids = train[i:i + args.batch]
            loss = bce(clip_logits(ids, True), torch.tensor([float(label[v]) for v in ids], device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(ids)
        s, y = evaluate()
        a = auc(s, y)
        thr10, r10 = recall_at_fpr(s, y, 0.10)
        log.append({"epoch": ep, "loss": round(tot / len(train), 4), "val_auc": round(a, 4), "recall@fpr10": round(r10, 3)})
        print(f"эпоха {ep:2d}  loss {tot / len(train):.4f}  val AUC {a:.3f}  полнота при 10% ложных роликов {r10:.3f}",
              flush=True)
        if best_state is None or a > best:
            best, bad = a, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"ранняя остановка: {args.patience} эпох без улучшения AUC", flush=True)
                break

    model.load_state_dict(best_state)
    s, y = evaluate()
    metrics = {"val_auc": round(auc(s, y), 4)}
    for f in (0.05, 0.10, 0.20):
        thr, rec = recall_at_fpr(s, y, f)
        metrics[f"fpr{int(f * 100)}"] = {"thr": round(thr, 4), "recall": round(rec, 3)}
    best_ep = max(log, key=lambda r: r["val_auc"])["epoch"]
    out = ROOT / "weights" / f"fight_skeleton_{args.name}.pt"
    torch.save({"state_dict": best_state, "arch": "FightGRU",
                "features": {"steps": T_STEPS, "persons": PERSONS, "feat": FEAT, "kpt_conf": 0.3,
                             "window_s": args.window_s, "close_k": args.close_k, "solo": args.solo},
                "val": metrics, "args": vars(args)}, out)
    run = ROOT / "runs" / "fight" / args.name
    run.mkdir(parents=True, exist_ok=True)
    with (run / "val_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "label", "score", "windows"])
        for v, sc in zip(val, s):
            w.writerow([v, label[v], round(float(sc), 4), len(bags[v])])
    (run / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    exp = ROOT / "reports" / "experiments_fight.csv"
    new = not exp.exists()
    with exp.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["id", "date", "model", "data", "params", "best_epoch", "val", "weights", "note"])
        w.writerow([f"fight-{args.name}", f"{datetime.now():%Y-%m-%d %H:%M}", "FightGRU (skeleton)",
                    f"RWF-2000 dev, train {len(train)} / val {len(val)} роликов (по источникам)",
                    json.dumps({k: vars(args)[k] for k in ("epochs", "lr", "batch", "topk", "stride", "max_win", "seed")}),
                    best_ep, json.dumps(metrics, ensure_ascii=False), out.relative_to(ROOT).as_posix(), args.note])
    print(f"лучшая эпоха {best_ep}: {json.dumps(metrics, ensure_ascii=False)}")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
