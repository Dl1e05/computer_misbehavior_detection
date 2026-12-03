"""M3: видео-модель подтверждения драки (Kinetics-400: r2plus1d_18 или swin3d_t), дообучение на RWF-2000 dev.

1) --prepare: из каждого ролика dev вырезаем клипы 16 кадров (2 с при 8 кадр/с) — ТЕ ЖЕ кадры и группы, что
   видит правило fight (скелеты/треки из training/common/extract_poses.py, кандидаты групп с solo):
   кроп вокруг группы (fight_video.crop_box/cut) — так ступень 2 работает в правиле; плюс 1 клип «весь кадр»
   (только для обучения: в роликах, где группу не видно, тоже есть сигнал). train: до 3 групп-клипов на ролик,
   val: до 6. Сохраняем uint8 (16, 112, 112, 3) в data/processed/fight/m3_clips/.
2) обучение: этап 1 — только последний слой (--head-epochs), этап 2 — вся сеть с малым lr, ранняя остановка
   по AUC роликов на val. Оценка ролика = максимум по его клипам-группам (как подтверждение эпизода).
   Деление — то же, что у M2 (data/splits/fight_m2_{train,val}.txt, по источникам). test не трогаем.

    python training/fight/train_video.py --prepare
    python training/fight/train_video.py --name m3_v1
    # M3 v2 (FIGHT_M3_V2.md): 6 окон на ролик train + негативы MEVA mine (сначала extract_poses.py --meva-mine)
    python training/fight/train_video.py --prepare --clips-dir m3_clips_v2 --train-groups 6 --meva-neg 24
    python training/fight/train_video.py --clips-dir m3_clips_v2 --name m3_v2
    # M3 v3 (FIGHT_M3_V3.md): Swin3D-T, кроп 224, 6 окон + 2 «весь кадр» на ролик train, val — max по группам и кадру
    python training/fight/train_video.py --prepare --clips-dir m3_clips_v3 --size 224 --train-groups 6 --train-full 2
    python training/fight/train_video.py --clips-dir m3_clips_v3 --arch swin3d_t --val-full --batch 4 --head-epochs 1 --lr 5e-5 --name m3_v3
    # M3 v4: та же Swin3D-T, но дольше только голова, lr 1e-5, label smoothing, выбор эпохи — по полноте при 5% ложных
    python training/fight/train_video.py --clips-dir m3_clips_v3 --arch swin3d_t --val-full --batch 4 --head-epochs 3 --lr 1e-5 --label-smoothing 0.1 --select r5 --patience 3 --name m3_v4
    # M3 v5: негативы MEVA mine с кропом 224, дальше — cache_features.py и train_head.py
    python training/fight/train_video.py --prepare --meva-only --clips-dir m3_clips_v3_meva --size 224 --meva-neg 24 --train-full 4
    # M3 v6: Bus Violence + AIRTLab (сначала scripts/prepare_fight_extra.py и extract_poses.py --extra)
    python training/fight/train_video.py --prepare --extra-only --clips-dir m3_clips_v6_extra --size 224 --train-groups 6 --train-full 2

Выход: weights/fight_video_<name>.pt, runs/fight/<name>/{val_scores.csv, log.json}, строка в experiments_fight.csv.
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

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vision.analytics.fight_scorer import FrameObs, candidate_groups  # noqa: E402
from vision.analytics.fight_video import ARCHS, STEPS, crop_box, cut, full_frame, to_input  # noqa: E402
from vision.eval.datasets import read_manifest  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
CLIPS_ROOT = ROOT / "data" / "processed" / "fight"
POSES = ROOT / "data" / "processed" / "fight" / "poses"


def split_ids() -> dict[str, str]:
    out = {}
    for s in ("train", "val"):
        for v in (ROOT / "data" / "splits" / f"fight_m2_{s}.txt").read_text(encoding="utf-8").split():
            out[v] = s
    return out


def plan_clip(npz: Path, n_groups: int, rng: random.Random, window_s: float = 2.0, close_k: float = 1.0):
    """-> (кадры t, [(конечный индекс, группа, рамка кропа в пикселях)]) — окна, как их видит правило."""
    d = np.load(npz)
    w, h = (int(v) for v in d["wh"])
    per = [[] for _ in range(len(d["t"]))]
    for j, f in enumerate(d["fi"]):
        per[f].append(j)
    window: deque[FrameObs] = deque()
    cands = []
    for i, t in enumerate(d["t"]):
        ts = T0 + timedelta(seconds=float(t))
        boxes = {int(d["tid"][j]): tuple(map(float, d["box"][j])) for j in per[i]}
        window.append(FrameObs(ts, boxes))
        while (ts - window[0].ts).total_seconds() > window_s:
            window.popleft()
        if len(window) < STEPS // 2:
            continue
        for g in candidate_groups(boxes, close_k, solo=True):
            box = crop_box(list(window), g, (w, h))
            if box is not None:
                cands.append((i, g, box))
    if len(cands) > n_groups:                                   # равномерно по времени, с разными группами
        cands = [cands[k] for k in sorted(rng.sample(range(len(cands)), n_groups))]
    return d["t"], cands


def read_frames(path: str, times: np.ndarray, need: set[int]) -> dict[int, np.ndarray]:
    """Кадры ролика с номерами need (по времени кадров конвейера times)."""
    cap = cv2.VideoCapture(str(ROOT / path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    want = {int(round(float(times[i]) * fps)): i for i in need}
    out, k = {}, 0
    last = max(want) if want else -1
    while k <= last:
        ok = cap.grab()
        if not ok:
            break
        if k in want:
            ok, f = cap.retrieve()
            if ok:
                out[want[k]] = f
        k += 1
    cap.release()
    return out


def full_ends(last: int, n: int) -> list[int]:
    """Конечные кадры окон «весь кадр»: 1 — середина ролика (как в m3_v1), n — равномерно."""
    if n == 1:
        return [min(last, max(STEPS - 1, last // 2 + STEPS // 2))]
    return sorted({min(last, max(STEPS - 1, round((last + 1) * (k + 1) / (n + 1)) + STEPS // 2)) for k in range(n)})


def prepare(seed: int, clips: Path, limit: int = 0, train_groups: int = 3, meva_neg: int = 0,
            size: int = 112, train_full: int = 1, meva_only: bool = False, extra_only: bool = False) -> None:
    v1 = train_groups == 3 and meva_neg == 0                       # m3_v1: один rng на всё (как было)
    rng0 = random.Random(seed)
    split = split_ids()
    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv")
            if r.task == "fight" and r.video_id in split and (POSES / f"{r.video_id}.npz").exists()]
    if limit:
        rows = rows[:limit]
    if meva_only or extra_only:                                    # v5/v6: только новые ролики (RWF уже нарезан)
        rows = []
    if extra_only:                                                 # v6: Bus Violence + AIRTLab, все — train
        sys.path.insert(0, str(ROOT / "training" / "common"))
        from extract_poses import extra_rows

        rows = [r for r in extra_rows() if (POSES / f"{r.video_id}.npz").exists()]
        print(f"доп. роликов со скелетами: {len(rows)}", flush=True)
        for r in rows:
            split[r.video_id] = "train"
        rows = rows[:limit] if limit else rows
    if meva_neg:                                                   # негативы: залы MEVA, которых нет в dev/test
        sys.path.insert(0, str(ROOT / "training" / "common"))
        from extract_poses import meva_mine_rows

        mine = [r for r in meva_mine_rows() if (POSES / f"{r.video_id}.npz").exists()]
        print(f"MEVA mine со скелетами: {len(mine)}", flush=True)
        for r in mine:
            r.label, split[r.video_id] = "negative", "train"
        rows += mine[:limit] if limit else mine
    clips.mkdir(parents=True, exist_ok=True)
    index = []
    for n, r in enumerate(rows, 1):
        s = split[r.video_id]
        rng = rng0 if v1 else random.Random(f"{seed}:{r.video_id}")   # v2: окна ролика не зависят от остальных
        k_groups = meva_neg if r.video_id.startswith("mevamine-") else (train_groups if s == "train" else 6)
        times, cands = plan_clip(POSES / f"{r.video_id}.npz", k_groups, rng)
        need = {j for i, _, _ in cands for j in range(max(0, i - STEPS + 1), i + 1)}
        ends = full_ends(len(times) - 1, train_full if s == "train" else 1)   # окна «весь кадр»
        for e in ends:
            need |= set(range(max(0, e - STEPS + 1), e + 1))
        frames = read_frames(r.file, times, need)
        label = int(r.label == "positive")
        for k, (i, g, box) in enumerate(cands):
            ims = [frames[j] for j in range(max(0, i - STEPS + 1), i + 1) if j in frames]
            if len(ims) >= STEPS // 2:
                f = clips / f"{r.video_id}_g{k}.npy"
                np.save(f, cut(ims, box, size))
                index.append([r.video_id, f.name, "group", label, s])
        for k, e in enumerate(ends):
            ims = [frames[j] for j in range(max(0, e - STEPS + 1), e + 1) if j in frames]
            if len(ims) >= STEPS // 2:
                f = clips / (f"{r.video_id}_full.npy" if k == 0 else f"{r.video_id}_full{k}.npy")
                np.save(f, full_frame(ims, size))
                index.append([r.video_id, f.name, "full", label, s])
        if n % 100 == 0:
            print(f"  {n}/{len(rows)} роликов, клипов {len(index)}", flush=True)
    with (clips / "index.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "file", "kind", "label", "split"])
        w.writerows(index)
    print(f"клипов: {len(index)} -> {clips.relative_to(ROOT)}")


class Clips:
    """Клипы из index.csv; на уровне модуля — чтобы DataLoader с процессами работал на Windows."""

    def __init__(self, items, augment, root: Path, arch: str = "r2plus1d_18"):
        self.items, self.augment, self.root, self.arch = items, augment, root, arch

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch

        r = self.items[i]
        x = np.load(self.root / r["file"])
        if self.augment:
            if random.random() < 0.5:
                x = x[:, :, ::-1]
            x = np.clip(x.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20), 0, 255)
            x = x.astype(np.uint8)
        return torch.from_numpy(to_input(x, self.arch)), int(r["label"])


def auc(scores, labels) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--clips-dir", default="m3_clips", help="папка клипов в data/processed/fight (v2: m3_clips_v2)")
    ap.add_argument("--train-groups", type=int, default=3, help="prepare: окон-групп на ролик train")
    ap.add_argument("--meva-neg", type=int, default=0, help="prepare: окон на запись MEVA mine (негативы), 0 — нет")
    ap.add_argument("--size", type=int, default=112, help="prepare: сторона кропа (r2plus1d_18 — 112, swin3d_t — 224)")
    ap.add_argument("--train-full", type=int, default=1, help="prepare: окон «весь кадр» на ролик train")
    ap.add_argument("--meva-only", action="store_true", help="prepare: только MEVA mine (с --meva-neg)")
    ap.add_argument("--extra-only", action="store_true", help="prepare: только data/raw/fight_extra.csv (v6)")
    ap.add_argument("--arch", default="r2plus1d_18", choices=list(ARCHS))
    ap.add_argument("--val-full", action="store_true", help="оценка ролика val = max по группам И «всему кадру»")
    ap.add_argument("--limit", type=int, default=0, help="prepare: только первые N роликов (проверка)")
    ap.add_argument("--name")
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--select", default="auc", choices=["auc", "r5"],
                    help="выбор эпохи: auc — AUC роликов val по эпохам всей сети (v1–v3); "
                         "r5 — полнота при 5%% ложных роликов val (рабочая зона), по всем эпохам, при равенстве — AUC")
    args = ap.parse_args()
    if args.prepare:
        prepare(args.seed, CLIPS_ROOT / args.clips_dir, args.limit, args.train_groups, args.meva_neg, args.size,
                args.train_full, args.meva_only, args.extra_only)
        return
    if not args.name:
        ap.error("--name обязателен для обучения")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from vision.analytics.fight_video import build_model, head

    torch.manual_seed(args.seed)
    clips = CLIPS_ROOT / args.clips_dir
    rows = list(csv.DictReader((clips / "index.csv").open(encoding="utf-8")))
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val" and (r["kind"] == "group" or args.val_full)]
    size = np.load(clips / rows[0]["file"], mmap_mode="r").shape[1]
    val_labels = {r.video_id: int(r.label == "positive") for r in read_manifest(ROOT / "data" / "manifest.csv")
                  if r.task == "fight"}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=True, arch=args.arch).to(dev)
    tl = DataLoader(Clips(train, True, clips, args.arch), batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, persistent_workers=args.workers > 0)
    vl = DataLoader(Clips(val, False, clips, args.arch), batch_size=args.batch * 2, num_workers=args.workers)
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    def run_epoch(opt):
        model.train()
        tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = ce(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot, n = tot + float(loss.detach()) * len(y), n + len(y)
        return tot / n

    def evaluate():
        model.eval()
        probs = []
        with torch.no_grad():
            for x, _ in vl:
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    probs += torch.softmax(model(x.to(dev)).float(), 1)[:, 1].tolist()
        per = {}
        for r, p in zip(val, probs):
            per[r["video_id"]] = max(per.get(r["video_id"], 0.0), p)
        lab = {r["video_id"]: int(r["label"]) for r in val}
        for v, sp in split_ids().items():                          # ролики val без людей (нет кропа) = 0:
            if sp == "val" and v not in per:                       # доли ложных — от всех роликов val
                per[v], lab[v] = 0.0, val_labels[v]
        ids = sorted(per)
        return ids, np.array([per[v] for v in ids]), np.array([lab[v] for v in ids])

    log, best, best_state, bad = [], -1.0, None, 0
    for p in model.parameters():                                   # этап 1: только последний слой
        p.requires_grad = False
    for p in head(model).parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(head(model).parameters(), lr=args.lr_head)
    total = args.head_epochs + args.epochs
    for ep in range(1, total + 1):
        if ep == args.head_epochs + 1:                             # этап 2: вся сеть, малый lr
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            bad = 0                                                # терпение — только для этапа 2
        loss = run_epoch(opt)
        ids, s, y = evaluate()
        a = auc(s, y)
        neg = np.sort(s[y == 0])[::-1]
        thr = neg[int(0.05 * len(neg))] + 1e-6
        r5 = float((s[y == 1] >= thr).mean())
        log.append({"epoch": ep, "loss": round(loss, 4), "val_auc": round(a, 4), "recall@fpr5": round(r5, 3)})
        print(f"эпоха {ep:2d} ({'голова' if ep <= args.head_epochs else 'вся сеть'})  loss {loss:.4f}  "
              f"val AUC {a:.3f}  полнота при 5% ложных роликов {r5:.3f}", flush=True)
        key = a if args.select == "auc" else (r5, a)
        if ep > args.head_epochs or args.select == "r5":
            if best_state is None or key > best:
                best, bad = key, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience and ep > args.head_epochs:
                    print(f"ранняя остановка: {args.patience} эпох без улучшения ({args.select})", flush=True)
                    break

    model.load_state_dict(best_state)
    ids, s, y = evaluate()
    metrics = {"val_auc": round(auc(s, y), 4), "val_videos": len(ids)}
    for f in (0.02, 0.05, 0.10):
        neg = np.sort(s[y == 0])[::-1]
        thr = float(neg[int(f * len(neg))]) + 1e-6
        metrics[f"fpr{int(f * 100)}"] = {"thr": round(thr, 4), "recall": round(float((s[y == 1] >= thr).mean()), 3)}
    if args.select == "auc":
        best_ep = max((r for r in log if r["epoch"] > args.head_epochs), key=lambda r: r["val_auc"])["epoch"]
    else:
        best_ep = max(log, key=lambda r: (r["recall@fpr5"], r["val_auc"]))["epoch"]
    out = ROOT / "weights" / f"fight_video_{args.name}.pt"
    torch.save({"state_dict": best_state, "arch": args.arch, "input": {"steps": STEPS, "size": size},
                "val": metrics, "args": vars(args)}, out)
    run = ROOT / "runs" / "fight" / args.name
    run.mkdir(parents=True, exist_ok=True)
    with (run / "val_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "label", "score"])
        w.writerows([v, int(l), round(float(sc), 4)] for v, l, sc in zip(ids, y, s))
    (run / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    with (ROOT / "reports" / "experiments_fight.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([
            f"fight-{args.name}", f"{datetime.now():%Y-%m-%d %H:%M}", f"{args.arch} (Kinetics-400) + RWF, кроп {size}",
            f"RWF-2000 dev клипы групп: train {len(train)} (из них MEVA mine "
            f"{sum(r['video_id'].startswith('mevamine-') for r in train)}) / val {len(val)}; {args.clips_dir}",
            json.dumps({k: vars(args)[k] for k in ("head_epochs", "epochs", "lr_head", "lr", "batch", "seed",
                                                   "val_full", "label_smoothing", "select")}),
            best_ep, json.dumps(metrics, ensure_ascii=False), out.relative_to(ROOT).as_posix(), args.note])
    print(f"лучшая эпоха {best_ep}: {json.dumps(metrics, ensure_ascii=False)}")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
