"""M3 v5/v6: голова поверх замороженной Swin3D-T — на кэше признаков (cache_features.py), секунды на вариант.

Сетки из FIGHT_M3_V3.md (записаны до обучения), голова {линейная, MLP 768->256->2}:
- v5 (--grid): train = RWF {без / с MEVA mine негативами};
- v6 (--grid v6): train = RWF + Bus Violence + AIRTLab {без / с MEVA mine};
- v7 (--grid v7): train = RWF + MEVA mine + UBI-Fights «не драка» {без / с UBI «драка»} (ubi_sets.py);
  для сведения — AUC видео на отложенных 20% UBI (реальные камеры).
- v8 (--grid v8, FIGHT_UBI.md «M3 v8»): train = RWF + MEVA mine + UBI train по НАШИМ интервалам
  (ubi_sets.py --v8) {без / с трудными негативами из видео с дракой}; эпоха, вариант и confirm_thr — по окнам
  UBI dev (полнота «драки» при 1% ложных окон), RWF val — для сведения.
Рецепт один: AdamW lr 1e-3, wd 1e-4, label smoothing 0.1, батч 128, 40 эпох; train — клип и
его отражение. Эпоха — по полноте при 5% ложных роликов val (при равенстве — AUC). Оценка ролика val = max по
его клипам (группы и «весь кадр»), как у m3_v4.

    python training/fight/train_head.py --grid          # v5
    python training/fight/train_head.py --grid v6       # v6
    python training/fight/train_head.py --grid v7       # v7

Выход на вариант: weights/fight_video_<name>.pt (Swin3D-T Kinetics + голова — обычный чекпойнт M3),
runs/fight/<name>/{val_scores.csv, log.json}, строка в experiments_fight.csv; в конце — сводка сетки.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training" / "fight"))

from train_video import STEPS, auc, split_ids  # noqa: E402
from vision.analytics.fight_video import build_model, make_head  # noqa: E402

FEATS = ROOT / "data" / "processed" / "fight" / "feats_swin3d_t"
ARCH, SIZE = "swin3d_t", 224
MEVA, EXTRA = "m3_clips_v3_meva", "m3_clips_v6_extra"
UBI_NEG, UBI_POS, UBI_HOLD = "m3_ubi_neg", "m3_ubi_pos", "m3_ubi_holdout"
U8P, U8N, U8H, U8DEV = "m3_ubi8_pos", "m3_ubi8_neg", "m3_ubi8_hneg", "m3_ubi8_dev"
DEV_FPR = 0.01
GRIDS = {   # имя -> (доп. кэши признаков к RWF train, скрытый слой головы)
    "v5": [("m3_v5_lin", (), 0), ("m3_v5_mlp", (), 256), ("m3_v5m_lin", (MEVA,), 0), ("m3_v5m_mlp", (MEVA,), 256)],
    "v6": [("m3_v6_lin", (EXTRA,), 0), ("m3_v6_mlp", (EXTRA,), 256),
           ("m3_v6m_lin", (EXTRA, MEVA), 0), ("m3_v6m_mlp", (EXTRA, MEVA), 256)],
    "v7": [("m3_v7_lin", (MEVA, UBI_NEG), 0), ("m3_v7_mlp", (MEVA, UBI_NEG), 256),
           ("m3_v7p_lin", (MEVA, UBI_NEG, UBI_POS), 0), ("m3_v7p_mlp", (MEVA, UBI_NEG, UBI_POS), 256)],
    "v8": [("m3_v8_lin", (MEVA, U8P, U8N), 0), ("m3_v8_mlp", (MEVA, U8P, U8N), 256),
           ("m3_v8h_lin", (MEVA, U8P, U8N, U8H), 0), ("m3_v8h_mlp", (MEVA, U8P, U8N, U8H), 256)],
}


def window_recall(p: np.ndarray, y: np.ndarray, fpr: float = DEV_FPR) -> tuple[float, float]:
    """Порог: доля fpr окон «не драка» выше него; полнота окон «драка» при нём."""
    neg = np.sort(p[y == 0])[::-1]
    thr = float(neg[int(fpr * len(neg))]) + 1e-6
    return thr, float((p[y == 1] >= thr).mean())


def holdout_auc(prob_fn, hold: dict | None) -> float | None:
    """AUC видео «драка/нет» на отложенных UBI: оценка видео = max по его окнам."""
    if hold is None or not len(hold["label"]):
        return None
    p = prob_fn(hold["x"])
    per, lab = {}, {}
    for v, lb, pr in zip(hold["video_id"], hold["label"], p):
        per[v] = max(per.get(v, 0.0), float(pr))
        lab[v] = int(lb)
    ids = sorted(per)
    return round(auc(np.array([per[v] for v in ids]), np.array([lab[v] for v in ids])), 4)


def load(name: str) -> dict:
    d = np.load(FEATS / f"{name}.npz")
    return {k: d[k] for k in d.files}


def recall_at(s, y, k: int) -> tuple[float, float]:
    """Порог = (k+1)-я по величине оценка роликов «не драка» (k ложных проходят), полнота драк при нём."""
    neg = np.sort(s[y == 0])[::-1]
    thr = float(neg[k]) + 1e-6
    return thr, float((s[y == 1] >= thr).mean())


def train_one(name: str, extras: tuple, hidden: int, rwf: dict, cache: dict, args, hold: dict | None = None,
              udev: dict | None = None) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    tr = rwf["split"] == "train"
    xs, ys = [rwf["x"][tr], rwf["x_flip"][tr]], [rwf["label"][tr]] * 2
    for e in extras:                                               # доп. данные — целиком в train
        xs += [cache[e]["x"], cache[e]["x_flip"]]
        ys += [cache[e]["label"]] * 2
    x = torch.from_numpy(np.concatenate(xs)).float()
    y = torch.from_numpy(np.concatenate(ys)).long()
    va = rwf["split"] == "val"
    xv, vid = torch.from_numpy(rwf["x"][va]).float(), rwf["video_id"][va]
    val_ids = sorted(v for v, sp in split_ids().items() if sp == "val")
    lab = {v: 0 for v in val_ids}
    lab.update({v: int(lb) for v, lb in zip(vid, rwf["label"][va])})

    model = make_head(x.shape[1], hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    def evaluate():
        model.eval()
        with torch.no_grad():
            p = torch.softmax(model(xv), 1)[:, 1].numpy()
        per = dict.fromkeys(val_ids, 0.0)                         # ролик без клипов = 0
        for v, pr in zip(vid, p):
            per[v] = max(per[v], float(pr))
        return np.array([per[v] for v in val_ids]), np.array([lab[v] for v in val_ids])

    xd = torch.from_numpy(udev["x"].astype(np.float32)) if udev is not None else None

    def dev_scores():
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(xd), 1)[:, 1].numpy()

    log, best, best_state, best_ep = [], None, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(y))
        tot = 0.0
        for i in range(0, len(y), args.batch):
            j = perm[i:i + args.batch]
            loss = ce(model(x[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(j)
        s, yv = evaluate()
        a = auc(s, yv)
        r5 = recall_at(s, yv, int(0.05 * (yv == 0).sum()))[1]
        row = {"epoch": ep, "loss": round(tot / len(y), 4), "val_auc": round(a, 4), "recall@fpr5": round(r5, 3)}
        key = (r5, a)
        if udev is not None:
            pd_ = dev_scores()
            dr, da = window_recall(pd_, udev["label"])[1], auc(pd_, udev["label"])
            row.update({"ubi_dev_recall@1": round(dr, 3), "ubi_dev_auc": round(da, 4)})
            key = (dr, da)
        log.append(row)
        if best is None or key > best:
            best, best_ep = key, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    s, yv = evaluate()
    metrics = {"val_auc": round(auc(s, yv), 4), "val_videos": len(val_ids)}
    if udev is not None:
        pd_ = dev_scores()
        dthr, dr = window_recall(pd_, udev["label"])
        metrics["ubi_dev"] = {"thr@1": round(dthr, 4), "recall@1": round(dr, 3), "auc": round(auc(pd_, udev["label"]), 4)}
        for kind, nm in ((1, "outside_fp"), (0, "normal_fp")):           # где ложные окна при этом пороге
            m = udev["kind"] == kind
            metrics["ubi_dev"][nm] = round(float((pd_[m] >= dthr).mean()), 4) if m.any() else None
        metrics["ubi_dev"]["rwf_val_false_videos@thr"] = int((s[yv == 0] >= dthr).sum())
        metrics["ubi_dev"]["rwf_val_recall@thr"] = round(float((s[yv == 1] >= dthr).mean()), 3)

    def probs(xh):
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(torch.from_numpy(xh.astype(np.float32))), 1)[:, 1].numpy()
    ha = holdout_auc(probs, hold)
    if ha is not None:
        metrics["ubi_holdout_auc"] = ha
    for f in (0.02, 0.05, 0.10):
        thr, r = recall_at(s, yv, int(f * (yv == 0).sum()))
        metrics[f"fpr{int(f * 100)}"] = {"thr": round(thr, 4), "recall": round(r, 3)}

    full = build_model(pretrained=True, arch=ARCH, head_hidden=hidden)
    full.head.load_state_dict(model.state_dict())
    out = ROOT / "weights" / f"fight_video_{name}.pt"
    torch.save({"state_dict": full.state_dict(), "arch": ARCH, "input": {"steps": STEPS, "size": SIZE},
             "head_hidden": hidden, "val": metrics, "args": {**vars(args), "extras": list(extras), "hidden": hidden}},
               out)
    run = ROOT / "runs" / "fight" / name
    run.mkdir(parents=True, exist_ok=True)
    with (run / "val_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "label", "score"])
        w.writerows([v, int(lb), round(float(sc), 4)] for v, lb, sc in zip(val_ids, yv, s))
    (run / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    with (ROOT / "reports" / "experiments_fight.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([
            f"fight-{name}", f"{datetime.now():%Y-%m-%d %H:%M}",
            f"{ARCH} (Kinetics-400, заморожена) + голова {'MLP ' + str(hidden) if hidden else 'линейная'}, кроп {SIZE}",
            f"кэш признаков m3_clips_v3{''.join(' + ' + e for e in extras)}: "
            f"train {len(y)} (с отражениями) / val {len(vid)}",
            json.dumps({"lr": args.lr, "wd": args.wd, "label_smoothing": args.label_smoothing, "batch": args.batch,
                        "epochs": args.epochs, "seed": args.seed}),
            best_ep, json.dumps(metrics, ensure_ascii=False), out.relative_to(ROOT).as_posix(), "голова на кэше признаков"])
    thr2, r2 = recall_at(s, yv, 2)
    print(f"{name}: эпоха {best_ep}, AUC {metrics['val_auc']}, при <= 2/117 ложных: полнота {r2:.3f} "
          f"(thr {thr2:.4f}), при 5%: {metrics['fpr5']['recall']}"
          f"{', UBI отложенные AUC ' + str(ha) if ha is not None else ''} -> {out.relative_to(ROOT)}", flush=True)
    if udev is not None:
        print(f"    UBI dev окна: {metrics['ubi_dev']}", flush=True)
    out_d = {"name": name, "extras": extras, "hidden": hidden, "r2": r2, "thr2": thr2, "auc": metrics["val_auc"],
             "r5": metrics["fpr5"]["recall"]}
    if udev is not None:
        out_d.update({"dev_r1": metrics["ubi_dev"]["recall@1"], "dev_auc": metrics["ubi_dev"]["auc"],
                      "dev_thr": metrics["ubi_dev"]["thr@1"]})
    return out_d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs="?", const="v5", choices=list(GRIDS), help="сетка (4 головы): v5, v6, v7")
    ap.add_argument("--name")
    ap.add_argument("--extra", nargs="*", default=[], help="доп. кэши к RWF train (имена npz)")
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    runs = GRIDS[args.grid] if args.grid else [(args.name, tuple(args.extra), args.hidden)]
    if not runs[0][0]:
        ap.error("--grid или --name")
    rwf = load("m3_clips_v3")
    cache = {e: load(e) for e in {e for _, ex, _ in runs for e in ex}}
    hold = load(UBI_HOLD) if (FEATS / f"{UBI_HOLD}.npz").exists() and any(UBI_NEG in ex for _, ex, _ in runs) else None
    udev = None
    if args.grid == "v8":
        udev = load(U8DEV)
        udev["kind"] = np.load(FEATS / "m3_ubi8_dev_kind.npy")
        hold = None
    res = [train_one(n, ex, h, rwf, cache, args, hold, udev) for n, ex, h in runs]
    if args.grid == "v5":
        meva = [r for r in res if MEVA in r["extras"]]
        f = max(meva, key=lambda r: (round(r["r2"], 3), r["hidden"] == 0))
        print(f"\nкандидат F (лучшая «RWF + MEVA» по полноте при <= 2/117, при равенстве — линейная): {f['name']}, "
              f"confirm_thr {f['thr2']:.4f}, полнота {f['r2']:.3f} ({'на события' if f['r2'] > 0.602 else 'не лучше A'})")
    if args.grid == "v7" and hold is not None:                      # учитель F для сравнения
        from ubi_sets import teacher
        print(f"для сравнения: F (m3_v5m_mlp) на отложенных UBI — AUC {holdout_auc(teacher(), hold)}")
    if args.grid == "v8":
        from ubi_sets import teacher
        pf = teacher()(udev["x"])
        fthr, fr = window_recall(pf, udev["label"])
        print(f"\nдля сравнения: F на окнах UBI dev — полнота при 1% ложных {fr:.3f} (thr {fthr:.4f}), "
              f"AUC {auc(pf, udev['label']):.4f}; при её рабочем пороге 0.9213 — полнота "
              f"{float((pf[udev['label'] == 1] >= 0.9213).mean()):.3f}, ложных окон {float((pf[udev['label'] == 0] >= 0.9213).mean()):.4f}")
        i = max(res, key=lambda r: (r["dev_r1"], r["dev_auc"]))
        print(f"кандидат I (лучшая из 4 по полноте окон UBI dev при 1% ложных, при равенстве — AUC): {i['name']}, "
              f"confirm_thr {i['dev_thr']:.4f}, полнота окон {i['dev_r1']:.3f} -> на события UBI dev")
    if args.grid in ("v6", "v7"):
        g = max(res, key=lambda r: (r["r5"], r["auc"]))
        print(f"\nкандидат {'G' if args.grid == 'v6' else 'H'} (лучшая из 4 по полноте при 5% ложных, при равенстве — AUC): {g['name']}, "
              f"confirm_thr {g['thr2']:.4f} (<= 2/117), полнота при <= 2/117 {g['r2']:.3f} "
              f"({'на события' if g['r2'] > 0.602 else 'не лучше A'})")


if __name__ == "__main__":
    main()
