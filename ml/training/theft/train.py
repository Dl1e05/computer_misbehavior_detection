"""R1: головы «кража» и «вандализм» на кэше признаков Swin3D-T (протокол — reports/eval/THEFT_R1.md).

MIL по слабым меткам ролика: оценка ролика = среднее 3 лучших окон, BCE (вес положительных = отрицательных /
положительных). AdamW lr 1e-3, wd 1e-4, батч 32 ролика, 30 эпох, seed 0. Сетка: голова {lin, mlp 768->256->1} ×
негативы {ucf, ucf+meva (MEVA mine)}. Эпоха — по AUC роликов val (оценка ролика = максимум окна); θ — наименьший с
≤ 1 ложным в час на обычных val; вариант — лучший AUC val, при разнице ≤ 0.01 — меньше ложных событий на обычных
val при своём θ, затем выше доля найденных роликов val.

Перед обучением — утечка: окна UCF train/val с cos ≥ 0.95 к любому окну UCF test -> ролик исключается
(runs/theft/leaks.csv, одна на обе головы).

    python training/theft/train.py --task theft
    python training/theft/train.py --task vandalism

Выход: weights/theft/r1/<task>_<variant>.pt, runs/theft/<task>/{<variant>_val.csv, summary.json},
строки в reports/experiments_theft.csv. Test здесь не трогается (evaluate.py, один раз).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS, WEIGHTS, ROOT, load, make_head, pick_threshold, scores, events  # noqa: E402
from sets import TASKS, all_videos, meva_overlap, positive  # noqa: E402

LEAK_COS = 0.95
VARIANTS = {"lin_ucf": (0, False), "mlp_ucf": (256, False), "lin_meva": (0, True), "mlp_meva": (256, True)}
EPOCHS, BATCH, LR, WD, TOPK, SEED = 30, 32, 1e-3, 1e-4, 3, 0
TIE = 0.01


def leaks(vids: list[dict]) -> set[str]:
    """Ролики UCF train/val, у которых есть окно с cos ≥ 0.95 к окну UCF test. Считается один раз (кэш csv)."""
    import torch
    out = RUNS / "leaks.csv"
    if out.exists():
        return {r["id"] for r in csv.DictReader(out.open(encoding="utf-8")) if r["excluded"] == "1"}
    test = [load(v)["x"] for v in vids if v["source"] == "ucf" and v["role"] == "test"]
    ref = torch.from_numpy(np.concatenate(test).astype(np.float32)).cuda()
    ref = torch.nn.functional.normalize(ref, dim=1).half()
    rows = []
    for v in vids:
        if v["source"] != "ucf" or v["role"] not in ("train", "val"):
            continue
        x = torch.nn.functional.normalize(torch.from_numpy(load(v)["x"].astype(np.float32)).cuda(), dim=1).half()
        best = max(float((x[i:i + 512] @ ref.T).max()) for i in range(0, len(x), 512)) if len(x) else 0.0
        rows.append({"id": v["id"], "cls": v["cls"], "role": v["role"], "max_cos": round(best, 4),
                     "excluded": int(best >= LEAK_COS)})
    RUNS.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["excluded"]]
    print(f"утечка: исключено {len(bad)} из {len(rows)} роликов train/val (cos >= {LEAK_COS}) -> {out}")
    return {r["id"] for r in bad}


def auc(y: list[int], s: list[float]) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def train_one(task: str, name: str, hidden: int, use_meva: bool, bags: dict, val: list, log: list) -> dict:
    import torch
    torch.manual_seed(SEED)
    random.seed(SEED)
    tr = [b for b in bags["train"] if use_meva or b["v"]["source"] == "ucf"]
    n_pos = sum(b["y"] for b in tr)
    pos_w = (len(tr) - n_pos) / max(n_pos, 1)
    head = make_head(hidden).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    xs = [torch.from_numpy(b["x"]).cuda() for b in tr]
    best = {"auc": -1.0}
    rng = random.Random(SEED)
    for ep in range(1, EPOCHS + 1):
        head.train()
        order = list(range(len(tr)))
        rng.shuffle(order)
        for i in range(0, len(order), BATCH):
            loss = 0.0
            for j in order[i:i + BATCH]:
                p = torch.sigmoid(head(xs[j].float())[:, 0])
                s = p.topk(min(TOPK, len(p))).values.mean().clamp(1e-6, 1 - 1e-6)
                y = float(tr[j]["y"])
                loss = loss - (pos_w * y * torch.log(s) + (1 - y) * torch.log(1 - s))
            opt.zero_grad()
            (loss / len(order[i:i + BATCH])).backward()
            opt.step()
        head.eval()
        vs = [float(scores(head, b["x"]).max()) if len(b["x"]) else 0.0 for b in val]
        a = auc([b["y"] for b in val], vs)
        log.append({"variant": name, "epoch": ep, "val_auc": round(a, 4)})
        if a > best["auc"]:
            best = {"auc": a, "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
    head.load_state_dict(best["state"])
    head.eval()
    normals = [(scores(head, b["x"]), b["t"], b["dur"]) for b in val if not b["y"]]
    thr, fp_h = pick_threshold(normals)
    val_rows, found = [], 0
    for b in val:
        p = scores(head, b["x"])
        ev = events(p, b["t"], thr)
        found += bool(ev) and b["y"]
        val_rows.append({"id": b["v"]["id"], "cls": b["v"]["cls"], "y": b["y"],
                         "score": round(float(p.max()) if len(p) else 0.0, 5), "events": len(ev)})
    n_val_pos = sum(b["y"] for b in val)
    res = {"variant": name, "hidden": hidden, "meva": use_meva, "epoch": best["epoch"], "val_auc": round(best["auc"], 4),
           "thr": thr, "val_fp_h": round(fp_h, 3), "val_fp": sum(r["events"] for r in val_rows if not r["y"]),
           "val_found": found, "val_pos": n_val_pos, "val_normal_h": round(sum(d for _, _, d in normals) / 3600, 2),
           "train_pos": n_pos, "train_neg": len(tr) - n_pos}
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({"task": task, "variant": name, "head": best["state"], "hidden": hidden, "thr": thr,
                "arch": "swin3d_t", "input": "16 кадров 8 к/с, весь кадр 224, шаг 1 с (training/theft/cache.py)",
                "meta": res}, WEIGHTS / f"{task}_{name}.pt")
    d = RUNS / task
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{name}_val.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(val_rows[0]))
        w.writeheader()
        w.writerows(val_rows)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    args = ap.parse_args()

    vids = all_videos()
    missing = [v["id"] for v in vids if load(v) is None]     # признаки test нужны для проверки утечки (без меток)
    if missing:
        sys.exit(f"нет признаков у {len(missing)} роликов (сначала training/theft/cache.py): {missing[:5]} ...")
    ov = meva_overlap(vids)                                  # ролики MEVA, занятые огнём/драками (THEFT_R1.md)
    if any(r["bad"] for r in ov):
        sys.exit(f"MEVA test огня/драк в обучении R1: {[r['id'] for r in ov if r['bad']]}")
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "meva_overlap.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ov[0]))
        w.writeheader()
        w.writerows(ov)
    bad = leaks(vids)
    bags = {"train": [], "val": []}
    for v in vids:
        y = positive(v, args.task)
        role = {"train": "train", "meva_mine": "train", "val": "val"}.get(v["role"])
        if y is None or role is None or v["id"] in bad:
            continue
        d = load(v)
        if len(d["x"]) == 0:
            continue
        bags[role].append({"v": v, "y": int(y), "x": d["x"], "t": d["t"], "dur": d["dur"]})
    print(f"{args.task}: train {sum(b['y'] for b in bags['train'])} поз. / {sum(1 - b['y'] for b in bags['train'])} "
          f"отр. (в т.ч. MEVA mine {sum(b['v']['source'] == 'meva' for b in bags['train'])}); "
          f"val {sum(b['y'] for b in bags['val'])} / {sum(1 - b['y'] for b in bags['val'])}", flush=True)

    log, results = [], []
    for name, (hidden, use_meva) in VARIANTS.items():
        r = train_one(args.task, name, hidden, use_meva, bags, bags["val"], log)
        results.append(r)
        print(f"  {name}: эпоха {r['epoch']}, AUC val {r['val_auc']}, порог {r['thr']:.4f} ({r['val_fp']} ложных за "
              f"{r['val_normal_h']} ч), найдено роликов val {r['val_found']}/{r['val_pos']}", flush=True)
    top = max(r["val_auc"] for r in results)
    near = [r for r in results if r["val_auc"] >= top - TIE]
    sel = sorted(near, key=lambda r: (r["val_fp"], -r["val_found"], -r["val_auc"]))[0]
    print(f"выбран {sel['variant']} (правило: лучший AUC val, при разнице <= {TIE} — меньше ложных, больше найдено)")
    d = RUNS / args.task
    (d / "summary.json").write_text(json.dumps({"task": args.task, "selected": sel["variant"], "variants": results,
                                                "epochs": log}, ensure_ascii=False, indent=1), encoding="utf-8")
    exp = ROOT / "reports" / "experiments_theft.csv"
    new = not exp.exists()
    with exp.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["date", "task", "selected"] + list(results[0]))
        if new:
            w.writeheader()
        for r in results:
            w.writerow({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "task": args.task,
                        "selected": int(r is sel), **r})


if __name__ == "__main__":
    main()
