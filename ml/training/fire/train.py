"""M1: обучение YOLO26n огонь/дым на D-Fire (Фаза 3.1).

    python training/fire/train.py --name smoke-check --epochs 1 --fraction 0.05   # проверка, что всё запускается
    python training/fire/train.py --name v1                                       # полное обучение
    python training/fire/train.py --name v3 --data training/fire/data_v3.yaml \\
        --model runs/fire/v2/weights/best.pt --lr0 0.002 --epochs 25 --patience 8  # дообучение с v2

Перед обучением — проверка утечки (src/vision/eval/leaks.py): картинки train/val, похожие на кадры роликов
dev/test (cos >= --leak-cos), выкидываются, учимся на чистых списках; отчёт reports/leaks/<name>.csv.
Каждый запуск — строка в reports/experiments.csv (id, дата, данные, параметры, метрики val, веса).
test здесь НЕ запускается: только один раз в конце, отдельно (ТЗ 5.2).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training" / "fire" / "data.yaml"          # v1: только D-Fire
EXPERIMENTS = ROOT / "reports" / "experiments.csv"
FIELDS = ["id", "date", "model", "data", "data_hash", "params", "best_epoch", "val_mAP50", "val_mAP50-95",
          "val_P", "val_R", "per_class", "weights", "note"]


def resolved_data(data: Path) -> str:
    """Ultralytics считает относительный path от своей папки datasets, а не от yaml — даём абсолютный."""
    import yaml

    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    cfg["path"] = str((ROOT / cfg["path"]).resolve())
    out = ROOT / cfg["path"] / f"{data.stem}.resolved.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(out)


def leak_free(data_yaml: Path, resolved: str, name: str, drop_cos: float) -> tuple[str, int]:
    """Проверка утечки dev/test (src/vision/eval/leaks.py) и yaml с чистыми списками train/val.

    -> (путь к yaml, сколько картинок выкинуто). Отчёт — reports/leaks/<name>.csv.
    """
    import sys

    import yaml

    sys.path.insert(0, str(ROOT / "src"))
    from vision.eval.leaks import check, clean_lists, write_report

    res = check(data_yaml, ROOT, "fire", drop_cos, log=lambda m: print(f"[утечка] {m}", flush=True))
    write_report(res, ROOT / "reports" / "leaks" / f"{name}.csv")
    cfg = yaml.safe_load(Path(resolved).read_text(encoding="utf-8"))
    cfg, dropped = clean_lists(res, ROOT, Path(cfg["path"]) / "noleak" / name, cfg)
    out = Path(resolved).with_name(f"{Path(resolved).stem}.{name}.noleak.yaml")
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    print(f"[утечка] выкинуто из train/val: {dropped} (cos >= {drop_cos}); отчёт reports/leaks/{name}.csv", flush=True)
    return str(out), dropped


def lists_hash(data: str) -> str:
    """Хэш списков train/val, на которых реально учились (в том числе добавленных негативов)."""
    import yaml

    cfg = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
    h = hashlib.sha256()
    for split in ("train", "val"):
        for f in cfg[split] if isinstance(cfg[split], list) else [cfg[split]]:
            names = sorted(Path(x).name for x in (Path(cfg["path"]) / f).read_text(encoding="utf-8").split())
            h.update("\n".join(names).encode())
    return h.hexdigest()[:12]


def log_experiment(row: dict) -> None:
    EXPERIMENTS.parent.mkdir(parents=True, exist_ok=True)
    new = not EXPERIMENTS.exists()
    with EXPERIMENTS.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(DATA), help="training/fire/data.yaml (v1) или data_v2.yaml")
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo26n.pt"))   # старт с весов COCO
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=float, default=-1)      # -1: под ~60% видеопамяти
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--fraction", type=float, default=1.0)  # доля train — для быстрой проверки
    ap.add_argument("--workers", type=int, default=2)   # 8 на ноутбуке (16 ГБ) -> ошибка 1455, нет памяти
    ap.add_argument("--lr0", type=float, default=0.0,
                    help="дообучение с готовых весов (--model runs/fire/v2/weights/best.pt): SGD с этим lr, "
                         "без прогрева; 0 — как в Ultralytics по умолчанию (optimizer=auto)")
    ap.add_argument("--leak-cos", type=float, default=0.90,
                    help="картинки train/val с cos >= этого к кадрам роликов dev/test выкидываются перед обучением")
    ap.add_argument("--no-leak-check", action="store_true", help="не проверять утечку (пишется в журнал)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    from ultralytics import YOLO

    data = resolved_data(Path(args.data))
    run_dir = ROOT / "runs" / "fire" / args.name
    leak = "не проверялась"
    noleak = Path(data).with_name(f"{Path(data).stem}.{args.name}.noleak.yaml")
    if args.resume and noleak.exists():
        data = str(noleak)                               # продолжаем на тех же чистых списках
    elif not args.resume and not args.no_leak_check:
        data, dropped = leak_free(Path(args.data), data, args.name, args.leak_cos)
        leak = f"выкинуто {dropped} (cos >= {args.leak_cos})"
    if args.resume:
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        batch = int(args.batch) if args.batch >= 1 or args.batch == -1 else args.batch
        # дообучение: без прогрева — его bias lr 0.1 сбивает готовые веса
        tune = dict(optimizer="SGD", lr0=args.lr0, warmup_epochs=0) if args.lr0 > 0 else {}
        model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=batch,
                    patience=args.patience, fraction=args.fraction, workers=args.workers,
                    seed=0, deterministic=True, project=str(ROOT / "runs" / "fire"), name=args.name,
                    exist_ok=True, plots=True, **tune)

    best = run_dir / "weights" / "best.pt"
    m = YOLO(str(best)).val(data=data, split="val", imgsz=args.imgsz, plots=False, verbose=False)
    names = m.names
    per_class = {names[c]: {"P": round(float(m.box.p[i]), 3), "R": round(float(m.box.r[i]), 3),
                            "mAP50": round(float(m.box.ap50[i]), 3)}
                 for i, c in enumerate(m.box.ap_class_index)}
    results = run_dir / "results.csv"
    best_epoch = ""
    if results.exists():
        rows = list(csv.DictReader(results.open(encoding="utf-8")))
        key = next((k for k in rows[0] if "mAP50-95" in k), None) if rows else None
        if key:
            best_epoch = max(rows, key=lambda r: float(r[key]))["epoch"].strip()
    log_experiment({
        "id": f"fire-{args.name}", "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": Path(args.model).name if not args.lr0 else str(Path(args.model).resolve().relative_to(ROOT)), "data": Path(args.data).name, "data_hash": lists_hash(data),
        "params": json.dumps({**{k: getattr(args, k) for k in ("epochs", "imgsz", "batch", "patience", "fraction", "lr0")},
                              "leak": leak}, ensure_ascii=False),
        "best_epoch": best_epoch, "val_mAP50": round(float(m.box.map50), 4),
        "val_mAP50-95": round(float(m.box.map), 4), "val_P": round(float(m.box.mp), 4),
        "val_R": round(float(m.box.mr), 4), "per_class": json.dumps(per_class, ensure_ascii=False),
        "weights": str(best.relative_to(ROOT)), "note": args.note,
    })
    print("val:", json.dumps(per_class, ensure_ascii=False), "| mAP50", round(float(m.box.map50), 4))


if __name__ == "__main__":                    # на Windows без этого Ultralytics падает (dataloader workers)
    main()
