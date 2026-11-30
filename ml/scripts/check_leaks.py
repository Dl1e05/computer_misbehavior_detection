"""Утечка dev/test в обучающие данные: отчёт по всем спискам train/val из data.yaml.

    python scripts/check_leaks.py --data training/fire/data_v4.yaml
    python scripts/check_leaks.py --data training/fire/data_v4.yaml --task fire --image-test   # + картинки test: из yaml (отчёт)

Эталон — кадры (1 в секунду) всех роликов задачи из data/manifest.csv (dev и test); с --image-test — и картинки `test:` из yaml.
Отчёт: reports/leaks/<имя yaml>.csv (все пары с cos >= drop-cos − 0.05) и строка на каждый список.
Код выхода 1, если утечка есть. training/fire/train.py делает ту же проверку сам и учится на чистых списках.
Подробно — src/vision/eval/leaks.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.eval.leaks import DROP_COS, check, write_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", default="fire", help="задача в манифесте, чьи ролики — эталон")
    ap.add_argument("--drop-cos", type=float, default=DROP_COS)
    ap.add_argument("--image-test", action="store_true",
                    help="добавить в эталон картинки test: из yaml (для D-Fire — только для отчёта, см. leaks.py)")
    args = ap.parse_args()

    data = Path(args.data)
    res = check(data, ROOT, args.task, args.drop_cos, log=lambda m: print(m, flush=True), image_test=args.image_test)
    out = ROOT / "reports" / "leaks" / f"{data.stem}{'_imagetest' if args.image_test else ''}.csv"
    write_report(res, out)
    total = sum(sum(h.cos >= args.drop_cos for h in hits) for hits in res["hits"].values())
    print(f"утечка всего: {total} картинок из {sum(res['counts'].values())}; отчёт -> {out.relative_to(ROOT)}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
