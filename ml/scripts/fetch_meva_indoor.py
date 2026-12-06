"""J2: больше обычного видео помещений MEVA (CC BY 4.0) — негативы для M3 J2 (FIGHT_UBI.md «J2»).

Только камеры помещений, которые НЕ в dev/test (FIRE_V7.md: камеры разобраны глазами): спортзал школы (G299, G330),
админкорпус (G326, G329), коридор автостанции (G508). Ролики из selection.csv (mine/dev/test) не берём. По N полных
5-минутных роликов на камеру, равномерно по датам и часам. Скачать (~150 МБ) -> сжать как fetch_meva.py (1280,
8 к/с, crf 23, ~10 МБ) -> оригинал удалить. Повторный запуск докачивает недостающее.

    python scripts/fetch_meva_indoor.py --dry       # показать выбор и объём
    python scripts/fetch_meva_indoor.py             # ~550 роликов, ~46 ч видео, ~75 ГБ трафика, ~6 ГБ на диске

Выход: data/raw/meva/mine2/*.mp4 и data/raw/meva/selection_mine2.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_meva import OUT, ROOT, catalog, fetch  # noqa: E402

CAMS = {"G299": "school-gym", "G330": "school-gym", "G326": "admin", "G329": "admin", "G508": "bus-corridor"}


def spread(rows: list[dict], n: int) -> list[dict]:
    rows = sorted(rows, key=lambda r: (r["date"], r["start"]))
    if len(rows) <= n:
        return rows
    return [rows[round(i * (len(rows) - 1) / (n - 1))] for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-cam", type=int, default=110)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    used = {r["key"] for r in csv.DictReader((OUT / "selection.csv").open(encoding="utf-8"))}
    by_cam = defaultdict(list)
    for r in catalog():
        if r["cam"] in CAMS and int(r["dur_s"]) >= 290 and r["key"] not in used:
            by_cam[r["cam"]].append(r)
    sel = []
    for cam, group in CAMS.items():
        for r in spread(by_cam[cam], args.per_cam):
            name = f"{r['date']}.{r['start']}.{r['site']}.{cam}"
            sel.append({"name": name, "key": r["key"], "cam": cam, "group": f"meva-{group}", "role": "mine2",
                        "indoor": 1, "file": f"data/raw/meva/mine2/{name}.mp4", "size": r["size"],
                        "dur_s": r["dur_s"]})
    gb = sum(int(s["size"]) for s in sel) / 1e9
    hours = sum(int(s["dur_s"]) for s in sel) / 3600
    print(f"выбрано {len(sel)} роликов, {hours:.1f} ч видео, {gb:.0f} ГБ трафика", flush=True)
    if args.dry:
        return
    with (OUT / "selection_mine2.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    todo = [s for s in sel if not (ROOT / s["file"]).exists()]
    (OUT / "mine2").mkdir(parents=True, exist_ok=True)
    print(f"осталось {len(todo)}", flush=True)
    errors = done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, s["key"], ROOT / s["file"]): s for s in todo}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:                                   # сеть/битый файл — докачаем повтором
                errors += 1
                print(f"  ошибка {futs[f]['name']}: {e}", flush=True)
            if done % 10 == 0:
                print(f"  {done}/{len(todo)}", flush=True)
    print(f"готово, ошибок {errors} -> data/raw/meva/mine2", flush=True)


if __name__ == "__main__":
    main()
