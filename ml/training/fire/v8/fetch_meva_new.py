"""v8: новые камеры MEVA (CC BY 4.0) для нового dev ложных тревог — те, которых не было в mine/dev/test огня.

Все 10 камер помещений MEVA уже разобраны (FIRE_V7.md). Свободные 8 — уличные (просмотрены по кадру 19.12):
дворы, парковки, вход, подземный переход. По 4 ролика по 5 мин, равномерно по датам и часам; сжатие как в fetch_meva.py.

    python training/fire/v8/fetch_meva_new.py [--dry]
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "scripts"))
from fetch_meva import OUT, ROOT, catalog, fetch, pick  # noqa: E402

CAMS = ["G300", "G301", "G328", "G339", "G506", "G509", "G638", "G639"]
PER_CAM = 4


def main() -> None:
    by_cam = defaultdict(list)
    for r in catalog():
        by_cam[r["cam"]].append(r)
    sel = []
    for cam in CAMS:
        for r in pick(by_cam[cam], PER_CAM):
            name = f"{r['date']}.{r['start']}.{r['site']}.{cam}"
            sel.append({"name": name, "key": r["key"], "cam": cam, "group": f"meva-{cam}", "role": "dev8",
                        "indoor": 0, "file": f"data/raw/meva/fire_dev8/{name}.mp4", "size": r["size"]})
    print(f"{len(sel)} роликов, {sum(int(s['size']) for s in sel) / 1e9:.1f} ГБ трафика", flush=True)
    if "--dry" in sys.argv:
        return
    with (OUT / "selection_fire_dev8.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)

    def one(s):
        dst = ROOT / s["file"]
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        # своё имя .part на поток: fetch() различает процессы, а не потоки, но имя ролика у каждого своё
        fetch(s["key"], dst)
        print("ok", s["name"], flush=True)

    with ThreadPoolExecutor(2) as ex:
        for f in [ex.submit(one, s) for s in sel]:
            try:
                f.result()
            except Exception as e:                       # сеть — докачается повторным запуском
                print("ошибка", e, flush=True)


if __name__ == "__main__":
    main()
