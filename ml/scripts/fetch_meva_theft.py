"""R1 / T23: ролики MEVA с размеченными кражами и оставленным предметом — проверка на реальном видео в зданиях.

MEVA (Kitware/IARPA, CC BY 4.0). Разметка действий — репозиторий meva-data-repo
(gitlab.kitware.com/meva/meva-data-repo, annotation/DIVA-phase-2/MEVA/{kitware,kitware-meva-training}/*.activities.yml).
Во всей открытой разметке (2212 роликов по 5 мин + contrib) `person_steals_object` — 5 раз, `person_abandons_package`
— 1 раз (подсчёт 06.12.2026). Для обучения этого мало — только как маленькая проверка «вне домена» (THEFT_R1.md).

    python scripts/fetch_meva_theft.py

Выход: data/raw/meva/theft/*.mp4 (1280, 8 к/с, как fetch_meva.py) и data/annotations/meva_theft.csv
(video, start_s, end_s, type, note). Время интервала = кадр разметки / 30 (оригинал 30 к/с).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_meva import fetch  # noqa: E402

OUT = ROOT / "data" / "raw" / "meva" / "theft"
ANN = ROOT / "data" / "annotations" / "meva_theft.csv"
SRC = "meva-data-repo"
# (ключ S3, [(тип, кадр начала, кадр конца, id активности, набор разметки)])
CLIPS = [
    ("drops-123-r13/2018-03-15/14/2018-03-15.14-50-00.14-55-00.school.G421.r13.avi",
     [("person_steals_object", 6544, 6684, 101, "kitware"), ("person_steals_object", 7748, 7880, 141, "kitware")]),
    ("drops-123-r13/2018-03-05/13/2018-03-05.13-15-01.13-20-01.bus.G331.r13.avi",
     [("person_steals_object", 6207, 6334, 46, "kitware-meva-training")]),
    ("drops-123-r13/2018-03-15/15/2018-03-15.14-55-00.15-00-00.bus.G331.r13.avi",
     [("person_steals_object", 3434, 3582, 54, "kitware-meva-training")]),
    ("drops-123-r13/2018-03-15/15/2018-03-15.15-10-00.15-15-00.bus.G331.r13.avi",
     [("person_steals_object", 6319, 6444, 93, "kitware-meva-training")]),
    ("drops-123-r13/2018-03-15/15/2018-03-15.15-15-00.15-20-00.bus.G331.r13.avi",
     [("person_abandons_package", 5629, 5740, 105, "kitware-meva-training")]),
]


def name_of(key: str) -> str:
    p = key.rsplit("/", 1)[1].split(".")          # date, start, end, site, cam, r13, avi
    return f"{p[0]}.{p[1]}.{p[3]}.{p[4]}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, errors = [], 0
    for key, acts in CLIPS:
        name = name_of(key)
        dst = OUT / f"{name}.mp4"
        if not dst.exists():
            try:
                fetch(key, dst)
                print(f"  {name}", flush=True)
            except Exception as e:                                   # докачаем повтором
                errors += 1
                print(f"  ошибка {name}: {e}", flush=True)
        for typ, a, b, aid, src in acts:
            rows.append({"video": f"data/raw/meva/theft/{name}.mp4", "start_s": round(a / 30, 2),
                         "end_s": round(b / 30, 2), "type": typ, "note": f"{SRC}/{src} id2={aid}"})
    ANN.parent.mkdir(parents=True, exist_ok=True)
    with ANN.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"готово, ошибок {errors}; разметка -> {ANN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
