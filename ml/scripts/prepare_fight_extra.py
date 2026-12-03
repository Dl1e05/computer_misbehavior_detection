"""Драка, M3 v6: дополнительные данные ТОЛЬКО для обучения — Bus Violence и AIRTLab (оба постановочные).

- Bus Violence (Ciampi et al., Sensors 2022; Zenodo 7044203, bus-violence.zip, md5 e2cf7e55…): 1 400 клипов
  (700 Violence / 700 NoViolence), 3 камеры в автобусе (2 угловые 960x540, fisheye 1280x960), 25 к/с.
  Лицензия: на Zenodo — CC BY 4.0, в описании — «Creative Commons Attribution для некоммерческого использования».
- AIRTLab (Bianculli et al., Data in Brief 2020; github airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos):
  350 клипов (230 violent / 120 non-violent — объятия, «дай пять», жесты: подобраны как трудные негативы),
  2 камеры под потолком комнаты, 1920x1080, 30 к/с. «Freely released for research and educational purposes».

Веса драки и так только для исследований (RWF-2000), поэтому некоммерческие условия подходят; в test и val эти
данные не идут (val — RWF, test — SCF + MEVA). Метка — на весь клип (клипы вырезаны вокруг действия).

    python scripts/prepare_fight_extra.py        # распаковать zip и записать data/raw/fight_extra.csv

Выход: data/raw/{busviolence,airtlab}/... и data/raw/fight_extra.csv (video_id, file, label, source, license, group).
group: AIRTLab — одно действие с двух камер = одна группа; Bus — клип.
"""
from __future__ import annotations

import csv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BUS_LICENSE = ("Bus Violence (Ciampi et al. 2022, Zenodo 7044203): CC BY 4.0 на Zenodo, "
               "в описании — только некоммерческое использование")
AIRT_LICENSE = ("AIRTLab (Bianculli et al. 2020, github airtlab): свободно для исследований и обучения "
                "(Dataset Release Agreement), отдельной лицензии нет")
VIDEO = (".mp4", ".avi", ".mov", ".mkv")


def unzip(zpath: Path, dest: Path) -> None:
    """Только видео и тексты, без выхода за папку назначения."""
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.lower().endswith(VIDEO + (".txt", ".csv", ".md")):
                continue
            out = (dest / name).resolve()
            if dest.resolve() not in out.parents:
                raise ValueError(f"подозрительный путь в архиве: {name}")
            if out.exists() and out.stat().st_size == info.file_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, out.open("wb") as dst:
                dst.write(src.read())


def main() -> None:
    rows = []
    bus = RAW / "busviolence"
    unzip(bus / "bus-violence.zip", bus)
    for label, folder in (("positive", "Violence"), ("negative", "NoViolence")):
        for f in sorted((bus / folder).glob("*")):
            if f.suffix.lower() in VIDEO:
                vid = f"bus-{folder.lower()}-{f.stem.lower()}"
                rows.append([vid, f.relative_to(ROOT).as_posix(), label, "busviolence", BUS_LICENSE, vid])
    airt = RAW / "airtlab"
    unzip(airt / "airtlab.zip", airt)
    base = next(airt.glob("*/violence-detection-dataset"))
    for label, folder in (("positive", "violent"), ("negative", "non-violent")):
        for f in sorted((base / folder).glob("cam*/*")):
            if f.suffix.lower() in VIDEO:
                cam = f.parent.name
                rows.append([f"airt-{folder}-{cam}-{f.stem.lower()}", f.relative_to(ROOT).as_posix(), label,
                             "airtlab", AIRT_LICENSE, f"airt-{folder}-{f.stem.lower()}"])
    with (RAW / "fight_extra.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "file", "label", "source", "license", "group"])
        w.writerows(rows)
    by = {}
    for r in rows:
        by[(r[3], r[2])] = by.get((r[3], r[2]), 0) + 1
    print(f"роликов: {len(rows)} {by} -> data/raw/fight_extra.csv")


if __name__ == "__main__":
    main()
