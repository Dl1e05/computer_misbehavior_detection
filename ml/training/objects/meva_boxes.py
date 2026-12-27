"""Рамки сумок и ноутбуков из открытой разметки MEVA (высокие камеры в зданиях, CC BY 4.0) -> один CSV.

    python training/objects/meva_boxes.py

Разметка — data/raw/meva/ann_repo (git clone gitlab.kitware.com/meva/meva-data-repo, только *.types/activities/geom.yml).
В MEVA размечены не все вещи в кадре, а только участники действий (взял, положил, несёт): по этим рамкам честно
считается RECALL, но не precision. Ноутбук — actor действия person_interacts_with_laptop, не являющийся человеком.
Выход: data/processed/objects/meva_boxes.csv (clip, camera, frame, obj, cls, x1, y1, x2, y2 — пиксели исходного кадра).
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "data/raw/meva/ann_repo/annotation"
OUT = ROOT / "data/processed/objects/meva_boxes.csv"
GEOM = re.compile(r"'g0': '([\d. -]+)'.*?'id1': (\d+).*?'ts0': (\d+)")


def field(line: str, key: str) -> int:
    return int(re.search(rf"'{key}': (\d+)", line).group(1))


def main() -> None:
    n, tracks = Counter(), defaultdict(set)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "camera", "frame", "obj", "cls", "x1", "y1", "x2", "y2"])
        for geom in sorted(REPO.rglob("*.geom.yml")):
            clip = geom.name[:-len(".geom.yml")]
            camera = re.search(r"\.(G\d+)", clip).group(1)
            types = {}
            for line in geom.with_name(clip + ".types.yml").open(encoding="utf-8"):
                m = re.search(r"'cset3': \{'(\w+)'", line)
                if m:
                    types[field(line, "id1")] = m.group(1)
            cls = {i: "bag" for i, t in types.items() if t == "bag"}
            for line in geom.with_name(clip + ".activities.yml").open(encoding="utf-8"):
                if "person_interacts_with_laptop" in line:
                    for i in map(int, re.findall(r"'id1': (\d+)", line)):
                        if types.get(i) != "person":
                            cls[i] = "laptop"
            if not cls:
                continue
            for line in geom.open(encoding="utf-8"):
                m = GEOM.search(line)
                if not m or int(m.group(2)) not in cls:
                    continue
                oid = int(m.group(2))
                w.writerow([clip, camera, m.group(3), oid, cls[oid], *(round(float(v)) for v in m.group(1).split())])
                n[cls[oid], camera] += 1
                tracks[cls[oid], camera].add((clip, oid))
    for k in sorted(tracks):
        print(f"{k[0]:7s} {k[1]}: вещей {len(tracks[k]):4d}, роликов {len({c for c, _ in tracks[k]}):3d}, рамок {n[k]}")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
