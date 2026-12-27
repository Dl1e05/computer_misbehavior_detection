"""FALL_V5: список роликов и ролей (протокол — reports/eval/FALL_V5.md, раздел 3).

    python training/fall/videos_v5.py          # -> data/splits/fall_v5_videos.csv

role: dev (выбор порогов и модели), train (только обучение — бывший fall_test_v2), test (fall_test_v3, один раз).
Общие manifest.csv / events.csv не трогаем: HARE и новые MEVA описаны здесь.
group — человек / сцена / камера: целиком в одном фолде.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vision.eval.datasets import read_manifest, video_meta  # noqa: E402

OUT = ROOT / "data" / "splits" / "fall_v5_videos.csv"
HARE = ROOT / "data" / "raw" / "hare"
COLS = ["video_id", "file", "source", "role", "cls", "label", "group", "duration_s", "fps", "crop", "tags"]
MEVA_DEV = {"G299": 24, "G326": 24}                      # mine2: по 2 ч, спортзал и административное здание
MIN_FALL_S = 1.5
MEVA_TEST = {"G508": 48}                                 # 4 ч, коридор автовокзала


@dataclass
class Row:
    video_id: str
    file: str
    source: str
    role: str
    cls: str
    label: str
    group: str
    duration_s: float
    fps: float
    crop: str
    tags: str


def hare_notes() -> dict[str, dict]:
    """Ручная разметка HARE test (до прогона моделей): use=0 — не считаем, start_s — начало падения."""
    f = ROOT / "data/annotations/fall_v5_hare.csv"
    return {r["video_id"]: r for r in csv.DictReader(f.open(encoding="utf-8"))} if f.exists() else {}


def hare_rows() -> list[Row]:
    out, notes = [], hare_notes()
    for name, night in (("hare_day_split.csv", False), ("hare_night_split.csv", True)):
        for r in csv.DictReader((HARE / name).open(encoding="utf-8")):
            who, split = r["participant"].strip(), r["split"]
            if split == "excluded":
                continue
            if night:
                if who not in ("P14", "P25", "P26", "P27"):
                    continue
                role = "test"
            else:
                if who == "P14":
                    continue
                role = "test" if split == "test" else "dev"
            f = HARE / "videos" / r["rel_path"]
            if not f.exists():
                continue
            dur, fps = video_meta(f)
            if r["class"] == "Fall" and dur < MIN_FALL_S:
                continue                                      # запись обрезана раньше, чем человек упал
            vid = f"hare-{'n' if night else 'd'}-{r['class'].lower()}-{f.stem}".replace("+", "_").replace(" ", "")
            if notes.get(vid, {}).get("use") == "0":
                continue
            out.append(Row(vid, f.relative_to(ROOT).as_posix(), "hare", role, r["class"],
                           "positive" if r["class"] == "Fall" else "negative",
                           f"hare-{who or 'unknown-' + split}", dur, fps, "", "night" if night else "day"))
    return out


def meva_rows() -> list[Row]:
    sel = list(csv.DictReader((ROOT / "data/raw/meva/selection_mine2.csv").open(encoding="utf-8")))
    out = []
    for role, take in (("dev", MEVA_DEV), ("test", MEVA_TEST)):
        for cam, n in take.items():
            files = sorted((s for s in sel if s["cam"] == cam and (ROOT / s["file"]).exists()), key=lambda s: s["name"])
            step = max(1, len(files) // n) if role == "dev" else 1       # dev — равномерно по дням
            for s in files[::step][:n]:
                dur, fps = video_meta(ROOT / s["file"])
                out.append(Row(f"mevav5-{s['name'].lower()}", s["file"], "meva", role, "calm", "negative",
                               f"meva-{cam}", dur, fps, "", "indoor"))
    return out


def old_rows() -> list[Row]:
    out = []
    for r in read_manifest(ROOT / "data/manifest.csv"):
        if r.task != "fall":
            continue
        if r.split == "dev":
            role = "dev"
        elif r.source in ("caucafall", "le2i"):           # fall_test_v2 использован — только обучение
            role = "train"
        else:
            continue
        out.append(Row(r.video_id, r.file, r.source, role, "calm" if r.source == "meva" else "", r.label, r.group_id,
                       r.duration_s, r.fps, r.crop, r.tags))
    return out


def read() -> list[Row]:
    return [Row(**{**r, "duration_s": float(r["duration_s"]), "fps": float(r["fps"])})
            for r in csv.DictReader(OUT.open(encoding="utf-8"))]


def main() -> None:
    rows = old_rows() + meva_rows() + hare_rows()
    ids = Counter(r.video_id for r in rows)
    assert max(ids.values()) == 1, [i for i, n in ids.items() if n > 1][:5]
    g = {role: {r.group for r in rows if r.role == role and r.source in ("hare", "meva")} for role in ("dev", "test")}
    assert not g["dev"] & g["test"], g["dev"] & g["test"]             # люди HARE и камеры MEVA не пересекаются
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows([[getattr(r, c) for c in COLS] for r in rows])
    for k, n in sorted(Counter((r.role, r.source, r.cls or r.label) for r in rows).items()):
        print(*k, n)
    for role in ("dev", "test"):
        print(role, "MEVA часов:", round(sum(r.duration_s for r in rows if r.role == role and r.source == "meva") / 3600, 2))


if __name__ == "__main__":
    main()
