"""FALL_V8: все светлые данные по падению и деление на части по комнатам (протокол — reports/eval/FALL_V8.md).

    python training/fall/videos_v8.py          # -> data/splits/fall_v8_videos.csv

role везде train: в проверке по кругу каждый ролик и учит, и проверяет, но никогда для одной и той же сети.
group — комната; part — часть круга (0–4): комната, а у обычных наборов и весь источник целиком, лежит в одной части.
old — был ли ролик в обучении v5_a. Лаборатории SAFER здесь нет: это нетронутый тест.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict

from safer_prep import probe, record_of
from videos_v5 import COLS, ROOT, Row, read

OUT = ROOT / "data/splits/fall_v8_videos.csv"
HOME = ROOT / "data/processed/fall/safer/home"
PART = {"hare": 0, "le2i": 1, "gmdcsa24": 2, "caucafall": 3, "urfall": 3, "safer_home": 4}
MEVA_PART = {"G299": 0, "G329": 0, "school-stairs": 1, "G326": 2, "G330": 3, "bus": 4}   # автовокзал (и G508) — одна часть


def dark(r: Row) -> bool:
    return "night" in r.tags.split(";")


def room(r: Row) -> str:
    return {"hare": "hare", "caucafall": "caucafall", "urfall": "urfall"}.get(r.source) or r.group


def rows_v8() -> list[tuple[Row, int, bool]]:
    out, seen = [], set()
    src = [(r, r.role in ("dev", "train")) for r in read()]
    for name in ("fall_v6_meva_check.csv", "fall_v6_meva_check2.csv"):
        with (ROOT / "data/splits" / name).open(encoding="utf-8", newline="") as fh:
            src += [(Row(**{**{c: r[c] for c in COLS}, "duration_s": float(r["duration_s"]), "fps": float(r["fps"])}), False)
                    for r in csv.DictReader(fh)]
    for f in sorted(HOME.glob("*.mp4")):
        if ".part" not in f.name:
            p = probe(f)
            a, b = map(int, p["r_frame_rate"].split("/"))
            src.append((Row(f.stem, f.relative_to(ROOT).as_posix(), "safer_home", "", "", "", "safer_home",
                            round(float(p["duration"]), 3), round(a / b, 3), "", record_of(f.stem)), False))
    for r, old in src:
        if dark(r) or r.video_id in seen:
            continue
        seen.add(r.video_id)
        if r.source == "meva":
            g = "bus" if "bus" in r.group or "G508" in r.group else next(k for k in MEVA_PART if k in r.group)
            part, r.group = MEVA_PART[g], f"meva-{g}"
        else:
            part, r.group = PART[r.source], room(r)
        r.role = "train"
        out.append((r, part, old))
    return out


def read_v8() -> list[tuple[Row, int, bool]]:
    with OUT.open(encoding="utf-8", newline="") as fh:
        return [(Row(**{**{c: r[c] for c in COLS}, "duration_s": float(r["duration_s"]), "fps": float(r["fps"])}), int(r["part"]), r["old"] == "1")
                for r in csv.DictReader(fh)]


if __name__ == "__main__":
    rows = rows_v8()
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, [*COLS, "part", "old"])
        w.writeheader()
        w.writerows({**asdict(r), "part": p, "old": int(o)} for r, p, o in rows)
    st = defaultdict(lambda: [0, 0, 0.0, 0, 0])
    for r, p, o in rows:
        s = st[(p, r.source, r.group)]
        s[0] += 1
        s[1] += r.label == "positive"
        s[2] += r.duration_s / 3600
        s[3] += o
        s[4] += (ROOT / f"data/processed/fall/trace_v5/{r.video_id}.npz").exists()
    for k, s in sorted(st.items()):
        print(k, f"роликов {s[0]}, падений {s[1]}, {s[2]:.2f} ч, было у v5_a {s[3]}, скелетов {s[4]}")
    print(len(rows), "роликов; файлов нет:", sum(not (ROOT / r.file).exists() for r, _, _ in rows))
