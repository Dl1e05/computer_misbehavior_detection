"""Приём своих роликов с ударами: имена, свет, качество, хватает ли людей и ударов, деление на обучение и проверку. Моделей не запускает.

Ролики — в data/own/strike, имя: <комната>_<человек>_<что>_<номер>.mp4
    1_P3_kick_1.mp4      комната 1, человек P3, удары ногой        (hand — рукой, tool — предметом, normal — обычные резкие движения)
    2_life_1.mp4         комната 2, обычная жизнь, ударов нет

    python training/strike/own_check.py
Комната 1 — обучение, комната 2 — проверка. Выход: data/splits/own_strike_videos.csv (только если ошибок нет).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r"([12])_(?:(P\d+)_(kick|hand|tool|normal)|(life))_(\d+)$", re.I)
ROLE = {"1": "train", "2": "test"}
NEED = {"train": (5, 30), "test": (3, 60)}                      # людей с ударами, минут обычной жизни


def look(path: Path, samples: int = 9) -> dict:
    """Размер, частота, длина, средняя яркость и сдвиг камеры (доля ширины кадра) — по нескольким кадрам."""
    c = cv2.VideoCapture(str(path))
    n, fps = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), c.get(cv2.CAP_PROP_FPS)
    ims = []
    for i in np.linspace(0, max(n - 2, 0), samples).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = c.read()
        if ok:
            ims.append(cv2.cvtColor(cv2.resize(im, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32))
    w, h = int(c.get(3)), int(c.get(4))
    c.release()
    if len(ims) < 2 or fps <= 0:
        return {}
    win = cv2.createHanningWindow((320, 180), cv2.CV_32F)
    # copy: phaseCorrelate умножает кадры на окно прямо на месте
    move = [np.hypot(*cv2.phaseCorrelate(ims[0].copy(), im.copy(), win)[0]) / 320 for im in ims[1:]]
    return {"w": w, "h": h, "fps": fps, "sec": n / fps, "light": float(np.mean([im.mean() for im in ims])), "move": float(np.median(move))}


def check(folder: Path) -> tuple[list[dict], list[str], list[str]]:
    """-> строки таблицы, ошибки (исправить), советы."""
    rows, bad, warn = [], [], []
    for p in sorted(x for x in folder.glob("*") if x.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")):
        m = NAME.fullmatch(p.stem)
        if not m:
            bad.append(f"{p.name}: имя не по образцу 1_P3_kick_1.mp4 или 2_life_1.mp4")
            continue
        q = look(p)
        if not q:
            bad.append(f"{p.name}: видео не открывается")
            continue
        if min(q["w"], q["h"]) < 720:
            warn.append(f"{p.name}: качество {q['w']}x{q['h']}, нужно 1280x720 или выше (не пересылай через Telegram как видео — только файлом)")
        if q["w"] < q["h"]:
            warn.append(f"{p.name}: снято вертикально, нужно горизонтально")
        if q["fps"] < 20:
            warn.append(f"{p.name}: {q['fps']:.0f} кадр/с, нужно 25–30")
        if q["light"] < 60:
            warn.append(f"{p.name}: темно (яркость {q['light']:.0f}), нужен обычный свет")
        if q["move"] > 0.01:                                    # стоячие камеры UCF и MEVA <= 0.002, телефон с рук >= 0.025
            warn.append(f"{p.name}: камера, похоже, двигалась")
        who = (m[2] or "").upper()
        rows.append({"video_id": f"own-strike-{p.stem.lower()}", "file": p.resolve().relative_to(ROOT).as_posix() if p.resolve().is_relative_to(ROOT) else str(p),
                     "role": ROLE[m[1]], "room": m[1], "person": who, "kind": (m[3] or m[4]).lower(), "sec": round(q["sec"], 1)})
    rooms = defaultdict(set)
    for r in rows:
        if r["person"]:
            rooms[r["person"]].add(r["room"])
    bad += [f"{p}: снят и в комнате 1, и в комнате 2 — человек из обучения не может быть в проверке" for p, s in sorted(rooms.items()) if len(s) > 1]
    for role, (people, minutes) in NEED.items():
        mine = [r for r in rows if r["role"] == role]
        kinds = defaultdict(set)
        for r in mine:
            if r["person"]:
                kinds[r["person"]].add(r["kind"])
        full = [p for p, k in kinds.items() if {"kick", "hand"} <= k]
        life = sum(r["sec"] for r in mine if r["kind"] == "life") / 60
        if len(full) < people:
            warn.append(f"{role}: людей с ударами ногой и рукой {len(full)}, нужно {people}")
        warn += [f"{role}: у {p} нет ролика normal (обычные резкие движения)" for p, k in sorted(kinds.items()) if "normal" not in k]
        if life < minutes:
            warn.append(f"{role}: обычной жизни {life:.0f} мин, нужно {minutes}")
    return rows, bad, warn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "data/own/strike")
    ap.add_argument("--out", type=Path, default=ROOT / "data/splits/own_strike_videos.csv")
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    rows, bad, warn = check(a.dir)
    print(f"роликов {len(rows)}, людей {len({r['person'] for r in rows} - {''})}, {sum(r['sec'] for r in rows) / 60:.0f} мин")
    for title, items in (("ИСПРАВИТЬ", bad), ("не хватает или под вопросом", warn)):
        if items:
            print(f"\n{title}:", *(f"  - {x}" for x in items), sep="\n")
    if bad or not rows:
        print("\nтаблица не записана")
        return 1
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'можно начинать' if not warn else 'начать можно, но лучше доснять'} -> {a.out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
