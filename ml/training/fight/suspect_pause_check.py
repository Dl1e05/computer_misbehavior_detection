"""Пауза подозрений (suspect_repeat_s 300) не теряет подтверждённые драки: каждый ролик идёт в узле дважды, без паузы и с ней.

Подтверждения должны совпасть полностью, одиночных подозрений стать меньше. repeat_s выключен, чтобы подтверждений было больше.
Ролики — демо-камеры и короткие ролики ubi_dev с драками. Это сверка кода, а не точность.
Запуск из ml: .venv/Scripts/python training/fight/suspect_pause_check.py
"""
import sys

import trace_m3 as M
from lowfps import ROOT
from scan_pairs import OUT
from vision.runtime.bus import FrameBus
from vision.runtime.pipeline import Pipeline

DEMO = ["cam-theft", "cam-fall", "cam-fight"]
DEV = int(sys.argv[1]) if len(sys.argv) > 1 else 4       # сколько роликов ubi_dev

base = {**M.load_yaml("cameras.yaml")["backend_rules"]["fight"], "repeat_s": 0}
src = {c: (str(ROOT / "data/demo" / f"{c}.mp4"), None) for c in DEMO}
import numpy as np  # noqa: E402

files = {r.video_id: r for r in M.rows_for("ubi_dev")}
dur = {v: float(np.load(OUT / "ubi_dev" / f"{v}.npz")["dur"]) for v in files if (OUT / "ubi_dev" / f"{v}.npz").exists()}
for v in sorted((v for v in dur if 20 < dur[v] < 120 and v.startswith("ubi-f")), key=dur.get)[:DEV]:
    src[v] = (files[v].file, [float(x) for x in files[v].crop.split(",")] if files[v].crop else None)

cams = [{"id": f"{v}.p{pause}", "source": f, "process_fps": 8.0, "realtime": False, "hold_last_s": 0.0, "crop": crop,
         "rules": {"fight": {**base, "suspect_repeat_s": pause}}} for v, (f, crop) in src.items() for pause in (0, 300)]
node = Pipeline(M.load_yaml("app.yaml"), cams, {}, ROOT, fast=True, faces=False, mqtt=False)
first, got = {}, {c["id"]: [] for c in cams}
bus = FrameBus(node.sources, drop_old=False).start()
try:
    while not bus.done:
        for o in node.process(bus.next_batch(timeout=1.0)):
            c = o.frame.camera_id
            t = (o.frame.ts - first.setdefault(c, o.frame.ts)).total_seconds()
            got[c] += [(e.event_type, round(t, 1), e.episode_id) for e in o.events]
finally:
    bus.stop()
    node.close()

bad = 0
if not any(k == "confirmation" for e in got.values() for k, *_ in e):
    sys.exit("ни одного подтверждения — проверка пустая")
for v in src:
    row = []
    for pause in (0, 300):
        ev = got[f"{v}.p{pause}"]
        sure = {i for k, _, i in ev if k == "confirmation"}
        row.append(([t for k, t, _ in ev if k == "confirmation"], [t for k, t, i in ev if k == "suspicion" and i not in sure]))
        orphan = [i for i in sure if not any(k == "suspicion" and j == i for k, _, j in ev)]
        bad += len(orphan)
    (c0, s0), (c1, s1) = row
    same = c0 == c1
    bad += not same
    print(f"{v}: подтверждения {c0}{' = ' if same else ' НЕ РАВНО '}{c1}; одиночные подозрения {s0} -> {s1}")
print("ИТОГ:", "всё совпало" if not bad else f"расхождений {bad}")
