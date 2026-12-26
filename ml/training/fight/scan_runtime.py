"""Рабочее правило (backend_rules.fight, scan_pairs) против симуляции замера (scan_pairs.py events, подряд 1): те же ли тревоги.

Ролики ubi_dev (их J2 не видела, в замере и в узле одна и та же оценка — среднее голов): все, где сканирование добавило тревогу, и
ещё несколько коротких. repeat_s и merge_s выключены — в замере их не было. Это сверка кода, а не точность.
"""
import json

import numpy as np
import torch
import train_j2 as J2
import trace_m3 as M
from det_swap import fight_lists
from lowfps import ROOT
from scan_pairs import OUT, events
from vision.analytics.fight_video import make_head
from vision.runtime.bus import FrameBus
from vision.runtime.pipeline import Pipeline

ck = torch.load(ROOT / "weights/fight_video_m3_j2.pt", map_location="cpu", weights_only=False)
heads = []
for st in ck["head_states"]:
    h = make_head(ck["head_in"], ck["head_hidden"])
    h.load_state_dict(st)
    heads.append(h.eval())
tr = {v: dict(np.load(OUT / "ubi_dev" / f"{v}.npz")) for v in fight_lists()[0]["ubi_dev"]}
sc = J2.scores(tr, heads, only=None)
sim = {v: events(d, sc[v], 1) for v, d in tr.items()}
short = sorted((v for v in tr if tr[v]["dur"] < 240), key=lambda v: float(tr[v]["dur"]))
new = [v for v in short if len(sim[v]) > len(events(tr[v], sc[v], 0))]
pick = list(dict.fromkeys(new[:6] + [v for v in short if sim[v]][:3] + short[-3:]))
files = {r.video_id: r for r in M.rows_for("ubi_dev")}
fight = {**M.load_yaml("cameras.yaml")["backend_rules"]["fight"], "repeat_s": 0, "merge_s": 0}
cams = [{"id": v, "source": files[v].file, "process_fps": 8.0, "realtime": False, "hold_last_s": 0.0, "rules": {"fight": fight},
         "crop": [float(x) for x in files[v].crop.split(",")] if files[v].crop else None} for v in pick]
node = Pipeline(M.load_yaml("app.yaml"), cams, {}, ROOT, fast=True, faces=False, mqtt=False)
first, got = {}, {v: [] for v in pick}
bus = FrameBus(node.sources, drop_old=False).start()
try:
    while not bus.done:
        for o in node.process(bus.next_batch(timeout=1.0)):
            c = o.frame.camera_id
            t = (o.frame.ts - first.setdefault(c, o.frame.ts)).total_seconds()
            got[c] += [round(t, 1) for e in o.events if e.event_type == "confirmation"]
finally:
    bus.stop()
    node.close()
for v in pick:
    print(v, f"{float(tr[v]['dur']):.0f} с", "добавлено парами" if v in new else "", "замер", json.dumps([round(x, 1) for x in sim[v]]), "узел", got[v])
