"""FALL_V5: события настоящего конвейера (test_v5.py --role dev --tag check) против симуляции той же моделью (ансамбль, не OOF).

    python training/fall/check_v5.py
"""
import json

import numpy as np

from data_v5 import ROOT, read
from select_model import LookupRule
from sim_v5 import play
from train_v5 import features
from vision.rules.fall_model import FallScorer

cand = json.loads((ROOT / "reports/eval/fall_v5_candidate.json").read_text(encoding="utf-8"))
head, *lines = (ROOT / "runs/fall/test_v5/check.jsonl").read_text(encoding="utf-8").splitlines()
assert json.loads(head)["fall_compare"]["cand"] == cand
real = {d["id"]: d["ev"]["v5"] for d in map(json.loads, lines)}
net = FallScorer(cand["weights"])
prm = {k: v for k, v in cand.items() if k not in ("weights", "repair")}
same = close = diff = 0
for r in read():
    if r.video_id not in real:
        continue
    tr, x = features(r.video_id, True)
    p = net(np.asarray(x, np.float32))
    tb = {(int(f), int(t)): tuple(map(float, q)) for f, t, q in zip(tr["fi"], tr["tid"], p)}
    sim = play(tr, LookupRule("sim", prm, tb)) if len(x) else []
    a, b = real[r.video_id], sim
    if a == b:
        same += 1
    elif len(a) == len(b) and all(abs(i - j) <= 0.5 for i, j in zip(a, b)):
        close += 1
    else:
        diff += 1
        print("РАЗНИЦА", r.video_id, r.label, "конвейер", a, "симуляция", b)
print(f"роликов {len(real)}: совпало {same}, сдвиг до 0.5 с {close}, разошлось {diff}; событий в конвейере {sum(map(len, real.values()))}")
