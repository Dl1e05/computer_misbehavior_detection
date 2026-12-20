"""FALL_V5: оценки рабочей старой модели v3 на роликах dev, которых она не видела (HARE, MEVA) -> runs/fall/v3_new/oof.npz.

v3 обучена на Le2i/GMDCSA24/UR/части MEVA; здесь — база для сравнения на новой комнате. Без поиска пропавшего, как v3 и работает.
    python training/fall/score_v3.py && python training/fall/sim_v5.py --name v3_new --source hare
"""
import numpy as np

from data_v5 import ROOT, read
from train_v5 import features
from vision.rules.fall_model import FallScorer

rows = [r for r in read() if r.role == "dev" and r.source == "hare"]
net = FallScorer("weights/fall/m4_v3.pt")
P, V, F, T = [], [], [], []
for n, r in enumerate(rows):
    tr, x = features(r.video_id, False)
    if tr is None or not len(x):
        continue
    P.append(net(np.asarray(x, np.float32)))
    V.append(np.full(len(x), n, np.int32))
    F.append(tr["fi"])
    T.append(tr["tid"])
out = ROOT / "runs/fall/v3_new"
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "oof.npz", probs=np.concatenate(P), vid=np.concatenate(V), fi=np.concatenate(F),
                    tid=np.concatenate(T), video_ids=np.asarray([r.video_id for r in rows]), repaired=False)
print("роликов", len(rows), "окон", sum(map(len, P)))
