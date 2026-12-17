"""Кривая порогов J2 и 1.0.0 по сохранённым трассам (dev + OOF, НЕ test), ложные по помещениям MEVA, где теряются драки.

    python training/fight/sweep_j2.py
"""
import sys
from pathlib import Path
from collections import defaultdict
ML = str(Path(__file__).resolve().parents[2])
sys.path[:0] = [ML + "/training/fight", ML + "/src"]
import numpy as np, torch
import train_j as J, train_j2 as J2
from vision.analytics.fight_video import make_head

traces, fold, rows, roles, iv = J2.load_all()
tr_u, tr_m = J.load_set("ubi_dev"), J.load_set("meva_dev")
rows_u, rows_m = J.dev_rows("ubi_dev"), J.dev_rows("meva_dev")
ck = torch.load(ML + "/weights/fight_video_m3_j2.pt", map_location="cpu", weights_only=False)
print("ckpt sets:", ck["train"]["sets"], "| hidden", ck["head_hidden"], "| trace sets:", list(traces))
heads = []
for st in ck["head_states"]:
    h = make_head(ck["head_in"], ck["head_hidden"]); h.load_state_dict(st); heads.append(h.cuda().eval())

parts = {"ubi_dev": (J2.episode_curves(tr_u, J2.scores(tr_u, heads)), rows_u),
         "meva_dev": (J2.episode_curves(tr_m, J2.scores(tr_m, heads)), rows_m)}
for s, tr in traces.items():
    if s == "rwf": continue
    oof = J2.scores(tr, heads, only={v: fold[v] for v in tr})
    parts["ubi_train_oof" if s == "ubi_train" else s + "_oof"] = (J2.episode_curves(tr, oof), [(v, rows[v][1], rows[v][2]) for v in tr])
base = J2.baseline_parts(traces, rows, tr_u, rows_u, tr_m, rows_m)

def line(tag, p, thr):
    e = J2.evaluate(p, thr); u, d, m = e["ubi"], e["ubi_dev"], e["meva"]
    room = defaultdict(lambda: [0, 0.0])
    for n, (c, r) in p.items():
        if n.startswith("meva"):
            for x in J2.results(c, r, thr):
                cam = x.video_id.rsplit(".", 1)[-1]
                g = J2.MEVA_ROOM.get(cam, "other:" + cam)
                s = J2.summarize([x]); room[g][0] += s["fp"]; room[g][1] += s["calm_hours"] or 0
    print(f"{tag} thr {thr:.4f} | UBI {u['tp']}/{u['intervals']} {u['tp']/u['intervals']:.0%} fp/h {u['fp_per_hour']} p95 {u['delay_p95_s']}"
          f" | dev {d['tp']}/{d['intervals']} fp/h {d['fp_per_hour']} | MEVA {m['fp']} / {m['calm_hours']} h | "
          + ", ".join(f"{k} {a}/{b:.1f}h" for k, (a, b) in sorted(room.items())))

for t in (0.95, 0.91197, 0.89, 0.87, 0.85, 0.82, 0.8, 0.75, 0.7, 0.6, 0.5): line("J2   ", parts, t)
for t in (0.99, 0.975, 0.95, 0.9266, 0.9, 0.85, 0.8, 0.7, 0.5): line("1.0.0", base, t)

# где теряются драки при рабочем пороге J2
thr = 0.91197
cnt = defaultdict(int); lens = defaultdict(list)
for tr, rw, name in ((tr_u, rows_u, "ubi_dev"), (traces["ubi_train"], [(v, rows[v][1], rows[v][2]) for v in traces["ubi_train"]], "ubi_train")):
    sc = J2.scores(tr, heads) if name == "ubi_dev" else J2.scores(tr, heads, only={v: fold[v] for v in tr})
    missing = [v for v, _, i in rw if i and v not in tr]
    if missing: print(name, "видео с драками без трассы:", len(missing))
    for v, dur, ivs in rw:
        for a, b in ivs:
            if v not in tr: k = "нет подозрения M2"; mx = None
            else:
                t, ok = tr[v]["t"], tr[v]["ok"]; w = (t >= a - 1) & (t <= b + 2)
                if not w.any(): k = "нет подозрения M2"
                elif not (w & ok).any(): k = "есть эпизод, но клип непригоден"
                else:
                    mx = sc[v][w & ok].max()
                    k = "M3 >= порога" if mx >= thr else "M3 0.7-0.91" if mx >= .7 else "M3 0.5-0.7" if mx >= .5 else "M3 < 0.5"
            cnt[k] += 1; lens[k].append(b - a)
print("\nинтервалов:", sum(cnt.values()))
for k, n in sorted(cnt.items(), key=lambda z: -z[1]): print(f"  {k}: {n}; медиана длины {np.median(lens[k]):.1f} c")
