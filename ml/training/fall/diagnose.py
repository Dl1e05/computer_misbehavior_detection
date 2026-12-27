"""FALL_V5, шаг 1: где теряются падения у модели fall_model — по записи dev и out-of-fold оценкам.

Каждое размеченное падение dev получает ровно одну причину (первая подходящая сверху вниз):

  found         событие есть
  not_seen      человека почти нет в треках: видим < 30% времени от начала падения + 5 с
  lost_on_floor падение видно, но лежащий пропал: видим < 30% времени лёжа (первые 5 с)
  track_switch  в падении один трек, лежит другой (новый трек не унаследовал «упал»)
  no_pose       трек есть, но скелета нет в > 70% кадров от начала падения + 5 с, и модель не узнала
  model         трек и скелет есть, P(падает) ни разу не дошла до порога
  not_still     модель узнала, но проверка «лежит неподвижно» не завершилась
Задержка найденных раскладывается: начало -> порог модели -> событие.

    python training/fall/diagnose.py --name m4_v3

Только dev. Выход: reports/eval/fall_v5_diag_<name>.csv + сводка в консоль.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training" / "fall"))

from eval_events import HOLD_S  # noqa: E402
from select_model import run_lookup  # noqa: E402
from simulate import load  # noqa: E402
from vision.eval.datasets import read_intervals, read_manifest  # noqa: E402

V3 = {"fall_thr": 0.9, "ground_thr": 0.3, "still_s": 2.0, "still_motion": 0.05, "get_up_s": 0.5}
ORDER = ["found", "not_seen", "lost_on_floor", "track_switch", "no_pose", "model", "not_still"]


def lying_start(video_segs, start: float) -> float:
    """Конец сегмента fall, который начался в start (дальше человек лежит)."""
    for s, e, c in video_segs or []:
        if c == 1 and abs(s - start) < 0.15:
            return e
    return start + 1.0


def classify(tr: dict, table: dict, start: float, lie: float, end: float, events: list[float], prm: dict) -> dict:
    ts = np.asarray(tr["ts"])
    hit = [t for t in events if start - 1 <= t <= end + 2]
    win = np.flatnonzero((ts >= start) & (ts <= min(start + 5, end)))
    floor = np.flatnonzero((ts >= lie) & (ts <= min(lie + 5, end)))
    act = np.flatnonzero((ts >= start - 0.5) & (ts <= lie))
    fr = tr["frames"]
    seen = np.mean([bool(fr.get(int(i))) for i in win]) if len(win) else 0.0
    seen_floor = np.mean([bool(fr.get(int(i))) for i in floor]) if len(floor) else 0.0
    pose = [any(kp is not None for _, kp in fr.get(int(i), [])) for i in win if fr.get(int(i))]
    pose_share = float(np.mean(pose)) if pose else 0.0
    ids_act = Counter(t.track_id for i in act for t, _ in fr.get(int(i), []))
    ids_floor = Counter(t.track_id for i in floor for t, _ in fr.get(int(i), []))
    best, t_thr = 0.0, None
    for i in np.flatnonzero((ts >= start - 0.5) & (ts <= end)):
        for t, _ in fr.get(int(i), []):
            p = table.get((int(i), t.track_id), (1, 0, 0))[1]
            best = max(best, p)
            if t_thr is None and p >= prm["fall_thr"]:
                t_thr = float(ts[i])
    if hit:
        why = "found"
    elif seen < 0.3:
        why = "not_seen"
    elif seen_floor < 0.3:
        why = "lost_on_floor"
    elif ids_act and ids_floor and not set(ids_act) & set(ids_floor):
        why = "track_switch"
    elif t_thr is not None:
        why = "not_still"
    elif pose_share < 0.3:
        why = "no_pose"
    else:
        why = "model"
    return {"why": why, "seen": round(float(seen), 2), "seen_floor": round(float(seen_floor), 2),
            "pose": round(pose_share, 2), "ids_act": len(ids_act), "ids_floor": len(ids_floor),
            "p_max": round(float(best), 3), "to_thr_s": None if t_thr is None else round(t_thr - start, 2),
            "delay_s": round(max(0.0, hit[0] - start), 2) if hit else None, "fall_len_s": round(lie - start, 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", default="m4_v3")
    a = p.parse_args()
    from train_model import omnifall_classes, urfall_classes

    z = np.load(ROOT / "runs" / "fall" / a.name / "oof.npz")
    vids = list(z["video_ids"])
    table: dict[str, dict] = defaultdict(dict)
    for v, f, t, pr in zip(z["vid"], z["fi"], z["tid"], z["probs"]):
        table[vids[v]][(int(f), int(t))] = tuple(float(x) for x in pr)
    rows = {r.video_id: r for r in read_manifest(ROOT / "data/manifest.csv") if r.task == "fall" and r.split == "dev"}
    segs = {**omnifall_classes(ROOT), **urfall_classes(ROOT, list(rows.values()))}
    out = []
    for iv in read_intervals(ROOT / "data/annotations/events.csv"):
        r = rows.get(iv.video_id)
        if r is None or iv.type != "fall":
            continue
        tr = load(r.video_id)
        end = r.duration_s + HOLD_S["fall"] if iv.to_end else iv.end_s
        ev = run_lookup(tr, V3, r.video_id, table[r.video_id])
        src = r.source + ("_top" if "overhead" in r.tags else "_side" if "side" in r.tags else "")
        lie = min(lying_start(segs.get(r.video_id), iv.start_s), end)
        out.append({"video_id": r.video_id, "source": src, "start_s": iv.start_s,
                    **classify(tr, table[r.video_id], iv.start_s, lie, end, ev, V3)})
    dst = ROOT / "reports" / "eval" / f"fall_v5_diag_{a.name}.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{'источник':<14}{'всего':>6}" + "".join(f"{k:>15}" for k in ORDER))
    for s in sorted({o["source"] for o in out}):
        c = Counter(o["why"] for o in out if o["source"] == s)
        print(f"{s:<14}{sum(c.values()):>6}" + "".join(f"{c[k]:>15}" for k in ORDER))
    for s in ["le2i", None]:
        f = [o for o in out if o["why"] == "found" and o["to_thr_s"] is not None and s in (None, o["source"])]
        d, t = np.array([o["delay_s"] for o in f]), np.array([o["to_thr_s"] for o in f])
        print(f"задержка {s or 'все'} (n={len(f)}): всего p50 {np.percentile(d, 50):.1f} p95 {np.percentile(d, 95):.1f}; "
              f"до порога модели p50 {np.percentile(t, 50):.1f} p95 {np.percentile(t, 95):.1f}; "
              f"порог->событие p50 {np.percentile(d - t, 50):.1f} p95 {np.percentile(d - t, 95):.1f}")
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
