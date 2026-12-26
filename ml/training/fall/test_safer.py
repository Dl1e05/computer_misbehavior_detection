"""SAFER-Activities: один прогон правила 1.0, v5_a и (только справка) версии Б. Протокол — FALL_V6.md, раздел 8.

    python training/fall/test_safer.py --smoke 6                      # сверка на dev-роликах, SAFER не трогает
    python training/fall/test_safer.py --part home --final            # ОДИН раз, пишется в test_runs.csv
    python training/fall/test_safer.py --part home --report           # пересчитать отчёт по готовым событиям

Прерванный прогон продолжается с готового места. Последний кадр не повторяется (hold_s = 0).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import time
from collections import Counter, defaultdict
from datetime import datetime
from types import SimpleNamespace

import numpy as np

from data_v5 import ROOT, read
from eval_events import load_yaml, rule_params, run_videos
from vision.rules.base import Rule, register
from vision.rules.fall import FallRule
from vision.rules.fall_model import FallModelRule

EVAL = ROOT / "reports/eval"
NAMES = {"rule_1.0": "правило 1.0", "v5": "v5_a", "v6b": "Б (справка)"}
BEFORE_S, AFTER_S = 1.0, 2.0
LOG: dict[str, dict[str, list]] = {}


@register("fall_safer")
class Safer(Rule):
    """Несколько правил на одном кадре: запоминает время событий каждого, наружу ничего не отдаёт."""
    incident_type = "fall_safer"
    requires = {"persons", "poses"}

    def __init__(self, camera_id, params):
        super().__init__(camera_id, params)
        self.rules = {n: (FallRule if n == "rule_1.0" else FallModelRule)(camera_id, p) for n, p in params.items()}
        self.t0 = None
        LOG[camera_id] = self.events = {n: [] for n in self.rules}

    def prepare(self, ctx, stage):
        for r in self.rules.values():
            r.prepare(ctx, stage)

    def update(self, ctx):
        self.t0 = self.t0 or ctx.ts
        for n, r in self.rules.items():
            self.events[n] += [round((d.occurred_at - self.t0).total_seconds(), 3) for d in r.update(ctx)]
        return []


def rules() -> dict:
    cand = {n: json.loads((EVAL / f"fall_{f}_candidate.json").read_text(encoding="utf-8")) for n, f in
            (("v5", "v5"), ("v6b", "v6b"))}
    return {"rule_1.0": rule_params("fall", None, []), **cand}


def run(rows, params: dict, chunk: int, save=None) -> dict:
    app = load_yaml("app.yaml")
    app["detector"]["fast"] = app["pose"]["fast"] = True
    out, t0 = {}, time.monotonic()
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        run_videos(part, {"fall_safer": params}, SimpleNamespace(fps=8.0, hold_s=0.0, chunk=chunk), app)
        for r in part:
            out[r.video_id] = LOG.pop(r.video_id)
            if save:
                save(r.video_id, out[r.video_id])
        print(f"ход: {i + len(part)}/{len(rows)}, {time.monotonic() - t0:.0f} с", flush=True)
    return out


# ---------------- подсчёт ----------------

def place(v: dict, t: float) -> tuple[str, object]:
    """Куда относится событие: годное падение, другое падение, время без разметки или ложное (и на каком действии)."""
    near = [i for i, f in enumerate(v["falls"]) if f["start"] - BEFORE_S <= t <= f.get("down", f["up"]) + AFTER_S]
    if near:
        i = max(near, key=lambda i: (v["falls"][i]["start"] <= t, v["falls"][i]["start"]))
        f = v["falls"][i]
        return ("hit" if f["valid"] and not f["excluded"] and not f["tail"] else "other_fall"), i
    if any(a <= t <= b for a, b in v["unlabelled"]):
        return "unlabelled", None
    return "false", next((a for a, s, e in reversed(v["actions"]) if s <= t), "до первой строки")


def score(lab: dict, ev: dict, name: str) -> dict:
    pairs, other, false, unl, calm = [], [], [], [], 0.0
    for vid, v in lab.items():
        got = defaultdict(list)
        for t in sorted(ev[vid][name]):
            kind, x = place(v, t)
            if kind == "false":
                false.append({"video": vid, "t": t, "action": x})
            elif kind == "unlabelled":
                unl.append({"video": vid, "t": t})
            else:
                got[x].append(t)
        busy = 0.0
        for i, f in enumerate(v["falls"]):
            busy += f.get("down", f["up"]) - f["start"]
            if f["excluded"]:
                continue
            row = {"video": vid, "record": v["record"], "person": v["person"], "camera": vid[len(v["record"]) + 1:],
                   "start": f["start"], "floor_s": round(f["up"] - f["floor"], 2),
                   "delay": round(max(0.0, got[i][0] - f["start"]), 2) if got[i] else None, "tail": f["tail"]}
            (pairs if f["valid"] and not f["tail"] else other).append(row)
        calm += v["duration"] - busy - sum(b - a for a, b in v["unlabelled"])

    def share(rs, key):
        d = defaultdict(lambda: [0, 0])
        for r in rs:
            d[r[key]][0] += r["delay"] is not None
            d[r[key]][1] += 1
        return dict(sorted(d.items()))
    uniq = {(r["record"], r["start"]): 0 for r in pairs}
    for r in pairs:
        uniq[r["record"], r["start"]] |= r["delay"] is not None
    delays = [r["delay"] for r in pairs if r["delay"] is not None]
    by_p, rng = list(share(pairs, "person").values()), np.random.default_rng(0)
    ci = None
    if len(by_p) >= 5:
        a = np.asarray(by_p)[rng.integers(0, len(by_p), (10000, len(by_p)))].sum(1)
        ci = [round(float(x), 3) for x in np.percentile(a[:, 0] / a[:, 1], [2.5, 97.5])]
    floor = defaultdict(lambda: [0, 0])
    for r in pairs + [r for r in other if not r["tail"]]:
        k = next(n for lim, n in ((1, "<1 с"), (2, "1-2 с"), (3, "2-3 с"), (5, "3-5 с"), (1e9, ">=5 с")) if r["floor_s"] < lim)
        floor[k][0] += r["delay"] is not None
        floor[k][1] += 1
    h = calm / 3600
    return {"found": len(delays), "pairs": len(pairs), "recall": round(len(delays) / len(pairs), 3) if pairs else None,
            "ci95_people": ci, "unique_found": sum(uniq.values()), "unique": len(uniq),
            "delay_p50": round(float(np.percentile(delays, 50)), 2) if delays else None,
            "delay_p95": round(float(np.percentile(delays, 95)), 2) if delays else None,
            "false": len(false), "calm_hours": round(h, 3), "false_per_hour": round(len(false) / h, 2) if h else None,
            "false_by_action": dict(Counter(x["action"] for x in false).most_common()),
            "false_by_video": dict(Counter(x["video"] for x in false).most_common()),
            "unlabelled_events": unl, "by_person": share(pairs, "person"), "by_camera": share(pairs, "camera"),
            "by_time_on_floor": dict(floor), "false_list": false, "pairs_list": pairs}


def smoke(n: int, params: dict, chunk: int) -> None:
    """Те же dev-ролики уже прогнаны 20.12 (test_v5.py, speed_old): события внутри записи должны совпасть (±0.3 с).

    Пачки берём целиком те же: детектор считает камеры вместе, и от соседей по пачке ответ немного меняется (24.12)."""
    if chunk != 4:
        raise SystemExit("--smoke сверяется с пачками по 4")
    old = [json.loads(x) for x in (ROOT / "runs/fall/test_v5/speed_old.jsonl").read_text(encoding="utf-8").splitlines()[1:]]
    info = {r.video_id: r for r in read()}
    packs = [old[i:i + 4] for i in range(0, len(old), 4)]
    must = {"le2i-coffee_room_01-38", "le2i-coffee_room_01-41", "le2i-home_01-2"}       # разошлись в других пачках
    first = [p for p in packs if must & {d["id"] for d in p}]
    rest = [p for p in packs if p not in first and any(d["ev"]["v5"] for d in p)]
    packs = first + [rest[int(i)] for i in np.linspace(0, len(rest) - 1, max(0, n // 4 - len(first)))]
    was = {d["id"]: d["ev"] for p in packs for d in p}
    rows = [info[k] for k in was]
    new, bad, events = run(rows, params, chunk), 0, 0
    for r in rows:
        for name in ("rule_1.0", "v5"):
            x, y = ([t for t in e[r.video_id][name] if t <= r.duration_s - 0.5] for e in (was, new))
            events += len(x)
            if len(x) != len(y) or any(abs(p - q) > 0.3 for p, q in zip(x, y)):
                bad += 1
                print("РАЗНИЦА", r.video_id, name, "было", x, "стало", y)
    print(f"сверка: сравнений {2 * len(rows)}, событий было {events}, разных {bad}")
    if bad > len(rows) // 10:
        raise SystemExit(3)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--part", choices=["home", "lab"])
    p.add_argument("--final", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--chunk", type=int, default=4)
    a = p.parse_args()
    logging.basicConfig(level=logging.ERROR)
    params = rules()
    if a.smoke:
        smoke(a.smoke, params, a.chunk)
        return
    lab_f = EVAL / f"safer_{a.part}_labels.json"
    lab, md5 = json.loads(lab_f.read_text(encoding="utf-8")), hashlib.md5(lab_f.read_bytes()).hexdigest()
    part_f, out_f = ROOT / f"runs/fall/test_safer/{a.part}.jsonl", EVAL / f"fall_safer_{a.part}.json"
    head = {"params": params, "labels_md5": md5,
            "weights_md5": hashlib.md5((ROOT / params["v5"]["weights"]).read_bytes()).hexdigest()}
    if not a.report:
        if not a.final or out_f.exists():
            raise SystemExit("test — один раз: нужен --final, а готового отчёта быть не должно")
        part_f.parent.mkdir(parents=True, exist_ok=True)
        if not part_f.exists():
            part_f.write_text(json.dumps(head, ensure_ascii=False) + "\n", encoding="utf-8")
            with (EVAL / "test_runs.csv").open("a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), "fall", f"fall_safer_{a.part}",
                                         json.dumps(params, ensure_ascii=False), f"SAFER {a.part}: rule 1.0 + v5 + v6b (справка)"])
    first, *lines = part_f.read_text(encoding="utf-8").splitlines()
    if json.loads(first) != head:
        raise SystemExit(f"{part_f}: начат с другими параметрами, весами или разметкой")
    ev = {d["id"]: d["ev"] for d in map(json.loads, lines)}
    todo = [SimpleNamespace(video_id=k, file=f"data/processed/fall/safer/{a.part}/{k}.mp4", crop="")
            for k in sorted(lab, key=lambda k: lab[k]["duration"]) if k not in ev]
    if todo and a.report:
        raise SystemExit(f"не посчитано роликов: {len(todo)}")
    if todo:
        def save(vid, e):
            with part_f.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": vid, "ev": e}) + "\n")
        ev |= run(todo, params, a.chunk, save)
    res = {n: score(lab, ev, n) for n in params}
    out_f.write_text(json.dumps({"created": datetime.now().isoformat(timespec="minutes"), **head, "results": res},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    for n, m in res.items():
        print(NAMES[n], {k: v for k, v in m.items() if not k.endswith("_list") and k != "unlabelled_events"},
              "без разметки:", len(m["unlabelled_events"]))
    print("ГОТОВО ->", out_f)


if __name__ == "__main__":
    main()
