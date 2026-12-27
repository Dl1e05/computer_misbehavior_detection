"""FALL_V5: настоящий прогон конвейера для нескольких правил сразу (правило 1.0, v3, кандидат) — одна запись видео.

    python training/fall/test_v5.py --role dev --limit 60 --tag check      # сверка с записью (sim_v5.py), сколько угодно
    python training/fall/test_v5.py --role test --final                    # fall_test_v3 — ОДИН раз, пишется в test_runs.csv

Кандидат — configs-фрагмент reports/eval/fall_v5_candidate.json: {"weights": ..., пороги}. Без него test не идёт.
Промежуточные события — runs/fall/test_v5/<tag>.jsonl: прерванный прогон продолжается с места, готовое не повторяется.
Метрики и приёмка — раздел 3 FALL_V5.md. Задержка HARE — по 96 роликам с размеченным началом.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from datetime import datetime
from types import SimpleNamespace

import numpy as np

from data_v5 import HOLD, ROOT, read, truth
from eval_events import load_yaml, rule_params, run_videos
from sim_v5 import BASE_V3
from videos_v5 import hare_notes
from vision.eval.matching import match_video, summarize
from vision.rules.base import Rule, register
from vision.rules.fall import FallRule
from vision.rules.fall_model import FallModelRule

CAND = ROOT / "reports/eval/fall_v5_candidate.json"
LOG: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))


@register("fall_compare")
class Compare(Rule):
    """Гоняет несколько правил на одном кадре и запоминает время событий каждого; наружу ничего не отдаёт."""
    incident_type = "fall_compare"
    requires = {"persons", "poses"}

    def __init__(self, camera_id, params):
        super().__init__(camera_id, params)
        self.rules = {"rule_1.0": FallRule(camera_id, params["rule"]), "v3": FallModelRule(camera_id, params["v3"])}
        if params.get("cand"):
            self.rules["v5"] = FallModelRule(camera_id, params["cand"])
        self.t0 = None
        self.events = {n: [] for n in self.rules}
        LOG[camera_id] = self.events

    def update(self, ctx):
        self.t0 = self.t0 or ctx.ts
        for n, r in self.rules.items():
            self.events[n] += [round((d.occurred_at - self.t0).total_seconds(), 3) for d in r.update(ctx)]
        return []


def report(rows, gt, ev, name) -> dict:
    notes = hare_notes()
    res = {r.video_id: match_video(r.video_id, r.duration_s + HOLD, gt[r.video_id], ev[r.video_id].get(name, []))
           for r in rows}
    pos = [r for r in rows if r.label == "positive"]
    part = lambda f: summarize([res[r.video_id] for r in pos if f(r)])  # noqa: E731
    out = {"all": part(lambda r: True), "by": {}}
    for k in sorted({(r.source, t) for r in pos for t in (r.tags.split(";")[0],)}):
        m = part(lambda r, k=k: (r.source, r.tags.split(";")[0]) == k)
        out["by"]["/".join(k)] = [m["tp"], m["intervals"]]
    people = defaultdict(lambda: [0, 0])
    for r in pos:
        people[r.group][0] += res[r.video_id].tp
        people[r.group][1] += 1
    out["by_group"] = dict(people)
    delays = []
    for r in pos:
        if r.source == "hare":
            s = notes.get(r.video_id, {}).get("start_s")
            if s and res[r.video_id].tp:
                delays.append(max(0.0, min(ev[r.video_id][name]) - float(s)))
        else:
            delays += res[r.video_id].delays
    out["delay"] = {"n": len(delays), "p50": round(float(np.percentile(delays, 50)), 2) if delays else None,
                    "p95": round(float(np.percentile(delays, 95)), 2) if delays else None}
    adl = defaultdict(lambda: [0, 0])
    for r in rows:
        if r.label == "negative" and r.source != "meva":
            for k in (r.source + ":" + (r.cls or "adl"), "ВСЕ"):
                adl[k][0] += bool(res[r.video_id].fp)
                adl[k][1] += 1
    out["adl"] = dict(adl)
    m = summarize([res[r.video_id] for r in rows if r.source == "meva"])
    out["meva"] = {"fp": m["fp"], "hours": m["calm_hours"], "per_h": m["fp_per_hour"]}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--role", choices=["dev", "test"], default="dev")
    p.add_argument("--final", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--source", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--cls", default="", help="классы HARE через запятую")
    p.add_argument("--fast", action="store_true", help="детектор и поза через inference/fast.py")
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--cand", default="", help="другой кандидат (только dev), например reports/eval/fall_v6a_candidate.json")
    a = p.parse_args()
    if a.cand and a.role == "test":
        raise SystemExit("--cand — только для dev")
    logging.basicConfig(level=logging.ERROR)
    tag = a.tag or a.role
    out = ROOT / "reports/eval" / f"fall_v5_{tag}.json"
    if a.role == "test":
        if not a.final or not CAND.exists():
            raise SystemExit("test — один раз: нужны --final и reports/eval/fall_v5_candidate.json (выбор на dev записан)")
        if out.exists():
            raise SystemExit(f"{out} уже есть: fall_test_v3 использован")
    src = ROOT / a.cand if a.cand else CAND
    cand = json.loads(src.read_text(encoding="utf-8")) if src.exists() else None
    rules = {"fall_compare": {"rule": rule_params("fall", None, []), "v3": {**BASE_V3, "weights": "weights/fall/m4_v3.pt"},
                              "cand": cand}}
    rows = [r for r in read() if r.role == a.role and (not a.source or r.source in a.source.split(",")) and (not a.cls or r.cls in a.cls.split(","))]
    rows.sort(key=lambda r: r.duration_s)
    if a.limit:
        rows = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, a.limit)]
    part_f = ROOT / "runs/fall/test_v5" / f"{tag}.jsonl"
    part_f.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if part_f.exists():
        head, *lines = part_f.read_text(encoding="utf-8").splitlines()
        if json.loads(head) != rules:
            raise SystemExit(f"{part_f}: начат с другими параметрами")
        done = {d["id"]: d["ev"] for d in map(json.loads, lines)}
    else:
        part_f.write_text(json.dumps(rules, ensure_ascii=False) + "\n", encoding="utf-8")
        if a.role == "test":
            with (ROOT / "reports/eval/test_runs.csv").open("a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), "fall", f"fall_v5_{tag}",
                                         json.dumps(rules, ensure_ascii=False), "fall_test_v3: rule 1.0 + v3 + v5"])
    todo = [r for r in rows if r.video_id not in done]
    args, app = SimpleNamespace(fps=8.0, hold_s=HOLD, chunk=a.chunk), load_yaml("app.yaml")
    if a.fast:
        app["detector"]["fast"] = app["pose"]["fast"] = True
    print(f"роликов {len(rows)}, осталось {len(todo)}", flush=True)
    for i in range(0, len(todo), a.chunk):
        chunk = todo[i:i + a.chunk]
        run_videos(chunk, rules, args, app)
        with part_f.open("a", encoding="utf-8") as fh:
            for r in chunk:
                done[r.video_id] = dict(LOG.pop(r.video_id))
                fh.write(json.dumps({"id": r.video_id, "ev": done[r.video_id]}) + "\n")
        if (i // a.chunk) % 20 == 0:
            print(f"ход: {i + len(chunk)}/{len(todo)}", flush=True)
    gt = truth(rows)
    names = ["rule_1.0", "v3"] + (["v5"] if cand else [])
    rep = {"created": datetime.now().isoformat(timespec="minutes"), "params": rules, "videos": len(rows),
           "results": {n: report(rows, gt, done, n) for n in names}}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    for n, m in rep["results"].items():
        print(f"{n}: recall {m['all']['tp']}/{m['all']['intervals']} = {m['all']['recall']}; {m['by']}; задержка {m['delay']}; "
              f"не-падения {m['adl']}; MEVA {m['meva']}")
    print("ГОТОВО ->", out)


if __name__ == "__main__":
    main()
