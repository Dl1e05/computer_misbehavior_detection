"""T23 на реальном видео: правила abandoned_object и object_taken (параметры cam-01 из cameras.yaml, как в работе)
на 5 роликах MEVA с размеченными кражами (5 × person_steals_object) и 1 × person_abandons_package.

Параметры по этим роликам НЕ подбираются (THEFT_R1.md). Допуски записаны до прогона:
- object_taken засчитан, если событие в [начало кражи − 2 с, конец + 10 с] (правило ждёт confirm_s и ухода);
- abandoned_object — в [начало − 2 с, конец + abandon_s + 10 с] (событие по замыслу через abandon_s после ухода).

    python training/theft/t23_meva.py

Выход: reports/eval/t23_meva_theft.{json,events.csv}.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_events import load_yaml, rule_params, run_videos  # noqa: E402
from vision.eval.matching import match_video, summarize  # noqa: E402

RULES = ("abandoned_object", "object_taken")
ACT = {"object_taken": "person_steals_object", "abandoned_object": "person_abandons_package"}


@dataclass
class Row:
    video_id: str
    file: str
    crop: str = ""


def main() -> None:
    ann = defaultdict(list)
    with (ROOT / "data" / "annotations" / "meva_theft.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ann[r["video"]].append(r)
    rows = [Row(Path(v).stem, v) for v in sorted(ann)]
    rules = {n: rule_params(n, "cam-01", []) for n in RULES}
    after = {"object_taken": 10.0, "abandoned_object": float(rules["abandoned_object"].get("abandon_s", 30)) + 10.0}
    print(f"роликов {len(rows)}, правила {rules}", flush=True)
    args = SimpleNamespace(chunk=8, fps=8.0, hold_s=0.0)
    events, dur, _ = run_videos(rows, rules, args, load_yaml("app.yaml"))

    report = {"created": f"{datetime.now():%Y-%m-%d %H:%M}", "rules": rules, "after_s": after, "results": {}}
    for rule in RULES:
        res = []
        for r in rows:
            ivs = [(float(a["start_s"]), float(a["end_s"])) for a in ann[r.file] if a["type"] == ACT[rule]]
            ts = [t for inc, _et, t, _c in events.get(r.video_id, []) if inc == rule]
            res.append(match_video(r.video_id, dur.get(r.video_id, 300.0), ivs, ts, before_s=2.0, after_s=after[rule]))
        report["results"][rule] = {"overall": summarize(res),
                                   "videos": [{"video": m.video_id, "intervals": m.intervals, "events": m.events,
                                               "tp": m.tp, "fn": m.fn, "fp": m.fp} for m in res]}
        s = report["results"][rule]["overall"]
        print(f"{rule}: найдено {s['tp']}/{s['intervals']}, ложных {s['fp']} за {s['calm_hours']} ч")
    out = ROOT / "reports" / "eval" / "t23_meva_theft"
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with out.with_suffix(".events.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "event", "t_s", "confidence"])
        for vid, evs in sorted(events.items()):
            for inc, et, t, c in evs:
                w.writerow([vid, f"{inc}/{et}", t, c])
    print(f"-> {out.with_suffix('.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
