"""События драки на демо-ролике по эпизодам: episode_id, время в ролике, участники, оценка (FIGHT_V9.md, 20.12).

    python training/fight/demo_events.py --src data/demo/cam-fight.mp4 --rules k
    python training/fight/demo_events.py --src data/demo/cam-fight.mp4 --rules old
    python training/fight/demo_events.py --rules k --set merge_s=30      # параметр правила поверх конфига

--rules k — backend_rules.fight (K), old — fight у cam-fight в cameras.yaml (1.0.0). Один проход ролика без реального
темпа, при process_fps 8 (при показе по кругу каждый проход — новая сессия камеры: правило начинает заново).
"""
import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
logging.basicConfig(level=logging.ERROR)

import run_node  # noqa: E402
from eval_events import load_yaml  # noqa: E402
from vision.runtime.bus import FrameBus  # noqa: E402
from vision.runtime.pipeline import Pipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", default="data/demo/cam-fight.mp4")
    p.add_argument("--rules", default="k", choices=["k", "old"])
    p.add_argument("--set", action="append", default=[], help="параметр правила fight: key=value")
    p.add_argument("--out", default="")
    a = p.parse_args()
    app, cfg = load_yaml("app.yaml"), load_yaml("cameras.yaml")
    run_node.apply_rule_versions(app)
    by = {c["id"]: c for c in cfg["cameras"]}
    import yaml
    fight = cfg["backend_rules"]["fight"] if a.rules == "k" else by["cam-fight"]["rules"]["fight"]
    fight = {**fight, **{k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in a.set)}}
    cam = {"id": "demo", "source": a.src, "process_fps": 8, "realtime": False,
           "rules": {"fight": fight}}
    rows, t0 = [], None
    node = Pipeline(app, [cam], {}, ROOT, fast=True, faces=False, mqtt=False,
                    on_event=lambda e: rows.append(e))
    bus = FrameBus(node.sources, drop_old=False).start()
    try:
        while not bus.done:
            batch = bus.next_batch(timeout=1.0)
            if batch and t0 is None:
                t0 = batch[0].ts
            node.process(batch)
    finally:
        bus.stop()
        node.close()
    out = []
    for e in rows:
        d = json.loads(e.to_bytes())
        t = (e.occurred_at - t0).total_seconds()
        out.append({"t": round(t, 2),
                    "type": d["event_type"], "episode": d["episode_id"].split(":", 1)[1], "conf": d["confidence"],
                    "tracks": [q["track_id"] for q in d["participants"]],
                    "boxes": [[round(v, 2) for v in q["bbox"]] for q in d["participants"]]})
    for r in out:
        print(json.dumps(r, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
