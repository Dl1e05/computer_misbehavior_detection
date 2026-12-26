"""FALL_V5: скорость узла с настоящими backend_rules в реальном темпе и разбивка по стадиям.

    python training/fall/bench_v5.py --rules new --cams 4 --dur 60            # 4 демо-камеры, K + v5
    python training/fall/bench_v5.py --rules new --src data/demo/cam-hall.mp4  # худший случай: толпа на всех камерах
    python training/fall/bench_v5.py --rules k --cams 4                       # K без падения (сколько остаётся запаса)

--rules: new — backend_rules как есть; old — драка 1.0.0 + правило падения 1.0; k — новая драка + правило 1.0; v5 — драка 1.0.0 + v5.
Нужно: кадров/с на камеру >= 7.6, пропуски <= 5%. Считает и мс на пачку кадров по стадиям.
"""
import argparse
import collections
import json
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
logging.basicConfig(level=logging.ERROR)

import torch  # noqa: E402

import run_node  # noqa: E402
from eval_events import load_yaml  # noqa: E402
from vision.analytics.tracker import CameraTracker  # noqa: E402
from vision.rules import RULES  # noqa: E402
from vision.rules import fall_model as fm  # noqa: E402
from vision.runtime.bus import FrameBus  # noqa: E402
from vision.runtime.pipeline import Pipeline  # noqa: E402

T = collections.defaultdict(lambda: [0, 0.0])              # основной поток: из этого складываются мс на кадр
SIDE = collections.defaultdict(lambda: [0, 0.0])           # другие потоки (лица): идут рядом, кадры их не ждут
LOCK = threading.Lock()                                    # таймеры пишут оба потока


def wrap(obj, name, label):
    """Вложенные вызовы той же метки не считаем: J2 внутри зовёт score модели 1.0.0 — иначе время ступени 2 двоится."""
    f, inside = getattr(obj, name), threading.local()        # «внутри» — у каждого потока своё

    def g(*a, **k):
        if getattr(inside, "on", False):
            return f(*a, **k)
        inside.on, t = True, time.perf_counter()
        try:
            r = f(*a, **k)
        finally:
            inside.on = False
        spent = time.perf_counter() - t
        with LOCK:
            x = (T if threading.current_thread() is threading.main_thread() else SIDE)[label]
            x[0] += 1
            x[1] += spent
        return r
    setattr(obj, name, g)


def timers(clear: bool = False) -> tuple[dict, dict]:
    """Снимок таймеров: (основной поток, другие потоки)."""
    with LOCK:
        got = tuple({k: tuple(v) for k, v in d.items()} for d in (T, SIDE))
        if clear:
            T.clear()
            SIDE.clear()
    return got


def memory_mb() -> int:
    import psutil
    return round(psutil.Process().memory_full_info().uss / 2**20)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rules", default="new", choices=["new", "old", "k", "v5"])
    p.add_argument("--cams", type=int, default=4)
    p.add_argument("--dur", type=float, default=60)
    p.add_argument("--src", default="")
    p.add_argument("--threads", type=int, default=0, help="torch.set_num_threads; 0 — не менять")
    p.add_argument("--fast", action="store_true", help="детектор и поза через inference/fast.py")
    p.add_argument("--faces", action="store_true", help="с лицами участников, как на узле (снимки — во временную папку)")
    p.add_argument("--set", action="append", default=[], help="параметр fall_model: key=value")
    p.add_argument("--set-fight", action="append", default=[], help="параметр fight: key=value")
    a = p.parse_args()
    import yaml
    if a.threads:
        torch.set_num_threads(a.threads)
    app, cfg = load_yaml("app.yaml"), load_yaml("cameras.yaml")
    run_node.apply_rule_versions(app)
    if a.fast:
        app["detector"]["fast"] = app["pose"]["fast"] = True
    rules = dict(cfg["backend_rules"])
    rules.pop("zone_intrusion", None)
    by = {c["id"]: c for c in cfg["cameras"]}
    if a.rules == "v5":
        rules["fight"] = by["cam-fight"]["rules"]["fight"]
    if a.rules in ("old", "k"):
        rules.pop("fall_model", None)
        rules["fall"] = by["cam-fall"]["rules"]["fall"]
        if a.rules == "old":
            rules["fight"] = by["cam-fight"]["rules"]["fight"]
    if "fall_model" in rules and a.set:
        rules["fall_model"] = {**rules["fall_model"],
                               **{k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}}
    if "fight" in rules and a.set_fight:
        rules["fight"] = {**rules["fight"], **{k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set_fight)}}
    for name in rules:
        wrap(RULES[name], "prepare", f"правило {name}: prepare")
        wrap(RULES[name], "update", f"правило {name}: update")
    wrap(CameraTracker, "update", "трекер")
    if "fall_model" in rules:
        wrap(fm.FallModelRule, "_repaired", "  падение: поиск")
        wrap(fm.FallModelRule, "observe", "  падение: окна")
        wrap(fm.FallModelRule, "probs", "  падение: GRU")
    if "fight" in rules:
        from vision.analytics.fight_video import VideoFightScorer
        wrap(VideoFightScorer, "score", "  драка: ступень 2")
    if a.faces:
        import tempfile

        from vision.face.participants import ParticipantCollector
        app["face"]["storage"] = tempfile.mkdtemp(prefix="bench_faces_")
        wrap(ParticipantCollector, "on_frame", "лица: кропы (без потока — и поиск)")
        wrap(ParticipantCollector, "_process", "  лица: участник")
    src = [a.src] if a.src else sorted(str(x) for x in (ROOT / "data/demo").glob("cam-*.*"))
    cams = [{"id": f"{Path(src[i % len(src)]).stem}-{i + 1}", "source": src[i % len(src)], "process_fps": 8,
             "realtime": True, "loop": True, "rules": rules} for i in range(a.cams)]
    ev = collections.Counter()
    node = Pipeline(app, cams, {}, ROOT, faces=a.faces, mqtt=False,
                    on_event=lambda e: ev.update([f"{e.camera_id} {e.incident_type}/{e.event_type}"]))
    bus = FrameBus(node.sources, drop_old=True).start()
    t = time.monotonic()
    while time.monotonic() - t < 15:                                   # прогрев
        node.process(bus.next_batch(timeout=0.5))
    node.metrics.reset()
    mem0 = memory_mb()
    timers(clear=True)
    ev.clear()
    d0, p0, busy, batches, tracks = dict(bus.dropped), dict(bus.produced), 0.0, 0, 0
    t = time.monotonic()
    while time.monotonic() - t < a.dur:
        b = bus.next_batch(timeout=0.5)
        t1 = time.perf_counter()
        outs = node.process(b)
        busy += time.perf_counter() - t1
        batches += 1
        tracks += sum(len(o.tracks) for o in outs)
    el = time.monotonic() - t
    main_t, side_t = timers()                                          # до close(): он дожидается лиц, это уже не замер
    bus.stop()
    node.close()
    m = node.metrics
    n = sum(m.frames.values())
    lat = [x[1] for x in m.latency_ms]
    drop = sum(bus.dropped[c] - d0.get(c, 0) for c in bus.dropped)
    prod = sum(bus.produced[c] - p0.get(c, 0) for c in bus.produced)
    print("ИТОГ", json.dumps({
        "rules": a.rules, "cams": a.cams, "src": Path(a.src).name, "set": a.set, "fast": a.fast, "threads": torch.get_num_threads(),
        "fps_min": round(min(m.frames.get(c["id"], 0) for c in cams) / el, 2), "drop_pct": round(100 * drop / max(prod, 1), 1),
        "busy_pct": round(100 * busy / el), "lat_p50": round(float(np.percentile(lat, 50))),
        "lat_p95": round(float(np.percentile(lat, 95))), "people": round(tracks / max(n, 1), 1),
        "ram_mb": [mem0, memory_mb()],
        "vram_mb": round(torch.cuda.max_memory_allocated() / 2**20), "events": dict(ev)}, ensure_ascii=False))
    print(f"мс на кадр камеры (кадров {n}, пачек {batches}): детектор {sum(m.det_ms) / n:.1f}, поза {sum(m.pose_ms) / n:.1f}, "
          f"огонь {sum(m.fire_ms) / n:.1f}, аналитика {sum(m.analytics_ms) / n:.1f}; нужно всего <= {1000 / 8 / a.cams:.1f}")
    for k, (c, s) in main_t.items():
        print(f"  {k:26} {1000 * s / n:6.1f} мс/кадр, вызовов {c}, {1000 * s / max(c, 1):.1f} мс/вызов")
    for k, (c, s) in side_t.items():
        print(f"в отдельном потоке (в мс на кадр не входит): {k.strip()} — вызовов {c}, {1000 * s / max(c, 1):.1f} мс/вызов, "
              f"занят {100 * s / el:.1f}% времени")


if __name__ == "__main__":
    main()
