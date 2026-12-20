"""v8: кандидат через настоящий Pipeline (как на узле) — сверка с офлайн-счётом и цена на кадр. Рабочий конфиг не трогаем.

    python training/fire/v8/run_pipeline.py --cand training/fire/v8/candidate.json --parts old-rwf old-flame
    python training/fire/v8/run_pipeline.py --cand ... --bench          # мс на кадр: 1.0.0, v7, v7 + вторая ступень

candidate.json: {"fire": {добавка к app.yaml fire}, "rules": {"fire": {...}, "smoke": {...}}}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402

from cache import fire_frames, video_list  # noqa: E402
from eval_events import load_yaml, run_videos  # noqa: E402


def bench(cand: dict, app: dict) -> None:
    """Обычные кадры и худший случай (на каждом кадре есть рамки v7 — классификатор работает всегда). Батч 8 = 8 камер."""
    from vision.inference.fire import FireDetector
    base = {k: v for k, v in app["fire"].items() if k != "run_hz"}
    c = {**base, **cand["fire"]}
    v7 = {k: v for k, v in c.items() if not k.startswith("verifier")}
    d7 = FireDetector(**v7)
    sets = {"обычные": [], "с рамками": []}
    for v in video_list():
        kind = {"dev8-ubi": "обычные", "old-flame": "с рамками"}.get(v["part"])
        if kind is None or len(sets[kind]) >= 64:
            continue
        got = 0
        for _, im in fire_frames(ROOT / v["file"]):
            if kind == "обычные" or len(d7([im])[0]):
                sets[kind].append(im)
                got += 1
            if got == 8 or len(sets[kind]) >= 64:
                break
    for name, cfg in (("1.0.0", base), ("v7", v7), ("кандидат", c)):
        det = FireDetector(**cfg)
        det.warmup(8)
        for kind, ims in sets.items():
            ts = []
            for rep in range(6):
                for i in range(0, len(ims) - 7, 8):
                    t = time.perf_counter()
                    det(ims[i:i + 8])
                    if rep:
                        ts.append((time.perf_counter() - t) * 1000 / 8)
            nb = sum(len(x) for i in range(0, len(ims) - 7, 8) for x in d7(ims[i:i + 8])) / len(ims)
            print(f"{name:9s} {kind:10s} {np.mean(ts):.2f} мс/кадр, p95 {np.percentile(ts, 95):.2f}; на камеру в секунду "
                  f"(3 прогона) {3 * np.mean(ts):.1f} мс; рамок v7 на кадр {nb:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--parts", nargs="*", default=[])
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--chunk", type=int, default=8)
    a = ap.parse_args()
    if {p for p in a.parts if p.startswith(("hold8", "test"))}:
        ap.error("hold8/test этим скриптом не гоняем")
    cand, app = json.loads(Path(a.cand).read_text(encoding="utf-8")), load_yaml("app.yaml")
    if a.bench:
        return bench(cand, app)
    app["fire"] = {**app["fire"], **cand["fire"]}
    if app["fire"].get("verifier"):
        app["fire"]["verifier"] = str(ROOT / app["fire"]["verifier"])
    for part in a.parts:
        rows = [SimpleNamespace(video_id=v["video_id"], file=v["file"], crop="") for v in video_list() if v["part"] == part]
        ev, _, _ = run_videos(rows, cand["rules"], SimpleNamespace(chunk=a.chunk, fps=8.0, hold_s=0.0), app)
        out = ROOT / f"runs/fire/v8/pipeline_{part}.json"
        out.write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
        n = {t: sum(e[0] == t for v in ev.values() for e in v) for t in ("fire", "smoke")}
        print(part, "роликов", len(rows), "событий", n, "роликов с событием",
              {t: sum(any(e[0] == t for e in v) for v in ev.values()) for t in n}, "->", out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
