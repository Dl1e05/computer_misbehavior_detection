"""MmodalFire (reports/eval/FIRE_MMODAL.md): 1.0.0 и v8 на записи потолочной камеры лаборатории. Код — cache.py и evaluate.py.

    python training/fire/v8/mmodal.py run --set dev      # рамки (GPU, можно прервать и продолжить) и вторая ступень
    python training/fire/v8/mmodal.py table --set dev    # события настоящим правилом, сравнение с разметкой
test (8 и 10 августа) — только с --final, один раз, для приёмки новой модели.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cache as C  # noqa: E402
import evaluate as E  # noqa: E402

ROOT = C.ROOT
VIDEO = ROOT / "data/raw/mmodalfire/x/orig/Video"
BASE = ROOT / "data/processed/fire/mmodal"
LABELS = ROOT / "data/annotations/mmodal_fire_intervals.csv"
CLS = ROOT / "runs/fire/v8/c2/best.pt"
C.CACHE = E.CACHE = BASE / "cache"
E.PROBS = BASE / "probs"
# файл -> часы на кадре в 5-ю секунду (август 2022)
CLOCK = {"dev": {
    1000100: "01 15:59:51", 2000000: "01 17:13:03", 2000100: "02 08:40:19", 2000300: "02 09:33:31", 3000000: "02 09:55:29",
    4000200: "02 14:10:16", 5000000: "02 15:39:50", 5000100: "02 17:12:01", 6000000: "02 17:47:52", 7000100: "03 09:58:31",
    8000000: "03 11:42:11", 9000000: "03 13:38:37", 10000000: "03 15:28:32", 11000000: "03 16:59:25", 11000100: "04 10:54:08",
    12000000: "04 11:57:16", 13000000: "04 13:56:20", 14000000: "04 15:46:53"}, "test": {
    14000100: "08 09:51:49", 16000000: "08 14:08:13", 17000000: "08 15:40:58", 18000000: "08 17:22:11", 19000200: "10 09:50:14",
    20000000: "10 10:03:39", 21000000: "10 11:57:48", 22000000: "10 13:21:10", 23000000: "10 14:53:30", 24000000: "10 16:26:21"}}
P = {"person_mask": True}
VARIANTS = {"1.0.0": {"model": "v2", "det": 0.25, "rule": P},
            "1.0.0+flicker": {"model": "v2", "det": 0.25, "rule": {**P, "flicker": True}},
            "v8": {"model": "v7", "det": 0.15, "cls": {"fire": 0.3, "smoke": 0.6}, "fuse": True,
                   "rule": {**P, "flicker": True}, "rule_smoke": {"flicker": False}}}
BEFORE, AFTER = 5.0, 15.0


def clock(s: str) -> datetime:
    return datetime.strptime("2022-08-" + s, "%Y-%m-%d %H:%M:%S")


def frames(path: Path, process_fps: float = 8.0, hz: float = 3.0):
    """Те же кадры, что cache.fire_frames (25 к/с: n = ceil(9.375 k)), но декодирует видеокарта."""
    if free_gb() < 1.5:
        sys.exit(f"свободно {free_gb():.1f} ГБ памяти — остановился, готовые файлы сохранены; та же команда продолжит")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", str(path), "-vf", "select='lt(mod(n,9.375),1)'",
                          "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size, k = 1920 * 1080 * 3, 0
    try:
        while len(buf := p.stdout.read(size)) == size:
            yield int(np.ceil(9.375 * k)) / 25.0, np.frombuffer(buf, np.uint8).reshape(1080, 1920, 3).copy()
            k += 1
    finally:
        p.stdout.close()
        p.wait()


def free_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 2**30


def ids(s: str) -> dict[str, tuple[Path, datetime]]:
    return {f"mmodal-{k}": (VIDEO / f"Downtest_ch01_{k:017d}.mp4", clock(t) - timedelta(seconds=5)) for k, t in CLOCK[s].items()}


def run(s: str) -> None:
    import cv2
    from vision.inference.fire import FireVerifier

    C.fire_frames = frames
    C.video_list = lambda: [{"video_id": v, "file": str(f.relative_to(ROOT)), "set": s, "part": s} for v, (f, _) in ids(s).items()]
    sys.argv = ["cache.py", "--sets", s, "--final", "--batch", "8"]
    C.main()
    ver, out = FireVerifier(str(CLS)), E.PROBS / "c2"
    out.mkdir(parents=True, exist_ok=True)
    for v in ids(s):
        if not (out / f"{v}.npy").exists():
            z = np.load(E.CACHE / f"{v}.npz")
            off, jpg, res = z["crop_off"], z["crop_jpg"], []
            for i in range(0, len(off) - 1, 512):
                res.append(ver.probs([cv2.imdecode(jpg[a:b], 1) for a, b in zip(off[i:i + 512], off[i + 1:i + 513])]))
            np.save(out / f"{v}.npy", np.concatenate(res) if res else np.zeros((0, 3), np.float32))
    print("вторая ступень готова", flush=True)


def table(s: str) -> None:
    fires = [(r["name"], clock(r["start"]), clock(r["end"])) for r in csv.DictReader(LABELS.open(encoding="utf-8")) if r["set"] == s]
    vids, out, dur = ids(s), {}, 0.0
    for name, var in VARIANTS.items():
        ev = {"fire": [], "smoke": []}
        dur = 0.0
        for v, (_, t0) in vids.items():
            if not (E.CACHE / f"{v}.npz").exists():
                print("нет", v)
                continue
            d = E.load_video(v, "c2")
            dur += d["dur"]
            for inc, xs in E.events_of(d, var).items():
                ev[inc] += [(t0 + timedelta(seconds=t), v, t, tuple(round(float(q), 3) for q in b)) for t, b in xs]
        found, fp = {}, []
        for e in ev["fire"]:
            hit = next((n for n, a, b in fires if a - timedelta(seconds=BEFORE) <= e[0] <= b + timedelta(seconds=AFTER)), None)
            if hit is None:
                fp.append(e)
            elif hit not in found:
                found[hit] = (e[0] - next(a for n, a, _ in fires if n == hit)).total_seconds()
        calm = (dur - sum((b - a).total_seconds() + BEFORE + AFTER for _, a, b in fires)) / 3600
        dl = sorted(found.values())
        print(f"{name}: огонь {len(found)}/{len(fires)}, задержка медиана {np.median(dl) if dl else None}, макс {max(dl, default=None)}; "
              f"ложный огонь {len(fp)} за {calm:.1f} ч ({len(fp) / calm:.2f}/ч); событий дыма {len(ev['smoke'])}")
        print("   не найдены:", [n for n, _, _ in fires if n not in found], "| задержки:", found)
        print("   ложные:", [(e[0].strftime("%d %H:%M:%S"), e[3]) for e in fp][:40])
        out[name] = {"found": found, "n": len(fires), "calm_h": round(calm, 2),
                     "fp": [(e[0].isoformat(), e[1], e[2], e[3]) for e in fp], "smoke": [e[0].isoformat() for e in ev["smoke"]]}
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / f"table_{s}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table"])
    ap.add_argument("--set", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.set == "test" and not a.final:
        ap.error("test — один раз, для приёмки новой модели: --final")
    (run if a.cmd == "run" else table)(a.set)
