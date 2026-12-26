"""v9: финальный test по правилу FIRE_V9.md — один раз. Варианты заморожены в variants_final.json.

    python training/fire/v9/test9.py dry            # сверка: на dev должны выйти уже известные числа
    python training/fire/v9/test9.py run --final    # рамки и вторая ступень (GPU, можно продолжить)
    python training/fire/v9/test9.py table --final
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "v8")]
import cache as C  # noqa: E402
import evaluate as E  # noqa: E402

CV_FRAMES = C.fire_frames
import mmodal as M  # noqa: E402

ROOT, BASE = E.ROOT, E.ROOT / "data/processed/fire/v9/test"
VARS = json.loads((HERE / "variants_final.json").read_text(encoding="utf-8"))
CLS = "v9c1"
WEIGHTS = ROOT / "weights/fire_verifier_v9.pt"


def calm_videos() -> list[dict]:
    """Обычные записи: SAFER-Test и чистые ролики UCF Normal (clean.json)."""
    clean = json.loads((HERE / "clean.json").read_text(encoding="utf-8"))
    dirs = {"safer_test": "data/raw/safer/raw/SAFER-Activites-Test-Dataset/Videos", "ucf_normal": "data/raw/ucf_crime/UCF_Crimes/Videos/Testing_Normal_Videos_Anomaly"}
    return [{"video_id": f"{k}-{Path(f).stem}", "file": f"{d}/{f}", "set": "test", "part": k} for k, d in dirs.items() for f in clean[k]]


def frames(path: Path, process_fps: float = 8.0, hz: float = 3.0):
    """Кадры, как cache.fire_frames; большие ролики 25 к/с декодирует видеокарта."""
    cap = cv2.VideoCapture(str(path))
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    cap.release()
    if w < 1900 or abs(fps - 25) > 0.05:
        yield from CV_FRAMES(path)
        return
    if M.free_gb() < 1.5:
        sys.exit("мало памяти — остановился, готовое сохранено; та же команда продолжит")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", str(path), "-vf", "select='lt(mod(n,9.375),1)'",
                          "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    k = 0
    try:
        while len(buf := p.stdout.read(w * h * 3)) == w * h * 3:
            yield int(np.ceil(9.375 * k)) / 25.0, np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
            k += 1
    finally:
        p.stdout.close()
        p.wait()


def mm_videos(s: str) -> list[dict]:
    return [{"video_id": v, "file": str(f.relative_to(ROOT)), "set": "test", "part": "mmodal"} for v, (f, _) in M.ids(s).items()]


def run(vids: list[dict]) -> None:
    from vision.inference.fire import FireVerifier

    C.CACHE, C.fire_frames, C.video_list = BASE / "cache", frames, lambda: vids
    sys.argv = ["cache.py", "--sets", "test", "--final", "--batch", "8"]
    C.main()
    ver, out = FireVerifier(str(WEIGHTS)), BASE / "probs" / CLS
    out.mkdir(parents=True, exist_ok=True)
    for v in vids:
        f = out / f"{v['video_id']}.npy"
        if not f.exists():
            z = np.load(BASE / f"cache/{v['video_id']}.npz")
            off, jpg, res = z["crop_off"], z["crop_jpg"], []
            for i in range(0, len(off) - 1, 512):
                res.append(ver.probs([cv2.imdecode(jpg[a:b], 1) for a, b in zip(off[i:i + 512], off[i + 1:i + 513])]))
            np.save(f, np.concatenate(res) if res else np.zeros((0, 3), np.float32))
    print("рамки и вторая ступень готовы", flush=True)


def table(s: str, vids: list[dict], calm: list[dict]) -> None:
    fires = [(r["name"], M.clock(r["start"]), M.clock(r["end"])) for r in csv.DictReader(M.LABELS.open(encoding="utf-8")) if r["set"] == s]
    t0s, log, out = {v: t for v, (_, t) in M.ids(s).items()}, [], {}
    data = {v["video_id"]: E.load_video(v["video_id"], CLS) for v in vids + calm}            # нет файла — упадёт ниже, а не пропустит
    for name, var in VARS.items():
        found, n_out, n_calm = {}, 0, {}
        for v in vids:
            for t, box in E.events_of(data[v["video_id"]], var)["fire"]:
                at = t0s[v["video_id"]] + timedelta(seconds=t)
                hit = next((n for n, a, b in fires if a - timedelta(seconds=M.BEFORE) <= at <= b + timedelta(seconds=M.AFTER)), None)
                if hit:
                    found.setdefault(hit, round((at - next(a for n, a, _ in fires if n == hit)).total_seconds(), 1))
                else:
                    n_out += 1
                    log.append([name, "mmodal", v["file"], round(t, 2), at.strftime("%d %H:%M:%S"), *(round(float(q), 4) for q in box)])
        for v in calm:
            for t, box in E.events_of(data[v["video_id"]], var)["fire"]:
                n_calm[v["part"]] = n_calm.get(v["part"], 0) + 1
                log.append([name, v["part"], v["file"], round(t, 2), "", *(round(float(q), 4) for q in box)])
        d = sorted(found.values())
        out[name] = {"found": found, "n": len(fires), "median": float(np.median(d)) if d else None, "outside": n_out, "calm": n_calm}
        print(f"{name:14} пожары {len(found)}/{len(fires)}, задержка медиана {out[name]['median']} макс {max(d, default=None)}; "
              f"вне пламени {n_out}; обычные записи {n_calm or 0}")
        print("    ", found, "| не найдены:", [n for n, _, _ in fires if n not in found])
    hours = {p: round(sum(data[v["video_id"]]["dur"] for v in vids + calm if v["part"] == p) / 3600, 2) for p in {v["part"] for v in vids + calm}}
    print("часы записи:", hours)
    if s == "test":
        BASE.mkdir(parents=True, exist_ok=True)
        (BASE / "result.json").write_text(json.dumps({"variants": out, "hours": hours}, ensure_ascii=False, indent=1), encoding="utf-8")
        with (BASE / "events.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([["variant", "part", "file", "t", "clock", "x1", "y1", "x2", "y2"], *log])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "run", "table"])
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.cmd == "dry":
        return table("dev", mm_videos("dev"), [])                                         # кэш dev: пути ставит mmodal.py
    if not a.final:
        ap.error("test — один раз: --final")
    vids, calm = mm_videos("test"), calm_videos()
    if a.cmd == "run":
        return run(vids + calm)
    E.CACHE, E.PROBS = BASE / "cache", BASE / "probs"
    table("test", vids, calm)


if __name__ == "__main__":
    main()
