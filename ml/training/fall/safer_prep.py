"""SAFER-Activities: проверка файлов, уменьшение кадра и разметка — всё ДО запуска моделей (FALL_V6.md, раздел 8).

    python training/fall/safer_prep.py check --part home      # sha256 с сервера HF, длина и частота кадров
    python training/fall/safer_prep.py proxy --part home      # ширина 1280, все кадры -> data/processed/fall/safer/<part>
    python training/fall/safer_prep.py labels --part home     # reports/eval/safer_<part>_labels.json + md5 в печать

Падение годное, если после `fall` человек до подъёма лежит в сумме >= 3 с (сесть или упасть на колени в промежутке можно).
Время без разметки (перерывы > 2 с, начало и конец ролика) — отдельно: что там происходит, авторы не пишут.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/safer/raw"
PARTS = {"home": RAW / "SAFER-Activites-Test-Dataset", "lab": RAW / "Safer-Activities-Full-Dataset/normal",
         "train": RAW / "Safer-Activities-Full-Dataset/normal"}      # train — другие люди, FALL_V6.md, раздел 9
FLOOR = {"lie_down", "lying_down"}
DOWN = FLOOR | {"sit_floor", "sit", "sitting_down", "bend"}      # ещё не встал: тревога здесь не ложная
MIN_FLOOR_S, GAP_S = 3.0, 2.0


def secs(s: str) -> float:
    h, m, x = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(x)


def record_of(stem: str) -> str:
    """Day_02_P01_Camera_02 -> Day_02_P01; day_normal_p05_cam2 -> day_normal_p05; ..._p001_d04 -> ..._p001."""
    return re.sub(r"_(Camera_\d+|cam\d+|d\d+)$", "", stem)


def actions(f: Path) -> list[tuple[str, float, float]]:
    with f.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    out = [(r[1].strip(), secs(r[2]), secs(r[3])) for r in rows if len(r) >= 4 and r[1].strip()]
    return sorted(out, key=lambda x: x[1])


def falls(acts) -> list[dict]:
    out = []
    for i, (a, s, e) in enumerate(acts):
        if a != "fall":
            continue
        j = i + 1
        while j < len(acts) and acts[j][0] in DOWN and acts[j][1] - acts[j - 1][2] <= GAP_S:
            j += 1
        lie = [x for x in acts[i + 1:j] if x[0] in FLOOR]          # упал на колени (bend), потом лёг — тоже на полу
        up, down = lie[-1][2] if lie else e, acts[j - 1][2]
        out.append({"start": round(s, 3), "floor": round(e, 3), "up": round(up, 3),
                    "valid": sum(x[2] - x[1] for x in lie) >= MIN_FLOOR_S})
        if down > up:                                              # после этого сидел или стоял на коленях
            out[-1]["down"] = round(down, 3)
    return out


def unlabelled(acts, dur: float) -> list[tuple[float, float]]:
    out, t = [], 0.0
    for _, s, e in acts:
        if s - t > GAP_S:
            out.append((round(t, 3), round(s, 3)))
        t = max(t, e)
    return out + ([(round(t, 3), round(dur, 3))] if dur - t > GAP_S else [])


def probe(f: Path) -> dict:
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration", "-of", "json", str(f)],
                       capture_output=True, text=True, check=True).stdout
    return json.loads(o)["streams"][0]


def videos(part: str, only: str = "") -> list[Path]:
    keep = ROOT / f"data/splits/safer_{part}_records.txt"          # записи, которые берём (у home — все)
    keep = set(keep.read_text(encoding="utf-8").split()) if keep.exists() else None
    return [f for f in sorted((PARTS[part] / "Videos").glob("*.mp4"))
            if re.search(only, f.stem) and (keep is None or record_of(f.stem) in keep)]


def check(part: str, only: str) -> None:
    from huggingface_hub import HfApi
    base = PARTS[part].relative_to(ROOT / "data/raw/safer").as_posix()
    tree = HfApi().list_repo_tree("SAFER-Activities/SAFER-Activities", base + "/Videos", repo_type="dataset")
    want = {Path(x.path).name: (x.size, x.lfs.sha256) for x in tree if getattr(x, "lfs", None)}
    files = videos(part, only)

    def one(f: Path):
        h = hashlib.sha256()
        with f.open("rb") as fh:
            while b := fh.read(1 << 22):
                h.update(b)
        return f, (f.stat().st_size, h.hexdigest()) == want.get(f.name), probe(f)
    bad = 0
    with ThreadPoolExecutor(3) as ex:
        for f, ok, p in ex.map(one, files):
            bad += not ok
            print("ok " if ok else "BAD", f.name, p["codec_name"], f"{p['width']}x{p['height']}", p["r_frame_rate"],
                  p["avg_frame_rate"], p["nb_frames"], p["duration"], flush=True)
    print(f"файлов {len(files)}, на сервере {len([n for n in want if re.search(only, Path(n).stem) and (part == 'home' or record_of(Path(n).stem) in {record_of(f.stem) for f in files})])}, плохих {bad}")


def run_ffmpeg(f: Path, tmp: Path, dec: list[str], up: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *dec, "-i", str(f), "-an", "-vf", up + "scale_cuda=1280:-2:interp_algo=lanczos",
                    "-fps_mode", "passthrough", "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0",
                    str(tmp)], check=True)


def proxy(part: str, only: str, minutes: float = 0) -> None:
    """minutes > 0 — новые ролики после этого времени не начинать: частями, когда мало памяти."""
    t0 = time.monotonic()
    decoders: Queue = Queue()
    decoders.put(True)
    decoders.put(False)
    dst = ROOT / "data/processed/fall/safer" / part
    dst.mkdir(parents=True, exist_ok=True)

    def one(f: Path):
        out, tmp = dst / f.name, dst / (f.stem + ".part.mp4")
        if not out.exists():
            if minutes and time.monotonic() - t0 > minutes * 60:
                return None
            gpu = decoders.get()                # один ролик декодирует видеокарта, другой — процессор: кадры те же до бита
            dec, up = (["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], "") if gpu else (
                ["-threads", "6", "-init_hw_device", "cuda=cu", "-filter_hw_device", "cu"], "format=nv12,hwupload_cuda,")
            try:
                run_ffmpeg(f, tmp, dec, up)
            finally:
                decoders.put(gpu)
            tmp.replace(out)
        a, b = probe(f), probe(out)
        same = a["nb_frames"] == b["nb_frames"] and a["r_frame_rate"] == b["r_frame_rate"]
        return f.name, same, b["nb_frames"], f"{b['width']}x{b['height']}"
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(one, videos(part, only)))
    done = [r for r in res if r]
    for r in done:
        if not r[1]:
            print("НЕ СОШЛОСЬ", *r)
    print(f"готово {len(done)}, осталось {len(res) - len(done)}, кадры или частота не сошлись: {sum(not r[1] for r in done)}")


def labels(part: str, only: str) -> None:
    acts = {f.stem: actions(f) for f in sorted((PARTS[part] / "CSVs").glob("*.csv"))}
    ex_f = ROOT / f"data/splits/safer_{part}_exclude.csv"      # video_id,fall_start,причина — после просмотра кадров
    ex = {}
    if ex_f.exists():
        with ex_f.open(encoding="utf-8", newline="") as fh:
            ex = {(r["video_id"], round(float(r["fall_start"]), 1)): r["why"] for r in csv.DictReader(fh)}
    out = {}
    for f in videos(part, only):
        rec, dur = record_of(f.stem), float(probe(f)["duration"])
        fs = [{**x, "excluded": ex.get((f.stem, round(x["start"], 1)), ""), "tail": x["up"] + 1 > dur or dur - x["floor"] < 4}
              for x in falls(acts[rec])]
        out[f.stem] = {"record": rec, "person": rec.split("_")[-1].lower(), "duration": round(dur, 3), "falls": fs,
                       "unlabelled": unlabelled(acts[rec], dur), "actions": acts[rec]}
    dst = ROOT / f"reports/eval/safer_{part}_labels.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    ok = [(k, x) for k, v in out.items() for x in v["falls"] if x["valid"] and not x["excluded"] and not x["tail"]]
    free = sum(b - a for v in out.values() for a, b in v["unlabelled"])
    print(f"{dst.name}: роликов {len(out)}, часов {sum(v['duration'] for v in out.values()) / 3600:.2f}, без разметки "
          f"{free / 3600:.2f} ч; пар падение-камера {sum(len(v['falls']) for v in out.values())}, годных {len(ok)}, "
          f"уникальных годных {len({(out[k]['record'], x['start']) for k, x in ok})}; md5 {hashlib.md5(dst.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["check", "proxy", "labels"])
    p.add_argument("--part", choices=list(PARTS), required=True)
    p.add_argument("--only", default="", help="регулярка по имени ролика")
    p.add_argument("--minutes", type=float, default=0, help="proxy: не начинать новые ролики после стольких минут")
    a = p.parse_args()
    if a.what == "proxy":
        proxy(a.part, a.only, a.minutes)
    else:
        {"check": check, "labels": labels}[a.what](a.part, a.only)
