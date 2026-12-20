"""FALL_V6: список роликов и разметка EDF (Zenodo 15494102) -> data/splits/fall_v6_edf.csv, data/annotations/fall_v6_edf.csv.

    python training/fall/edf_v6.py          # читает только файл разметки авторов из zip, видео не распаковывает

Начало и конец падения — авторы; UP (через сколько кадров после конца человек начинает подниматься) и «не падения» —
размечено глазами по виду 1 20.12.2026, до запуска любой модели. Виды 1 и 2 сняты одновременно, сдвиг между ними — OFF кадров.
Не входят: вид 3 (авторы не разметили) и peter/view2 (цветных кадров на 362 больше, чем глубины: разметка авторов не совпадает).
"""
import csv
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "data/raw/edf_occu/EDF.zip"
FPS = 30                                     # как в mp4 авторов; в обзоре указано около 25 — время приблизительное
MIN_DOWN = 3 * FPS                           # «не встал»: лежит не меньше 3 с, иначе события от нас не ждём (ТЗ 6.3)
FRAMES = {"zhong": (6214, 6070), "peter": (6750, None), "jianjun": (4785, 4463), "jinhui": (4458, 4388), "songsong": (3674, 3656)}
OFF = {"zhong": 39, "jianjun": 178, "jinhui": -111, "songsong": -141}           # кадр вида 1 минус кадр вида 2, конец записи
UP = {"zhong": [156, 138, 303, 147, 120, 205, 135, 150], "peter": [102, 90, 84, 84, 93, 75, 105, 95],
      "jianjun": [105, 165, 140, 147, 120, 129, 129, 120], "jinhui": [60, 48, 30, 45, 27, 30, 40, 30],
      "songsong": [60, 57, 45, 45, 48, 54, 45, 48]}
OTHER = {"zhong": [("reach_floor", 5385, 5430), ("sit_floor", 5520, 5700), ("lie_self", 5745, 5970)],
         "peter": [("reach_floor", 5205, 5430), ("sit_floor", 5610, 5835), ("lie_self", 5970, 6240)],
         "jianjun": [("reach_floor", 3855, 3945), ("sit_floor", 3990, 4125), ("lie_self", 4260, 4440)],
         "jinhui": [("reach_floor", 3270, 3315), ("sit_floor", 3405, 3585), ("lie_self", 3720, 4035)],
         "songsong": [("reach_floor", 2460, 2685), ("lie_self", 2775, 3135), ("sit_floor", 3180, 3405)]}


def main() -> None:
    falls: dict[tuple, list] = {}
    text = zipfile.ZipFile(ZIP).read("EDF/edf5_startendframes_fallprocess.txt").decode()
    for who, view, s, e in re.findall(r"(\w+)_view(\d) (\d+) (\d+)", text):
        falls.setdefault((who, int(view)), []).append((int(s), int(e)))
    videos, marks = [], []
    for who, counts in FRAMES.items():
        for view, n in enumerate(counts, 1):
            if n is None:
                continue
            vid = f"edf-{who}-v{view}"
            videos.append([vid, f"{ZIP.relative_to(ROOT).as_posix()}!EDF/EDF/{who}/{who}/view{view}/rgb", f"edf-{who}", n, FPS])
            for k, ((s, e), up) in enumerate(zip(falls[who, view], UP[who]), 1):
                marks.append([vid, f"{who}-fall-{k}", "fall_down" if up >= MIN_DOWN else "fall_fast_up", s, e, e + up])
            d = 0 if view == 1 else OFF[who]
            for kind, s, e in OTHER[who]:
                marks.append([vid, f"{who}-{kind}", kind, s - d, "", e - d])
    for path, head, rows in ((ROOT / "data/splits/fall_v6_edf.csv", ["video_id", "file", "group", "frames", "fps"], videos),
                             (ROOT / "data/annotations/fall_v6_edf.csv",
                              ["video_id", "event", "type", "start_f", "down_f", "end_f"], marks)):
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([head, *rows])
    down = [m for m in marks if m[2] == "fall_down"]
    print(f"роликов {len(videos)}, {sum(v[3] for v in videos) / FPS / 60:.1f} мин; падений «не встал» {len({m[1] for m in down})} "
          f"({len(down)} с учётом видов), быстро встал {len({m[1] for m in marks if m[2] == 'fall_fast_up'})}, "
          f"не падений {len({m[1] for m in marks if 'fall' not in m[2]})}")


if __name__ == "__main__":
    main()
