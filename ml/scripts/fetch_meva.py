"""M1 v7: обычное CCTV в зданиях без огня — MEVA (Kitware/IARPA, CC BY 4.0), публичный S3 без регистрации.

Зачем: v5/v6 находят маленький огонь в помещениях, но ложнят на обычных камерах. Нужны часы видео из зданий,
похожих на университет (MEVA снят в учебном городке: школа со спортзалом, коридоры, холл, админкорпус,
автостанция). Огня в MEVA нет (37 действий людей и машин, без огня/курения в разметке); кадры с ложными
срабатываниями всё равно смотрим глазами.

Камеры разобраны по кадру с каждой (01.12): помещение / улица / тепловизор (352x240, не берём). Камеры, которые
смотрят на одно помещение, — одна группа (G299+G330 — один спортзал, G419+G420 — одна лестница у входа,
G326+G329 — админкорпус). Группа целиком в одной роли:

  mine — ищем ошибки модели -> трудные негативы в обучение;
  dev  — новый замер ложных тревог в час для правила выбора (вместе с RWF measure);
  test — один раз после выбора.

    python scripts/fetch_meva.py                # ~150 роликов по 5 мин; скачивает, сжимает, оригинал удаляет

Каждый ролик: 1080p 30 к/с (~150 МБ) -> ffmpeg 1280 по длинной стороне, 8 к/с (как process_fps оценки),
H.264 crf 23, без звука (~10 МБ). Повторный запуск докачивает недостающее. Выход: data/raw/meva/{mine,dev,test}/
*.mp4 и data/raw/meva/selection.csv (ключ S3, камера, группа, роль).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "meva"
BUCKET = "https://mevadata-public-01.s3.amazonaws.com/"
LICENSE = "MEVA (Kitware/IARPA DIVA, mevadata.org): CC BY 4.0"

# группа -> (камеры, помещение?, роль, роликов на камеру)
GROUPS = {
    "school-gym":       (["G299", "G330"], True, "mine", 12),
    "admin":            (["G326", "G329"], True, "mine", 12),
    "bus-corridor":     (["G508"], True, "mine", 12),
    "school-outdoor":   (["G336", "G424"], False, "mine", 6),
    "school-stairs":    (["G419", "G420"], True, "dev", 8),
    "bus-waiting":      (["G331"], True, "dev", 8),
    "bus-outdoor":      (["G340", "G505"], False, "dev", 4),
    "school-lobby":     (["G421"], True, "test", 8),
    "school-hallway":   (["G423"], True, "test", 8),
    "hospital-outdoor": (["G341", "G436"], False, "test", 4),
}


def catalog() -> list[dict]:
    path = OUT / "catalog.csv"
    if path.exists():
        return list(csv.DictReader(path.open(encoding="utf-8")))
    import re
    rows, token = [], None
    while True:
        q = {"list-type": "2", "prefix": "drops-123-r13/"} | ({"continuation-token": token} if token else {})
        x = urllib.request.urlopen(BUCKET + "?" + urllib.parse.urlencode(q), timeout=60).read().decode()
        for k, s in re.findall(r"<Key>([^<]*)</Key><LastModified>[^<]*</LastModified><ETag>[^<]*</ETag>"
                               r"<Size>(\d+)</Size>", x):
            m = re.match(r".*/(\d{4}-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.([a-z]+)\.(G\d+)\.r13\.avi$", k)
            if m:
                d, a, b, site, cam = m.groups()
                sec = lambda t: sum(int(v) * f for v, f in zip(t.split("-"), (3600, 60, 1)))  # noqa: E731
                rows.append({"key": k, "size": s, "date": d, "start": a, "dur_s": sec(b) - sec(a),
                             "site": site, "cam": cam})
        t = re.findall(r"<NextContinuationToken>([^<]*)<", x)
        if not t:
            break
        token = t[0]
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return [{k: str(v) for k, v in r.items()} for r in rows]


def pick(rows: list[dict], n: int) -> list[dict]:
    """n полных (5 мин) роликов камеры, равномерно по датам и часам — разный свет и люди."""
    full = sorted((r for r in rows if int(r["dur_s"]) >= 290), key=lambda r: (r["date"], r["start"]))
    if len(full) <= n:
        return full
    return [full[round(i * (len(full) - 1) / (n - 1))] for i in range(n)]


def fetch(key: str, dst: Path) -> None:
    tmp = dst.with_suffix(f".{os.getpid()}.avi.part")       # своё имя: можно качать в 2 процесса
    with urllib.request.urlopen(BUCKET + key, timeout=300) as r, tmp.open("wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    scale = "scale='if(gt(iw,ih),1280,-2)':'if(gt(iw,ih),-2,1280)'"
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-vf", f"fps=8,{scale}", "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                        str(dst.with_suffix(f".{os.getpid()}.tmp.mp4"))], capture_output=True, text=True)
    tmp.unlink(missing_ok=True)
    if p.returncode:
        dst.with_suffix(f".{os.getpid()}.tmp.mp4").unlink(missing_ok=True)
        raise RuntimeError(p.stderr[-300:])
    dst.with_suffix(f".{os.getpid()}.tmp.mp4").replace(dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true", help="только показать выбор")
    ap.add_argument("--reverse", action="store_true", help="качать с конца списка (второй процесс навстречу)")
    args = ap.parse_args()

    by_cam = defaultdict(list)
    for r in catalog():
        by_cam[r["cam"]].append(r)
    sel = []
    for g, (cams, indoor, role, n) in GROUPS.items():
        for cam in cams:
            for r in pick(by_cam[cam], n):
                name = f"{r['date']}.{r['start']}.{r['site']}.{cam}"
                sel.append({"name": name, "key": r["key"], "cam": cam, "group": f"meva-{g}", "role": role,
                            "indoor": int(indoor), "file": f"data/raw/meva/{role}/{name}.mp4"})
    roles = defaultdict(int)
    for s in sel:
        roles[s["role"]] += 1
    print(f"выбрано {len(sel)}: {dict(roles)}", flush=True)
    if args.dry:
        return
    with (OUT / "selection.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    (OUT / "SOURCE.txt").write_text(
        f"{LICENSE}\nhttps://mevadata.org, s3://mevadata-public-01/drops-123-r13 (публично, без регистрации).\n"
        "Сжато: 1280 по длинной стороне, 8 к/с, H.264 crf 23 (scripts/fetch_meva.py). Ключи — selection.csv.\n",
        encoding="utf-8")
    errors = 0
    for i, s in enumerate(sel[::-1] if args.reverse else sel, 1):
        dst = ROOT / s["file"]
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            fetch(s["key"], dst)
        except Exception as e:                                   # сеть/битый файл — пропускаем, докачаем повтором
            errors += 1
            print(f"  ошибка {s['name']}: {e}", flush=True)
        if i % 10 == 0:
            print(f"  {i}/{len(sel)}", flush=True)
    print(f"готово, ошибок {errors} -> {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
