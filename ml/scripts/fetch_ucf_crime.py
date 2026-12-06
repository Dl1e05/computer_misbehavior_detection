"""R1 (кражи, вандализм — только исследование, ТЗ 18.3): нужные файлы UCF-Crime без скачивания всего архива.

UCF-Crime (Sultani, Chen, Shah, CVPR 2018) — один zip 103 ГБ на сервере UCF. Сервер отдаёт файл по диапазонам
байт, поэтому читаем только оглавление zip и вынимаем нужные ролики по одному. Условия: на странице набора
лицензии нет — используем только для исследования, видео и обученные на нём веса не публикуем (как RWF-2000).

    python scripts/fetch_ucf_crime.py --list                 # состав архива: классы, число роликов, ГБ
    python scripts/fetch_ucf_crime.py                        # скачать набор R1 (~30 ГБ, классы ниже + сплиты)

Набор R1: Stealing, Shoplifting, Vandalism (все), обычные ролики test (150, все) и обычные train — случайные
--normals (200 из 800, seed 0: все 800 — 73 ГБ), сплиты Anomaly_Detection_splits и временная разметка test
(отдельный zip на сайте; интервалы есть только у test).

Повторный запуск докачивает недостающее (готовый файл с верным размером пропускается).
Сервер отдаёт ~0.5 МБ/с на соединение — второй процесс с --reverse качает навстречу (вместе ~2×):

    python scripts/fetch_ucf_crime.py --reverse
Выход: data/raw/ucf_crime/<путь в архиве> и data/raw/ucf_crime/SOURCE.txt.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "ucf_crime"
URL = "https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip"
ANN_URL = "https://www.crcv.ucf.edu/projects/real-world/Temporal_Anomaly_Annotation_For_Testing_Videos.zip"
SOURCE = ("UCF-Crime: W. Sultani, C. Chen, M. Shah, Real-world Anomaly Detection in Surveillance Videos, CVPR 2018.\n"
          f"{URL}\nhttps://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/\n"
          "Лицензии на странице нет: только исследование (R1, ТЗ 18.3); видео и веса не публикуем.\n")
# R1: кражи и вандализм + обычные ролики; файлы сплитов берутся всегда
CLASSES = ("Stealing", "Shoplifting", "Vandalism", "Testing_Normal_Videos_Anomaly")
TRAIN_NORMAL = "/Training_Normal_Videos_Anomaly/"


class HttpFile(io.RawIOBase):
    """Файл на HTTP-сервере, читаемый диапазонами байт; для zipfile — обычный seekable файл."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = self.get(self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def get(self, a: int, z: int) -> bytes:
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{z}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except OSError as e:
                print(f"  повтор {attempt + 1}: {e}", file=sys.stderr)
                time.sleep(2 ** attempt)
        raise OSError(f"не удалось прочитать байты {a}-{z}")


def wanted(name: str) -> bool:
    if name.endswith("/"):
        return False
    if "Anomaly_Detection_splits/" in name or name.lower().endswith((".txt", ".docx")):
        return True
    return any(f"/{c}/" in name for c in CLASSES)


def select(infos, normals: int) -> list:
    """Файлы набора R1: wanted() + случайные `normals` обычных роликов train (seed 0, порядок не зависит от сети)."""
    import random
    sel = [i for i in infos if wanted(i.filename)]
    pool = sorted((i for i in infos if TRAIN_NORMAL in i.filename and not i.is_dir()), key=lambda i: i.filename)
    pick = random.Random(0).sample(pool, min(normals, len(pool)))
    return sel + sorted(pick, key=lambda i: i.filename)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="только показать состав архива")
    ap.add_argument("--normals", type=int, default=200, help="обычных роликов train (из 800)")
    ap.add_argument("--reverse", action="store_true", help="качать с конца списка (второй процесс навстречу)")
    args = ap.parse_args()

    zf = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20))
    infos = zf.infolist()
    if args.list:
        by = defaultdict(lambda: [0, 0])
        for i in infos:
            if i.is_dir():
                continue
            parts = i.filename.split("/")
            key = "/".join(parts[:-1]) or "."
            by[key][0] += 1
            by[key][1] += i.file_size
        for k in sorted(by):
            print(f"{by[k][0]:5d}  {by[k][1] / 1e9:7.2f} ГБ  {k}")
        sel = [i for i in infos if wanted(i.filename)]
        print(f"\nнабор R1: {len(sel)} файлов, {sum(i.file_size for i in sel) / 1e9:.1f} ГБ")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SOURCE.txt").write_text(SOURCE, encoding="utf-8")
    ann = OUT / "Temporal_Anomaly_Annotation.txt"
    if not ann.exists():
        with urllib.request.urlopen(ANN_URL, timeout=120) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        name = next(n for n in z.namelist() if n.endswith("Temporal_Anomaly_Annotation.txt"))
        ann.write_bytes(z.read(name))
    sel = select(infos, args.normals)
    total = sum(i.file_size for i in sel)
    done = 0
    for k, i in enumerate(sel[::-1] if args.reverse else sel, 1):
        dst = OUT / i.filename
        if dst.exists() and dst.stat().st_size == i.file_size:
            done += i.file_size
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f"{dst.suffix}.{os.getpid()}.part")     # своё имя: можно качать в 2 процесса
        with zf.open(i) as src, tmp.open("wb") as f:
            while chunk := src.read(8 << 20):
                f.write(chunk)
        if dst.exists() and dst.stat().st_size == i.file_size:       # второй процесс успел раньше
            tmp.unlink(missing_ok=True)
        else:
            tmp.replace(dst)
        done += i.file_size
        print(f"{k}/{len(sel)}  {done / 1e9:.1f}/{total / 1e9:.1f} ГБ  {i.filename}", flush=True)
    print("готово")


if __name__ == "__main__":
    main()
