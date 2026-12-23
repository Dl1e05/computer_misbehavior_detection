"""STRIKE_V1: 45 роликов UCF-Crime/Vandalism (без 5 тестовых) — настоящие камеры, только dev и обучение. ~1 ГБ."""
from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_ucf_crime import OUT, URL, HttpFile  # noqa: E402

TEST = {ln.split()[0] for ln in (OUT / "Temporal_Anomaly_Annotation.txt").read_text().splitlines() if "Vandalism" in ln}


def job(part: int, n: int = 4) -> None:
    zf = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20))
    items = [i for i in zf.infolist() if "/Vandalism/" in i.filename and i.filename.endswith(".mp4")
             and Path(i.filename).name not in TEST]
    for i in sorted(items, key=lambda x: x.filename)[part::n]:
        dst = OUT / i.filename
        if dst.exists() and dst.stat().st_size == i.file_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        with zf.open(i) as src, tmp.open("wb") as f:
            while chunk := src.read(1 << 20):
                f.write(chunk)
        tmp.replace(dst)
        print(dst.name, i.file_size >> 20, "МБ", flush=True)


if __name__ == "__main__":
    assert len(TEST) == 5
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(job, range(4)))
    print("готово")
