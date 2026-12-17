"""M4: открытые наборы падений с камерой высоко в углу (как в университете, ~3 м) + метки OmniFall.

Источники (проверено 07.12.2026):
  caucafall  Mendeley 7w7fccy7ky v5, CC BY 4.0. 10 человек x 10 роликов (5 падений, 5 ADL), камера HIKVISION
             в верхнем углу комнаты, 23 к/с. Берём только .avi (~120 МБ), кадры .png и маски не нужны.
  gmdcsa24   GitHub ekramalam/GMDCSA24-..., MIT. 4 человека, 160 роликов (78 падений), дома. ~1.1 ГБ.
  le2i       dat@UBFC FallDataset.zip, CC BY-NC-SA 3.0 (только некоммерческое). 190 роликов, 6 сцен
             (Coffee room, Home, Lecture room, Office), камера в углу, 320x240. 8.95 ГБ.
  MCFD (Монреаль, 8 камер) — сайт закрыт проверкой от ботов; скачать вручную из браузера, если понадобится.

Временная разметка — OmniFall (huggingface simplexsigil2/omnifall, labels/*.csv, CC BY-NC-SA 4.0):
data/raw/omnifall/labels/{caucafall,GMDCSA24,le2i}.csv; путь ролика в метках = путь файла без расширения.

    python scripts/fetch_fall_data.py --source caucafall
    python scripts/fetch_fall_data.py --source gmdcsa24
    python scripts/fetch_fall_data.py --source le2i        # долго; повтор той же команды докачивает

Выход: data/raw/{caucafall,gmdcsa24,le2i}/... Повтор пропускает готовое; в конце «готово, ошибок N».
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "dataset-fetch/1.0"}

MENDELEY = "https://data.mendeley.com/public-api/datasets/7w7fccy7ky"
GMDCSA_ZIP = ("https://codeload.github.com/ekramalam/"
              "GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/zip/refs/heads/master")
LE2I_DL = "https://search-data.ubfc.fr/imvia/dl_data.php?file=101"
LE2I_SIZE = 9_609_000_000          # ~8.95 ГБ по странице; точный размер берём из ответа сервера


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def download(url: str, dst: Path, resume: bool = True, chunk: int = 1 << 20) -> None:
    """Качает в dst.part с докачкой по Range, затем переименовывает."""
    part = dst.with_suffix(dst.suffix + ".part")
    have = part.stat().st_size if (resume and part.exists()) else 0
    headers = dict(UA)
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        if have and r.status != 206:                      # сервер не умеет Range — заново
            have = 0
        total = have + int(r.headers.get("Content-Length") or 0)
        mode = "ab" if have else "wb"
        t0, last = time.time(), 0.0
        with part.open(mode) as fh:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                fh.write(buf)
                have += len(buf)
                if total > 50 << 20 and time.time() - last > 10:
                    last = time.time()
                    mb = have / 2**20
                    print(f"    {mb:,.0f} / {total / 2**20:,.0f} МБ ({mb / max(1e-6, last - t0):.1f} МБ/с с запуска)",
                          flush=True)
    if total and have < total:
        raise IOError(f"оборвалось на {have} из {total} байт — повторите команду")
    part.replace(dst)


def safe_extract(zp: Path, out: Path, keep=lambda name: True, strip_top: bool = False) -> int:
    """Распаковка без выхода за пределы out (архивы — недоверенные данные)."""
    out = out.resolve()
    n = 0
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            if info.is_dir() or not keep(info.filename):
                continue
            parts = Path(info.filename).parts[1 if strip_top else 0:]
            if not parts:
                continue
            target = (out / Path(*parts)).resolve()
            if out not in target.parents:
                raise ValueError(f"подозрительный путь в архиве: {info.filename}")
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            n += 1
    return n


def fetch_caucafall() -> int:
    out = RAW / "caucafall"
    folders = get_json(f"{MENDELEY}/folders/5")
    by_id = {f["id"]: f for f in folders}
    errors = 0
    for f in folders:
        parent = by_id.get(f.get("parent_id"), {})
        if not parent.get("name", "").startswith("Subject."):
            continue
        kind = "fall" if f["name"].lower().startswith("fall") else "adl"
        files = get_json(f"{MENDELEY}/files?folder_id={f['id']}&version=5")
        for x in files:
            if not x["filename"].lower().endswith(".avi"):
                continue
            dst = out / kind / x["filename"]
            if dst.exists() and dst.stat().st_size == x["size"]:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                download(x["content_details"]["download_url"], dst, resume=False)
                print(f"  {kind}/{x['filename']}", flush=True)
            except Exception as e:                                   # докачаем повтором
                errors += 1
                print(f"  ошибка {x['filename']}: {e}", flush=True)
    return errors


def fetch_gmdcsa24() -> int:
    out = RAW / "gmdcsa24"
    zp = RAW / "_zips" / "gmdcsa24.zip"
    zp.parent.mkdir(parents=True, exist_ok=True)
    if not zp.exists():
        download(GMDCSA_ZIP, zp, resume=False)              # codeload не всегда отдаёт Range
    # в репозитории папки «Subject 1»; в метках OmniFall — «Subject_1»
    n = safe_extract(zp, out, strip_top=True)
    for d in sorted(out.glob("Subject *")):
        d.rename(d.with_name(d.name.replace(" ", "_")))
    print(f"  распаковано файлов: {n}")
    return 0


def fetch_le2i() -> int:
    out = RAW / "le2i"
    zp = RAW / "_zips" / "le2i_FallDataset.zip"
    zp.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    if not zp.exists():
        for attempt in range(20):            # ссылка на хранилище живёт 5 мин — берём свежую на каждую попытку
            try:
                download(LE2I_DL, zp)
                break
            except Exception as e:
                errors = 1
                print(f"  обрыв ({e}); попытка {attempt + 2}", flush=True)
                time.sleep(5)
        else:
            return errors
    # внутри — zip на сцену: «<Сцена>/[Videos/]video (i).avi», «<Сцена>/Annotation_files/video (i).txt».
    # Имена строим сами (как в метках OmniFall): le2i/<Сцена>/video_<i>.avi, разметка авторов — ann/video_<i>.txt
    n = 0
    with zipfile.ZipFile(zp) as z:
        for scene_zip in [s for s in z.namelist() if s.lower().endswith(".zip")]:
            scene = re.sub(r"[^A-Za-z0-9_]", "", Path(scene_zip).stem)        # Coffee_room_01 / Lecture_room
            with zipfile.ZipFile(z.open(scene_zip)) as inner:
                for info in inner.infolist():
                    m = re.search(r"video \((\d+)\)\.(avi|txt)$", info.filename, re.I)
                    if info.is_dir() or not m:
                        continue
                    sub = "ann/" if m.group(2).lower() == "txt" else ""
                    target = out / scene / f"{sub}video_{int(m.group(1))}.{m.group(2).lower()}"
                    if target.exists() and target.stat().st_size == info.file_size:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with inner.open(info) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    n += 1
    print(f"  распаковано файлов: {n}")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", required=True, choices=["caucafall", "gmdcsa24", "le2i"])
    a = p.parse_args()
    errors = {"caucafall": fetch_caucafall, "gmdcsa24": fetch_gmdcsa24, "le2i": fetch_le2i}[a.source]()
    print(f"готово, ошибок {errors}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
