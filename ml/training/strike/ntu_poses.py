"""STRIKE_V1: скелеты из NTU RGB+D (подборка PrivHAR, 15 действий) прямо из архива.

Ролики достаются пачками во временную папку, проходят рабочий конвейер (детектор + ByteTrack + pose, 8 кадр/с,
common/extract_poses.py) и удаляются: 34 ГБ на диск не распаковываем. Контрольную сумму каждого ролика проверяет zipfile.
Готовые ролики пропускаются, поэтому прерванный запуск можно просто повторить.

    python training/strike/ntu_poses.py --zip D:/Загрузки/subset_rgb.zip --limit 24     # проба
    python training/strike/ntu_poses.py --zip D:/Загрузки/subset_rgb.zip                # удары + треть остального, ~1.5 ч

Выход: data/processed/strike/poses/<S001C001P001R001A024>.npz (формат как у extract_poses.py).
Условия NTU: только учёба и наука, кадры и веса не публиковать (docs/SOURCES.txt).
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "training/common"):
    sys.path.insert(0, str(ROOT / p))

from extract_poses import SINK, save  # noqa: E402

OUT = ROOT / "data" / "processed" / "strike" / "poses"
NAME = re.compile(r"(S\d{3}C\d{3}P\d{3}R\d{3}A(\d{3}))_rgb\.avi$")
# сначала удар и похожие на него движения, потом спокойные: если остановить раньше, полезное уже готово
HARD, QUIET = (27, 42, 43, 99, 97, 80, 8, 9), (41, 44, 1, 2, 3, 4)


def priority(vid: str, action: int) -> int:
    """0 — все удары, 1 — похожие движения (первый дубль), 2 — треть спокойных (первый дубль), 3 — остальное."""
    if action == 24:
        return 0
    if "R001" not in vid:
        return 3
    if action in HARD:
        return 1
    return 2 if action in QUIET and zlib.crc32(vid.encode()) % 3 == 0 else 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--chunk", type=int, default=8, help="роликов 1080p сразу: больше — не хватает памяти")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="и вторые дубли, и все спокойные движения (14 тыс., ~4 ч)")
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args()

    from eval_events import load_yaml
    from vision.runtime.bus import FrameBus
    from vision.runtime.pipeline import Pipeline

    OUT.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.zip)
    items = [(m[1], int(m[2]), i) for i in z.infolist() if (m := NAME.search(i.filename))]
    random.Random(0).shuffle(items)
    items = sorted((x for x in items if args.all or priority(x[0], x[1]) < 3), key=lambda x: priority(x[0], x[1]))
    empty = OUT.parent / "empty.txt"
    skip = set(empty.read_text().split()) if empty.exists() else set()
    done = {p.stem for p in OUT.glob("*.npz")} | skip
    todo = [x for x in items if x[0] not in done]
    print(f"нужно {len(items)}, готово {len(items) - len(todo)}, осталось {len(todo)}", flush=True)
    todo = todo[:args.limit or None]
    app, shared, t0 = load_yaml("app.yaml"), None, time.time()
    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        tmp = Path(tempfile.mkdtemp(prefix="ntu_"))
        try:
            cams = []
            for vid, _, info in chunk:
                f = tmp / f"{vid}.avi"
                with z.open(info) as src, f.open("wb") as dst:       # чтение до конца проверяет CRC
                    shutil.copyfileobj(src, dst, 1 << 20)
                cams.append({"id": vid, "source": str(f), "process_fps": args.fps, "realtime": False, "crop": None,
                             "hold_last_s": 0.0, "rules": {"pose_recorder": {}}})
            node = Pipeline(app, cams, {}, ROOT, fast=True, faces=False, mqtt=False, shared=shared)
            shared = shared or node
            bus = FrameBus(node.sources, drop_old=False).start()
            try:
                while not bus.done:
                    node.process(bus.next_batch(timeout=1.0))
            finally:
                bus.stop()
                node.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for vid, _, _ in chunk:
            frames = SINK.pop(vid, [])
            if frames:
                save(OUT / f"{vid}.npz", frames)
            else:
                with empty.open("a") as fh:
                    fh.write(vid + "\n")
        n = min(i + args.chunk, len(todo))
        if n == len(todo) or (i // args.chunk) % 10 == 0:
            print(f"  {n}/{len(todo)}  {n / (time.time() - t0):.2f} ролика/с", flush=True)


if __name__ == "__main__":
    main()
