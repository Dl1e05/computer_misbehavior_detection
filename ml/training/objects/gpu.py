"""Очередь на единственную видеокарту: data/GPU_BUSY.txt (правило всех сессий). Чужой файл не трогаем — ждём."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "data/GPU_BUSY.txt"


@contextmanager
def gpu(what: str, eta: str, wait_s: float = 6 * 3600):
    text = f"тема: предметы/кражи (OBJECTS_V1)\nзапущено: {what}\nначало: {{}}\nпрогноз: {eta}\npid: {os.getpid()}\n"
    start, told = time.time(), False
    while True:
        try:
            with LOCK.open("x", encoding="utf-8") as fh:             # атомарно: двое не займут сразу
                fh.write(text.format(f"{datetime.now():%Y-%m-%d %H:%M}"))
            break
        except FileExistsError:
            if not told:
                print("видеокарта занята, жду", flush=True)
                told = True
            if time.time() - start > wait_s:
                raise SystemExit("видеокарта занята слишком долго")
            time.sleep(2)
    try:
        yield
    finally:
        LOCK.unlink(missing_ok=True)
