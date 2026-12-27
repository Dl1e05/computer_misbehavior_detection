"""Прогресс DET_SWAP: python training/common/det_swap_progress.py  (только считает готовые файлы, ничего не меняет)"""
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8")
for model, task, name, total in (("yolo26n", "fall", "падение", 1655), ("yolo26s", "fall", "падение", 1655),
                                 ("yolo26n", "fight", "драка", 230), ("yolo26s", "fight", "драка", 230)):
    files = list((ROOT / "data/processed/det_swap" / model / task).rglob("*.npz"))
    n = len(files)
    log = ROOT / f"runs/det_swap/{model}_{task}.log"
    left = re.findall(r"осталось ~(\d+) мин", log.read_text(encoding="utf-8", errors="ignore")) if log.exists() else []
    note = "готово" if n >= total else "ещё не начато" if not n else f"этому этапу осталось ~{left[-1]} мин" if left else "идёт"
    if 0 < n < total:
        note += f"; последний ролик записан {(time.time() - max(f.stat().st_mtime for f in files)) / 60:.0f} мин назад"
    print(f"{name:8}{model}  [{'#' * (20 * n // total):20}] {100 * n // total:3}%  {n}/{total}  {note}")
gpu = ROOT / "data/GPU_BUSY.txt"
print("\nвидеокарта:", gpu.read_text(encoding="utf-8").replace("\n", "; ") if gpu.exists() else "свободна")
