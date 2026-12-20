"""Обучение отдельного детектора предметов (людей ищет yolo26n, его не трогаем).

    python training/objects/train.py --base yolo26s --data v1 --imgsz 960 --epochs 25 --name obj_s_v1
    python training/objects/train.py --resume obj_s_v1

Старт с весов COCO. Выход: runs/objects/<name>/weights/best.pt. Видеокарта — через общую очередь (gpu.py).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from gpu import gpu  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="yolo26s")
    ap.add_argument("--data", default="v1")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="obj_s_v1")
    ap.add_argument("--resume", metavar="NAME")
    ap.add_argument("--eta", default="несколько часов")
    a = ap.parse_args()
    with gpu(f"обучение детектора предметов {a.resume or a.name}", a.eta, wait_s=24 * 3600):
        from ultralytics import YOLO                          # после очереди: пока ждём, память не занимаем
        if a.resume:
            YOLO(str(ROOT / f"runs/objects/{a.resume}/weights/last.pt")).train(resume=True)
        else:
            YOLO(str(ROOT / f"weights/{a.base}.pt")).train(
                data=str(ROOT / f"data/processed/objects/{a.data}.yaml"), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
                patience=8, seed=0, workers=2, cache=False, close_mosaic=5, scale=0.6, degrees=5,
                project=str(ROOT / "runs/objects"), name=a.name, exist_ok=False, plots=False)
