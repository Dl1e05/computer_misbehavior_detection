"""Скорость узла с другим детектором людей (reports/eval/PERSON_DET.md): bench_v5.py с подменой весов в памяти.

    python training/common/bench_det.py yolo26s --cams 4 --fast --threads 4 --dur 60   # дальше — ключи bench_v5.py

configs/app.yaml не меняется: веса подставляются только в прочитанную копию.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training" / "fall"), str(ROOT / "src"), str(ROOT / "scripts")]

if __name__ == "__main__":
    model = sys.argv.pop(1)
    import bench_v5 as B

    read = B.load_yaml

    def load_yaml(name):
        cfg = read(name)
        if name == "app.yaml":
            cfg["detector"]["weights"] = f"weights/{model}.pt"
            print("детектор:", cfg["detector"]["weights"], flush=True)
        return cfg

    B.load_yaml = load_yaml
    B.main()
