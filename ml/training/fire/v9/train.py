"""v9: обучение второй ступени на вырезках v8 + v9. Код и настройки — v8/train_cls.py, как у c2 (засветка, EMA).

    python training/fire/v9/train.py --name v9c1 --exposure --ema 0.999     # -> runs/fire/v8/v9c1/best.pt
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v8"))
import train_cls as T  # noqa: E402

V8, V9 = T.CROPS, T.ROOT / "data/processed/fire/v9/crops"
NEED = {"flame", "ifs", "lfw", "bus", "airtlab", "scf", "youtube", "le2i", "gmdcsa24", "hare", "ucf"}


class Both:
    def glob(self, pat):
        return [*V8.glob(pat), *V9.glob(pat)]


if __name__ == "__main__":
    miss = NEED - {p.stem for p in V9.glob("*.npz")}
    if miss:
        sys.exit(f"не собраны источники: {sorted(miss)}")
    T.CROPS = Both()
    T.main()
