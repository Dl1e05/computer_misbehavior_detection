"""По одному кадру из обычных записей с камер (RWF «без драк», UCF-Crime Normal) — кандидаты в dev для ноутбуков,
мониторов, клавиатур, телефонов: в MEVA их рамок нет. Один кадр на источник (у RWF источник — до «_» в имени).

    python training/objects/cctv_frames.py      # -> data/processed/objects/cctv/*.jpg   (только исследование, не публиковать)
"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/objects/cctv"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    src = {}
    for p in sorted((ROOT / "data/raw/rwf2000").rglob("*NonFight*/*.avi")):
        src.setdefault("rwf_" + p.stem.rsplit("_", 1)[0], p)
    for p in sorted((ROOT / "data/raw/ucf_crime").rglob("Normal*.mp4")):
        src.setdefault("ucf_" + p.stem, p)
    n = 0
    for name, p in src.items():
        dst = OUT / f"{name}.jpg"
        if not dst.exists():
            cap = cv2.VideoCapture(str(p))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 0.5))
            ok, im = cap.read()
            if not ok:
                continue
            cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    print(f"кадров {n} из {len(src)} источников")


if __name__ == "__main__":
    main()
