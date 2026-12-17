"""M1 v2: трудные негативы огня/дыма из обычного видеонаблюдения (кадры без огня = фон для YOLO).

    python scripts/mine_fire_negatives.py            # -> data/splits/fire_rwf_{mine,measure}_v2.txt + кадры

Модель v1 обучена только на D-Fire (улица, лес) и на обычных камерах в помещении ложнит
(красные надписи, кожа, оранжевая одежда -> «огонь»; серые сцены, засветка -> «дым»).
Берём RWF-2000 без драк из dev задачи fight (test драки НЕ трогаем) и делим по ИСТОЧНИКУ ролика
(клипы abc_0, abc_1, abc_2 — один источник), чтобы один источник не был и в обучении, и в замере:
  mine    — кадры идут в обучение огня как фон (85% train / 15% val по источникам);
  measure — остаются для честного замера ложных в час (eval_events.py --videos ...measure_v2.txt).

Кадры пишутся в data/processed/fire/v2/rwf_neg/images (меток нет = фон).
Лицензия RWF-2000: только исследования, без распространения — веса, обученные на этих кадрах,
не публикуем (см. reports/eval/FIRE_V2.md).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.eval.datasets import read_manifest  # noqa: E402

SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "data" / "processed" / "fire" / "v2" / "rwf_neg"


def source_of(file: str) -> str:
    return Path(file).stem.rsplit("_", 1)[0]          # 3CQi0ZCCHvc_2 -> 3CQi0ZCCHvc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", type=float, default=0.5, help="доля источников в обучение")
    ap.add_argument("--val", type=float, default=0.15, help="доля mine-источников в val")
    ap.add_argument("--frames", type=int, default=5, help="кадров с ролика")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [r for r in read_manifest(ROOT / "data" / "manifest.csv")
            if r.source == "rwf2000" and r.task == "fight" and r.split == "dev" and r.label == "negative"]
    sources = sorted({source_of(r.file) for r in rows})
    rng = random.Random(args.seed)
    rng.shuffle(sources)
    n_mine = round(len(sources) * args.mine)
    mine_src = sources[:n_mine]
    val_src = set(mine_src[: round(len(mine_src) * args.val)])
    mine_src = set(mine_src)

    mine = sorted(r.video_id for r in rows if source_of(r.file) in mine_src)
    measure = sorted(r.video_id for r in rows if source_of(r.file) not in mine_src)
    assert not {source_of(r.file) for r in rows if r.video_id in set(mine)} & \
        {source_of(r.file) for r in rows if r.video_id in set(measure)}, "источник и в mine, и в measure"
    for name, ids in (("mine", mine), ("measure", measure)):
        p = SPLITS / f"fire_rwf_{name}_v2.txt"
        if not p.exists():
            p.write_text("\n".join(ids) + "\n", encoding="utf-8")
    mine_set = set((SPLITS / "fire_rwf_mine_v2.txt").read_text(encoding="utf-8").split())

    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    lists = {"train": [], "val": []}
    for r in rows:
        if r.video_id not in mine_set:
            continue
        cap = cv2.VideoCapture(str(ROOT / r.file))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for k in range(args.frames):
            idx = int((k + 0.5) * n / args.frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            out = img_dir / f"{r.video_id}_{k}.jpg"
            if not out.exists():
                cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            lists["val" if source_of(r.file) in val_src else "train"].append(str(out.resolve()))
        cap.release()
    for split, paths in lists.items():
        (OUT / f"{split}.txt").write_text("\n".join(sorted(paths)) + "\n", encoding="utf-8")
    print(f"источников {len(sources)}: mine {len(mine_src)} ({len(mine)} роликов), "
          f"measure {len(sources) - len(mine_src)} ({len(measure)} роликов)")
    print(f"кадров фона: train {len(lists['train'])}, val {len(lists['val'])}")


if __name__ == "__main__":
    main()
