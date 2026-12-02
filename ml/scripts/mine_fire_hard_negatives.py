"""M1 v6: трудные негативы — кадры обычных камер в помещении, где модель-кандидат ошибочно видит огонь/дым.

v5 (v2 + Home Fire) хорошо находит маленький огонь в помещениях, но ложнит на обычном CCTV (15.7/ч огонь,
13.9/ч дым на RWF measure): в Home Fire почти нет комнат без огня. Лечим как в v2 — фоном, но не случайными
кадрами, а теми, на которых модель ошибается (hard negative mining).

Где огня точно нет и что не участвует в оценке огня:
  - RWF-2000 «без драк», список mine (`data/splits/fire_rwf_mine_v2.txt`) — уже идёт в обучение фоном (v2);
    measure (замер ложных в час) НЕ трогаем, источники mine/measure не пересекаются (проверяется);
  - RWF-2000 «драки» из dev задачи fight (огня нет, огонь на них не оценивается), кроме источников measure;
  - URFall, только dev (комнаты, бытовые действия и падения) — RGB-половина кадра (crop из manifest).
    URFall test не трогаем.

    python scripts/mine_fire_hard_negatives.py --weights weights/fire_yolo26n_v5.pt --conf 0.10 --per-video 15
    # v7: ошибки v6 на тех же роликах + MEVA mine (здания учебного городка, CC BY 4.0, scripts/fetch_meva.py)
    python scripts/mine_fire_hard_negatives.py --weights weights/fire_yolo26n_v6.pt --meva --out v7/hardneg

Кадры: 4 в секунду; берём кадр, если модель дала огонь или дым с conf >= --conf; не чаще раза в --gap-s секунд
и не больше --per-video с ролика. Выход: data/processed/fire/v6/hardneg/{images, train.txt, val.txt} (без меток =
фон). val — те же источники RWF, что в val фона v2 (rwf_neg/val.txt), URFall — по группам, seed 0.
Лицензии: RWF-2000 — только исследования; URFall — CC BY-NC-SA 4.0. Веса не публикуем.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.eval.datasets import read_manifest  # noqa: E402

SPLITS = ROOT / "data" / "splits"
FIRE = ROOT / "data" / "processed" / "fire"
MEVA = ROOT / "data" / "raw" / "meva"
RWF_NEG = ROOT / "data" / "processed" / "fire" / "v2" / "rwf_neg"


def source_of(file: str) -> str:
    return Path(file).stem.rsplit("_", 1)[0]


def crop(frame, box: str):
    if not box:
        return frame
    x0, y0, x1, y1 = map(float, box.split(","))
    h, w = frame.shape[:2]
    return frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="модель-кандидат, чьи ошибки ищем")
    ap.add_argument("--conf", type=float, default=0.10, help="ниже порога правила (0.25): берём и почти-ошибки")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--gap-s", type=float, default=0.5)
    ap.add_argument("--per-video", type=int, default=15)
    ap.add_argument("--val", type=float, default=0.15, help="доля групп URFall в val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--meva", action="store_true", help="ещё ролики MEVA роли mine (selection.csv)")
    ap.add_argument("--meva-gap-s", type=float, default=3.0, help="ролики по 5 мин: кадры реже, меньше почти-копий")
    ap.add_argument("--out", default="v6/hardneg", help="папка внутри data/processed/fire")
    args = ap.parse_args()
    OUT = FIRE / args.out

    from ultralytics import YOLO

    rows = read_manifest(ROOT / "data" / "manifest.csv")
    mine = set((SPLITS / "fire_rwf_mine_v2.txt").read_text(encoding="utf-8").split())
    measure = set((SPLITS / "fire_rwf_measure_v2.txt").read_text(encoding="utf-8").split())
    rwf = [r for r in rows if r.video_id in mine]
    m_src = {source_of(r.file) for r in rows if r.video_id in measure}
    assert not {source_of(r.file) for r in rwf} & m_src, "источник и в mine, и в measure"
    # val фона v2 — по источникам; берём ту же разбивку, чтобы источник не был и в train, и в val
    val_vids = {Path(p).stem.rsplit("_", 1)[0] for p in (RWF_NEG / "val.txt").read_text(encoding="utf-8").split()}
    val_src = {source_of(r.file) for r in rwf if r.video_id in val_vids}
    # ролики RWF с драками (dev): огня нет, в оценке огня не участвуют; источники measure исключаем
    fights = [r for r in rows if r.source == "rwf2000" and r.split == "dev" and r.label == "positive"
              and source_of(r.file) not in m_src]
    f_src = sorted({source_of(r.file) for r in fights} - {source_of(r.file) for r in rwf})
    random.Random(args.seed).shuffle(f_src)
    val_src |= set(f_src[:round(len(f_src) * args.val)])
    rwf += fights

    urf = [r for r in rows if r.source == "urfall" and r.split == "dev"]
    groups = sorted({r.group_id for r in urf})
    random.Random(args.seed).shuffle(groups)
    urf_val = set(groups[:round(len(groups) * args.val)])

    meva = []                                             # ролики MEVA роли mine (в манифест не входят)
    if args.meva:
        import csv
        from types import SimpleNamespace
        sel = [s for s in csv.DictReader((MEVA / "selection.csv").open(encoding="utf-8")) if s["role"] == "mine"]
        assert not {s["group"] for s in sel} & {r.group_id for r in rows if r.source == "meva"},             "группа MEVA и в mine, и в dev/test"
        sel = [s for s in sel if (ROOT / s["file"]).exists()]
        names = sorted(s["name"] for s in sel)
        random.Random(args.seed).shuffle(names)
        m_val = set(names[:round(len(names) * args.val)])
        meva = [(SimpleNamespace(video_id=f"meva-{s['name'].lower()}", file=s["file"], source="meva", crop=""),
                 "val" if s["name"] in m_val else "train") for s in sel]

    model = YOLO(args.weights)
    if OUT.exists():
        import shutil
        shutil.rmtree(OUT)                                    # прогон с нуля: старые кадры не смешиваем
    (OUT / "images").mkdir(parents=True)
    lists, stat = {"train": [], "val": []}, Counter()
    todo = [(r, "val" if source_of(r.file) in val_src else "train") for r in rwf] + \
           [(r, "val" if r.group_id in urf_val else "train") for r in urf] + meva
    for n, (r, split) in enumerate(todo, 1):
        cap = cv2.VideoCapture(str(ROOT / r.file))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps / args.fps))
        idx, last_t, kept = 0, -1e9, 0
        while kept < args.per_video:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    frame = crop(frame, r.crop)
                    t = idx / fps
                    res = model.predict(frame, conf=args.conf, verbose=False)[0]
                    cls = {int(c) for c in res.boxes.cls.tolist()}
                    gap = args.meva_gap_s if r.source == "meva" else args.gap_s
                    if cls and t - last_t >= gap:
                        out = OUT / "images" / f"{r.video_id}_{idx}.jpg"
                        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        lists[split].append(str(out.resolve()))
                        last_t, kept = t, kept + 1
                        stat[f"{r.source}:{'fire' if 1 in cls else 'smoke'}"] += 1
            idx += 1
        cap.release()
        stat[f"{r.source}:роликов"] += 1
        stat[f"{r.source}:с ошибками"] += kept > 0
        if n % 50 == 0:
            print(f"  {n}/{len(todo)} роликов, кадров {sum(len(v) for v in lists.values())}", flush=True)
    for split, paths in lists.items():
        (OUT / f"{split}.txt").write_text("\n".join(sorted(paths)) + ("\n" if paths else ""), encoding="utf-8")
    (OUT / "SOURCE.txt").write_text(
        f"Трудные негативы для огня/дыма: ошибки {args.weights} (conf >= {args.conf}) на RWF-2000 mine "
        f"(только исследования) и URFall dev (CC BY-NC-SA 4.0)"
        f"{'; MEVA mine (CC BY 4.0, data/raw/meva/selection.csv)' if args.meva else ''}. Метки пустые = фон.\n",
        encoding="utf-8")
    print(dict(stat))
    print(f"кадров: train {len(lists['train'])}, val {len(lists['val'])} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
