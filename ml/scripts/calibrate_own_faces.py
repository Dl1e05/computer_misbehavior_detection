"""Порог сходства лиц на СВОИХ людях (M6) — для BE: IDENT_MATCH_THRESHOLD.

    python scripts/enroll_faces.py                  # База: фото людей с согласием
    python scripts/identify_video.py --probe        # ролики с ними (камера, а не фото) -> probes.json
    python scripts/calibrate_own_faces.py           # -> порог и отчёт reports/faces/own_calibration.json

Свои запросы — лица из роликов; роликов нет — «по одному фото против остальных» (оптимистично: фото чище камеры).
Посторонние — люди из роликов, которых нет в Базе, и лица LFW (5,7 тыс. человек, если скачан): на нескольких
добровольцах долю 0,1% не измерить. Порог — самый низкий, при котором посторонним дают имя не чаще --max-false
на один поиск и никому из своих не дали чужое имя. В отчёт попадают только числа, без имён и векторов.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.face.calibration import as_dicts, leave_one_out, pick, score_table, sweep, upper_bound  # noqa: E402
from vision.face.gallery import BE_MARGIN, BE_THRESHOLD, Gallery  # noqa: E402


def lfw_strangers(version: str) -> np.ndarray:
    """По одному лицу на человека LFW из кэша calibrate_faces.py; нет кэша или версия другая — пусто."""
    cache = ROOT / f"data/raw/lfw/lfw_home/lfw_{version}.npz"
    if not cache.exists():
        return np.zeros((0, 512), np.float32)
    emb = np.load(cache, allow_pickle=True)["emb"].item()      # свой файл, создан calibrate_faces.py
    first: dict[str, np.ndarray] = {}
    for f in sorted(emb):
        first.setdefault(f.split("/")[0], emb[f])
    return np.stack(list(first.values()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gallery", type=Path, default=ROOT / "data/faces/enrolled.json")
    p.add_argument("--probes", type=Path, default=ROOT / "data/faces/results/probes.json")
    p.add_argument("--out", type=Path, default=ROOT / "reports/faces/own_calibration.json")
    p.add_argument("--max-false", type=float, default=0.001, help="доля поисков, где постороннему дают имя")
    p.add_argument("--margin", type=float, default=BE_MARGIN, help="как в BE: IDENT_MARGIN")
    p.add_argument("--no-lfw", action="store_true")
    args = p.parse_args()
    if not args.gallery.exists():
        p.error(f"нет {args.gallery}: сначала python scripts/enroll_faces.py")
    g = Gallery.load(args.gallery)
    if len(g) < 2:
        p.error("в Базе меньше двух людей — порог подбирать не на чем")

    probes = json.loads(args.probes.read_text(encoding="utf-8"))["records"] if args.probes.exists() else []
    probes = [r for r in probes if r["who"]]
    faces = [r for r in probes if r["embedding"]]
    if any(r["version"] != g.model_version for r in faces):
        p.error("probes.json посчитан другой моделью лиц — повтори identify_video.py --probe")
    own = [r for r in faces if r["who"] in g.people]
    other = [r for r in faces if r["who"] not in g.people]

    if own:
        source = "ролики"
        own_who, own_s = [r["who"] for r in own], score_table(g, [r["embedding"] for r in own])
    else:
        source = "фото (роликов нет — оценка оптимистичная)"
        own_who, own_s = leave_one_out(g)
    if not len(own_s):
        p.error("нет запросов: нужны ролики в data/faces/probe или по 2+ фото на человека")
    lfw = np.zeros((0, 512)) if args.no_lfw else lfw_strangers(g.model_version)
    strangers = [score_table(g, x) for x in ([r["embedding"] for r in other], lfw) if len(x)]
    stranger_s = np.concatenate(strangers) if strangers else np.zeros((0, len(g)))

    rows = sweep(g.people, own_who, own_s, stranger_s, args.margin)
    best = pick(rows, args.max_false) if len(stranger_s) else None
    now = min(rows, key=lambda r: abs(r.threshold - BE_THRESHOLD))

    print(f"База: {len(g)} чел. Запросы своих: {len(own_s)} ({source}); посторонних: {len(other)} из роликов + {len(lfw)} LFW")
    if probes:
        print(f"лицо нашлось у {len(faces)} из {len(probes)} участников роликов")
    print("\nпорог  узнан  чужое имя  неоднозначно  нет совпадений | постороннему дали имя")
    for r in rows:
        if round(r.threshold * 100) % 5 == 0 or r == best:
            mark = " <- выбран" if r == best else (" <- сейчас в BE" if r == now else "")
            print(f"{r.threshold:.2f}  {r.correct:6.1%} {r.wrong:9.1%} {r.ambiguous:12.1%} {r.no_match:14.1%}  |"
                  f" {r.false_candidate:8.2%}{mark}")
    if best is None:
        print("\nпорог не выбран: " + ("нет посторонних (скачай LFW или добавь ролики людей не из Базы)"
                                       if not len(stranger_s) else "условия не выполнены ни при каком пороге"))
    else:
        worst = upper_bound(round(best.false_candidate * best.strangers), best.strangers)
        miss = upper_bound(round((1 - best.correct) * best.own), best.own)
        print(f"\nпорог {best.threshold:.2f}: своих узнаём {best.correct:.1%} (не узнаём — до {miss:.0%}, 95%); "
              f"посторонним имя — до {worst:.2%} поисков")
        print(f"для BE: IDENT_MATCH_THRESHOLD={best.threshold:.2f}, IDENT_MARGIN={args.margin:g} (сейчас {BE_THRESHOLD}, {BE_MARGIN})")
        if best.own < 30:
            print("! запросов своих меньше 30 — это проверка, а не приёмка: нужны ещё ролики")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "date": date.today().isoformat(), "embedding_model_version": g.model_version, "people_in_db": len(g),
        "own_queries": source, "participants": len(probes), "participants_with_face": len(faces),
        "strangers_from_video": len(other), "strangers_lfw": len(lfw), "margin": args.margin,
        "max_false_per_search": args.max_false, "threshold": best.threshold if best else None,
        "table": as_dicts(rows)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
