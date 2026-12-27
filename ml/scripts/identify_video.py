"""Опознание на видео БЕЗ BE: полный путь узла (трек -> событие -> лицо участника) + поиск в локальной базе.

    python scripts/identify_video.py --video ролик.mp4                 # кто в кадре, по data/faces/enrolled.json
    python scripts/identify_video.py --video ролик.mp4 --rules backend # только участники драк и падений, как в работе
    python scripts/identify_video.py --probe                           # все ролики data/faces/probe/<person_id>/*

Это проверка на своих роликах с людьми, давшими согласие. В работе узел никого не сравнивает: вектор
участника уходит в BE, ищет BE (ТЗ 9.1). Правила решения здесь те же, что в BE (vision/face/gallery.py).

По умолчанию событие — «вход в зону» с зоной на весь кадр: лицо считается у каждого, кто вошёл в кадр.
--probe: в ролике один человек, его person_id — имя папки; нужен в consents.csv. Есть в Базе (enrolled.json) —
проверяем, узнан ли; нет в Базе — «посторонний», на него имени быть не должно. Векторы складываются в
data/faces/results/probes.json — по ним scripts/calibrate_own_faces.py подбирает порог. Не в git.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.analytics.zones import Zone, new_geometry_id  # noqa: E402
from vision.face.consents import load_consents  # noqa: E402
from vision.face.gallery import BE_MARGIN, BE_THRESHOLD, CANDIDATE, Gallery  # noqa: E402
from vision.runtime.bus import FrameBus  # noqa: E402
from vision.runtime.pipeline import Pipeline  # noqa: E402


class NoSnapshots:
    """Снимки лиц при проверке на диск не пишем."""

    def put(self, key: str, data: bytes) -> str:
        return key

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
CAM = "identify"


def load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8")) or {}


def faces_of(video: Path, app: dict, rules: dict, zones: dict, fps: float,
             shared: Pipeline | None) -> tuple[list[dict], Pipeline]:
    """Участники событий ролика: [{incident, track_id, time_s, quality, embedding | reason}]."""
    events, out, start = {}, [], []

    def on_event(e):
        events[str(e.event_id)] = e

    def on_participant(p, reason=None):
        e = events[str(p.event_id)]
        out.append({"incident": e.incident_type, "track_id": p.track_id,
                    "time_s": round((e.occurred_at - start[0]).total_seconds(), 1) if start else None,
                    "quality": p.quality_score, "reason": reason, "version": p.embedding_model_version,
                    "embedding": list(p.embedding) if p.embedding else None})

    cam = {"id": CAM, "source": str(video.resolve()), "process_fps": fps, "rules": rules}
    pipe = Pipeline(app, [cam], zones, ROOT, fast=True, mqtt=False, on_event=on_event,
                    on_participant=on_participant, shared=shared)
    for collector in pipe.collectors.values():
        collector.storage = NoSnapshots()
    bus = FrameBus(pipe.sources, drop_old=False).start()   # без пропусков кадров
    try:
        while not bus.done:
            batch = bus.next_batch(timeout=1.0)
            if batch and not start:
                start.append(batch[0].ts)
            pipe.process(batch)
    finally:
        bus.stop()
        pipe.close()                                   # дособрать лица, для которых ролик кончился раньше
    return out, pipe


def one_per_track(found: list[dict]) -> list[dict]:
    """Событие зоны перечисляет всех, кто внутри, поэтому трек повторяется: оставляем его лучшее лицо."""
    best: dict[int, dict] = {}
    for r in found:
        old = best.get(r["track_id"])
        if old is None or (r["quality"] or 0) > (old["quality"] or 0):
            best[r["track_id"]] = r
    return list(best.values())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--video", type=Path, nargs="+")
    what.add_argument("--probe", type=Path, nargs="?", const=ROOT / "data/faces/probe", help="папка <person_id>/<ролики>")
    p.add_argument("--gallery", type=Path, default=ROOT / "data/faces/enrolled.json")
    p.add_argument("--consents", type=Path, default=ROOT / "data/faces/consents.csv")
    p.add_argument("--out", type=Path, default=ROOT / "data/faces/results/probes.json")
    p.add_argument("--rules", choices=["zone", "backend"], default="zone")
    p.add_argument("--threshold", type=float, default=BE_THRESHOLD, help="порог сходства (в BE — IDENT_MATCH_THRESHOLD)")
    p.add_argument("--margin", type=float, default=BE_MARGIN)
    p.add_argument("--fps", type=float, default=8)
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    if not args.gallery.exists():
        p.error(f"нет {args.gallery}: сначала python scripts/enroll_faces.py")
    gallery = Gallery.load(args.gallery)
    if args.video:
        jobs = [(None, v) for v in args.video]
    else:
        jobs = sorted((f.parent.name, f) for f in args.probe.glob("*/*") if f.suffix.lower() in VIDEO_EXT)
        consents = load_consents(args.consents)
        for who in sorted({w for w, _ in jobs}):
            problem = "нет строки в consents.csv" if who not in consents else consents[who].problem()
            if problem:
                print(f"пропущен {who}: {problem}")
                jobs = [j for j in jobs if j[0] != who]
    missing = [str(v) for _, v in jobs if not v.is_file()]
    if missing or not jobs:
        p.error(f"нет файлов {missing}" if missing else f"в {args.probe} нет роликов <person_id>/<ролик> с согласием")

    app = load_yaml("app.yaml")
    if args.rules == "backend":
        rules, zones = load_yaml("cameras.yaml")["backend_rules"], {}
    else:
        zone = Zone(new_geometry_id(CAM, "весь кадр"), CAM, [(0, 0), (1, 0), (1, 1), (0, 1)])
        rules, zones = {"zone_intrusion": {}}, {zone.zone_id: zone}

    print(f"База: {len(gallery)} чел., порог {args.threshold}, отрыв {args.margin}\n")
    records, total, shared = [], Counter(), None
    for who, video in jobs:
        found, shared = faces_of(video, app, rules, zones, args.fps, shared)
        if args.rules == "zone":
            found = one_per_track(found)
        known = who in gallery.people
        note = f"  (в ролике {who}, {'есть' if known else 'нет'} в Базе)" if who else ""
        print(video.name + note)
        for r in found:
            records.append({"who": who, "video": video.name, **r})
            head = f"  {r['time_s']:>6} с  {r['incident']:<15} трек {r['track_id']:<5}"
            if r["embedding"] is None:
                total["без лица"] += 1
                print(f"{head} лица нет ({r['reason']})")
                continue
            m = gallery.search(r["embedding"], r["version"], args.threshold, args.margin)
            text = {"candidate_presented": f"кандидат {m.person_id}", "no_match": "совпадений нет",
                    "ambiguous": "неоднозначно"}[m.status]
            mark = ""
            if who:
                right = m.person_id == who if known else m.status != CANDIDATE
                wrong = m.status == CANDIDATE and m.person_id != who
                mark = "верно" if right else ("ЧУЖОЕ ИМЯ" if wrong else "не узнан")
                total[mark] += 1
            print(f"{head} {text}, сходство {m.score:.2f}, качество {r['quality']:.2f}  {mark}")
        if not found:
            total["ролик без событий"] += 1
            print("  событий с участниками нет")
        if who and len({r["track_id"] for r in found}) > 1:
            print("  ! несколько треков: если в ролике был кто-то ещё, убери этот ролик из probe")
    if args.probe:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"records": records}, ensure_ascii=False), encoding="utf-8")
        print(f"\nитог: {dict(total)}\nвекторы -> {args.out}; порог: python scripts/calibrate_own_faces.py")


if __name__ == "__main__":
    main()
