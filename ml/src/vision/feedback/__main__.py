"""Обучение на решениях оператора — посмотреть и управлять. Узел в это время может работать.

    python -m vision.feedback status                    # сколько решений, что умеет новая версия, чего не хватает
    python -m vision.feedback train fall                # обучить сейчас (узел делает это сам)
    python -m vision.feedback approve fall              # включить версию из тени — только если все проверки пройдены
    python -m vision.feedback off fall                  # выключить слой: тревоги как без него
    python -m vision.feedback use fall u002             # вернуть в тень старую версию
    python -m vision.feedback label <event_id> real     # решение вручную: real | false
    python -m vision.feedback dataset                   # ролики с ответами -> dataset.csv для дообучения самой модели

Запускать из ml/ с PYTHONPATH=src; в контейнере: docker compose exec -e PYTHONPATH=src ml python -m vision.feedback status
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

from vision.feedback.clips import build_dataset
from vision.feedback.labels import Decision
from vision.feedback.learner import checks
from vision.feedback.service import retrain, shadow_stats
from vision.feedback.store import Store
from vision.feedback.versions import Versions

ROOT = Path(__file__).resolve().parents[3]
TITLES = {"fall": "Падение", "fight": "Драка", "fire": "Огонь", "zone_intrusion": "Вход в зону"}


def report(store: Store, versions: Versions, cfg: dict) -> str:
    by = defaultdict(list)
    for r in store.rows():
        by[r["incident_type"]].append(r)
    out = [] if by else ["Тревог ещё нет."]
    for kind, rows in sorted(by.items()):
        done = [r for r in rows if r["real"] is not None]
        good = sum(r["real"] for r in done)
        out.append(f"\n{TITLES.get(kind, kind)}: отправлено {sum(r['sent'] for r in rows)}, решений {len(done)} — "
                   f"подтверждено {good}, ложных {len(done) - good}; придержано слоем {sum(not r['sent'] for r in rows)}")
        cams = defaultdict(lambda: [0, 0])
        for r in done:
            cams[r["camera_id"]][r["real"]] += 1
        out += [f"  {c}: ложных {f}, подтверждено {g}" for c, (f, g) in sorted(cams.items(), key=lambda i: -i[1][0])]
        if kind not in cfg.get("learn", []):
            continue
        out.append(f"  работает: {versions.name(kind, 'on') or 'слой выключен'}")
        h = versions.head(kind, "shadow")
        if h is None:
            out.append("  в тени: нет")
            continue
        sh = shadow_stats(rows, h.version)
        out.append(f"  в тени: {h.version}; из {sh['false']} новых ложных придержал бы {sh['false_held']}")
        out += [f"    [{'да' if ok else 'НЕТ'}] {text}" for ok, text in checks(h.meta, sh, cfg.get("limits"))]
    return "\n".join(out)


def dataset_report(path: Path, count) -> str:
    waiting = count.pop("без ответа", 0)
    out = [f"{TITLES.get(k, k)}: {'настоящих' if label == 'positive' else 'ложных'} {n} "
           f"({'обучение' if split == 'dev' else 'проверка'})" for (k, label, split), n in sorted(count.items())]
    return "\n".join((out or ["Роликов с ответом оператора ещё нет."]) + [f"ждут ответа: {waiting}", f"список: {path}"])


def main(argv=None, root: Path = ROOT) -> int:
    p = argparse.ArgumentParser(description="Обучение на решениях оператора")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("dataset")
    for name in ("train", "approve", "off", "use"):
        s = sub.add_parser(name)
        s.add_argument("type")
        if name == "use":
            s.add_argument("version")
    s = sub.add_parser("label")
    s.add_argument("event_id")
    s.add_argument("answer", choices=["real", "false"])
    a = p.parse_args(argv)
    cfg = yaml.safe_load((root / "configs/app.yaml").read_text(encoding="utf-8"))["feedback"]
    folder = root / cfg["storage"]
    store, versions = Store(folder / "feedback.sqlite"), Versions(folder)
    versions.refresh()
    try:
        if a.cmd == "status":
            print(report(store, versions, cfg))
        elif a.cmd == "dataset":
            print(dataset_report(*build_dataset(folder / "clips", store.rows(), root)))
        elif a.cmd == "label":
            n = store.label([Decision(a.answer == "real", a.event_id, source="вручную")], time.time())
            print("записано" if n else "нет такой отправленной тревоги без решения")
            return int(not n)
        elif a.type not in cfg["learn"]:
            print(f"слой есть только для: {', '.join(cfg['learn'])}")
            return 1
        elif a.cmd == "train":
            print(*retrain(store, versions, a.type, root / cfg["reference"]))
        elif a.cmd == "off":
            versions.set(a.type, "выключена человеком", who="человек", on=None)
        elif a.cmd == "use":
            if versions.load(a.type, a.version) is None:
                return 1
            versions.set(a.type, "возвращена в тень", who="человек", shadow=a.version)
        else:
            h = versions.head(a.type, "shadow")
            if h is None:
                print("в тени нет версии")
                return 1
            bad = [t for ok, t in checks(h.meta, shadow_stats(store.rows(a.type), h.version), cfg.get("limits")) if not ok]
            if bad:
                print("включать рано:", *bad, sep="\n  ")
                return 1
            versions.set(a.type, "включена человеком", who="человек", on=h.version, shadow=None)
            print(f"{h.version} включена; узел подхватит за {cfg['poll_s']} с")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
