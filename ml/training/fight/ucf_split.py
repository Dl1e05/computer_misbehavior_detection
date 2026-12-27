"""Драка V9: деление UCF-Crime на fight_test_v5 и train по правилу FIGHT_V9.md («Правило отбора fight_test_v5»).

Входы: data/annotations/ucf_scenes.csv (сцена и камера по листам кадров), data/annotations/ucf_fight_status.csv (статус
разметки), runs/fight/v9/ucf_leaks.csv (повторы с UBI/RWF/SCF и группы похожих роликов UCF — ucf_windows.py --leaks).

    python training/fight/ucf_split.py            # показать деление
    python training/fight/ucf_split.py --write    # data/splits/fight_test_v5.txt, fight_ucf_train.txt (test — один раз)
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

ML = Path(__file__).resolve().parents[2]
SAME_COS, MAX_HASH = 0.72, 3


def read(path: Path) -> dict[str, dict]:
    return {r["video_id"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}


def split() -> tuple[list[str], list[str], list[str], dict]:
    scenes = read(ML / "data/annotations/ucf_scenes.csv")
    status = read(ML / "data/annotations/ucf_fight_status.csv")
    leaks = read(ML / "runs/fight/v9/ucf_leaks.csv")
    why = {}

    def leaked(v):
        r = leaks.get(v)
        return r is None or float(r["best_cos"]) >= SAME_COS or int(r["hash_frames"]) >= MAX_HASH

    def usable(v):
        sc = scenes.get(v)
        if sc is None:
            return "нет метки сцены"
        if sc["scene"] != "indoor":
            return f"сцена {sc['scene']}"
        if sc["camera"] != "fixed":
            return f"камера {sc['camera']}"
        if leaks.get(v) is None:
            return "нет признаков (проверка повторов)"
        if leaked(v):
            return f"повтор: {leaks[v]['best_ref']} cos {leaks[v]['best_cos']}, кадров {leaks[v]['hash_frames']}"
        return ""

    fights = sorted(v for v, r in leaks.items() if r["cls"] in ("Fighting", "Assault"))
    normals = sorted(v for v, r in leaks.items() if r["cls"] == "Testing_Normal_Videos_Anomaly")
    groups = defaultdict(list)
    for v in fights:
        groups[leaks[v]["ucf_group"]].append(v)
    good = {}
    for v in fights:
        w = usable(v) or (f"разметка {status[v]['status']}" if v in status and status[v]["status"] != "done"
                          else "" if v in status else "не размечен")
        why[v] = w
        good[v] = not w
    gids = sorted(g for g, vs in groups.items() if any(good[v] for v in vs))
    random.Random(0).shuffle(gids)
    test_g = set(gids[: (len(gids) + 1) // 2])
    test = sorted(v for g in test_g for v in groups[g] if good[v])
    train = sorted(v for g, vs in groups.items() if g not in test_g for v in vs
                   if v in status and status[v]["status"] == "done" and not leaked(v))
    norm_test = []
    for v in normals:
        w = usable(v)
        why[v] = w
        if not w:
            norm_test.append(v)
    return test, train, norm_test, why


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    test, train, norm, why = split()
    print(f"test v5: драки {len(test)}, обычные {len(norm)}; train UCF: {len(train)}")
    print("test:", " ".join(test))
    print("train:", " ".join(train))
    bad = defaultdict(int)
    for w in why.values():
        if w:
            bad[w.split(":")[0]] += 1
    print("не взяты:", dict(bad))
    if a.write:
        out = ML / "data" / "splits" / "fight_test_v5.txt"
        if out.exists():
            sys.exit(f"{out} уже есть — test замораживается один раз")
        out.write_text("\n".join(test + norm) + "\n", encoding="utf-8")
        (ML / "data" / "splits" / "fight_ucf_train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
        print(f"-> {out}")
    # списки для trace_m3.py --files @...: id=путь
    files = {"ucf-" + f.stem.lower().replace("_x264", ""): f
             for f in (ML / "data/raw/ucf_crime/UCF_Crimes/Videos").glob("*/*.mp4")}
    for name, ids in (("ucf_train", train), ("ucf_test", test + norm)):
        (ML / "runs/fight/v9" / f"{name}_files.txt").write_text(
            "\n".join(f"{v}={files[v].relative_to(ML).as_posix()}" for v in ids) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
