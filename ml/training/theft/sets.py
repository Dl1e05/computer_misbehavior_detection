"""R1: списки роликов для кражи и вандализма (протокол — reports/eval/THEFT_R1.md).

Ролик = dict(id, path, source, cls, role, intervals): role ∈ train / val / test / meva_mine / meva_dev / meva_theft;
cls — класс UCF (Stealing, Shoplifting, Vandalism, Normal) или meva; intervals — [(start_s, end_s)] (есть только
у UCF test и MEVA theft; у train/val метка только на ролик).
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UCF = ROOT / "data" / "raw" / "ucf_crime"
UCF_VIDEOS = UCF / "UCF_Crimes" / "Videos"
SPLITS = UCF / "UCF_Crimes" / "Anomaly_Detection_splits"
UCF_FPS = 30.0                           # кадры во временной разметке UCF — при 30 к/с
TASKS = {"theft": ("Stealing", "Shoplifting"), "vandalism": ("Vandalism",)}
UCF_CLASSES = ("Stealing", "Shoplifting", "Vandalism")
VAL_SHARE = 0.2


def ucf_intervals() -> dict[str, list[tuple[float, float]]]:
    out = {}
    for line in (UCF / "Temporal_Anomaly_Annotation.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 6:
            continue
        iv = [(int(p[i]) / UCF_FPS, int(p[i + 1]) / UCF_FPS) for i in (2, 4) if int(p[i]) >= 0]
        out[Path(p[0]).stem] = iv
    return out


def ucf() -> list[dict]:
    """Ролики UCF, которые скачаны: train (минус val), val (20% train каждого класса, seed 0), test."""
    ivs = ucf_intervals()
    rows = []
    for role, fname in (("train", "Anomaly_Train.txt"), ("test", "Anomaly_Test.txt")):
        for line in (SPLITS / fname).read_text(encoding="utf-8").split():
            folder, name = line.split("/")
            cls = "Normal" if "Normal" in folder else folder
            if cls not in UCF_CLASSES + ("Normal",):
                continue
            path = UCF_VIDEOS / folder / name
            rows.append({"id": Path(name).stem, "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                         "source": "ucf", "cls": cls, "role": role,
                         "intervals": ivs.get(Path(name).stem, []) if role == "test" else []})
    # val выбирается по ПОЛНОМУ списку сплита (не зависит от того, что скачано), потом — только скачанные
    by_cls = defaultdict(list)
    for r in rows:
        if r["role"] == "train":
            by_cls[r["cls"]].append(r)
    for cls in sorted(by_cls):
        items = sorted(by_cls[cls], key=lambda r: r["id"])
        # свой seed на класс: с seed 0 выбор совпал бы с выборкой загрузки обычных (fetch_ucf_crime.py, seed 0)
        for r in random.Random(f"r1-val-{cls}").sample(items, round(len(items) * VAL_SHARE)):
            r["role"] = "val"
    return [r for r in rows if (ROOT / r["path"]).exists()]        # train-обычных скачано 200 из 800


def meva() -> list[dict]:
    rows = []
    with (ROOT / "data" / "raw" / "meva" / "selection.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["role"] in ("mine", "dev") and (ROOT / r["file"]).exists():
                rows.append({"id": r["name"], "path": r["file"], "source": "meva", "cls": "meva",
                             "role": f"meva_{r['role']}", "intervals": []})
    ann = ROOT / "data" / "annotations" / "meva_theft.csv"
    if ann.exists():
        theft = defaultdict(list)
        with ann.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                theft[r["video"]].append(r)
        for path, acts in sorted(theft.items()):
            rows.append({"id": Path(path).stem, "path": path, "source": "meva", "cls": "meva", "role": "meva_theft",
                         "intervals": [(float(a["start_s"]), float(a["end_s"])) for a in acts
                                       if a["type"] == "person_steals_object"]})
    return rows


MEVA = ROOT / "data" / "raw" / "meva"
MEVA_TEST_CAMS = {"G421", "G423", "G341", "G436"}       # камеры test огня/драк: в обучение и подбор краж — нельзя


def meva_other_tasks() -> dict[str, str]:
    """Имя ролика MEVA -> как он занят задачами огня/драк: test (нельзя трогать), dev (подбирались пороги), train."""
    out = {}
    for fname, use in (("selection_mine2.csv", None), ("selection.csv", None), ("selection_fight_test.csv", "test")):
        p = MEVA / fname
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                u = use or {"test": "test", "dev": "dev"}.get(r["role"], "train")
                if out.get(r["name"]) != "test":            # test важнее всего
                    out[r["name"]] = u
    return out


def meva_overlap(vids: list[dict]) -> list[dict]:
    """Пересечение роликов MEVA R1 со списками огня/драк. bad=1 — ролик идёт в обучение/подбор R1, но занят test
    огня/драк или снят камерой test."""
    used = meva_other_tasks()
    rows = []
    for v in vids:
        if v["source"] != "meva":
            continue
        cam = v["id"].rsplit(".", 1)[-1]
        other = used.get(v["id"], "")
        fits = v["role"] in ("meva_mine",)                  # обучение / подбор R1
        rows.append({"id": v["id"], "role": v["role"], "cam": cam, "other": other or "-",
                     "bad": int(fits and (other == "test" or cam in MEVA_TEST_CAMS))})
    return rows


def all_videos() -> list[dict]:
    return ucf() + meva()


def positive(v: dict, task: str) -> bool | None:
    """Метка ролика для головы task: True / False; None — ролик в эту голову не идёт (другой класс UCF)."""
    if v["cls"] in TASKS[task]:
        return True
    if v["cls"] in ("Normal", "meva"):
        return False
    return None


if __name__ == "__main__":
    vids = all_videos()
    cnt = defaultdict(int)
    for v in vids:
        cnt[(v["role"], v["cls"])] += 1
    for k in sorted(cnt):
        print(f"{k[0]:11s} {k[1]:12s} {cnt[k]}")
