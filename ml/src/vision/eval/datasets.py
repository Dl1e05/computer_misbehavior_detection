"""Реестр данных для оценки по событиям (шаг 10, D1).

Собирает из data/raw/ строки манифеста (один ролик — одна строка) и разметку событий
(интервалы «инцидент был с start_s по end_s»). Сейчас поддержаны:
- UR Fall: падения (cam0 сбоку, cam1 сверху, покадровая разметка авторов) и ADL — негативы;
- RWF-2000: драка / не драка на уровне клипа (у авторов свой train/val -> наш dev/test);
- D-Fire Videos: VP — на уровне клипа; видимого пламени в них нет, только дым лесного пожара вдали
  (проверено 28.11, reports/eval/FIRE_V1.md) -> инцидент smoke; FP — похожее без огня;
- FURG Fire (CC0): огонь с покадровой разметкой авторов -> интервалы fire; ролики роботов без огня;
- KMU Fire & Smoke (только академические исследования): flame1-5 — пламя весь ролик;
  «smoke or flame like object» — трудные негативы. Длинные CCD-ролики KMU (поджиг не с начала)
  не берём, пока время поджига не размечено вручную.
- FIRESENSE (CC BY 4.0): весь — test огня/дыма v3 (после того как test v1/v2 потрачен).
- MEVA (CC BY 4.0): обычное CCTV в зданиях учебного городка без огня — замер ложных тревог огня/дыма
  (dev) и test; роль и группа камеры — в data/raw/meva/selection.csv (scripts/fetch_meva.py). Ролики
  роли mine в манифест не входят: из них берутся трудные негативы для обучения.
- UBI-Fights: реальные драки с камер и телефонов + обычные записи; интервалы драк размечены нами (04.12,
  FIGHT_UBI.md); роли dev/test — по камерам (scripts/ubi_split.py), test UBI -> fight_test_v3.
Новые источники (постановочные съёмки, ручная разметка) добавляются функцией того же вида.

Пути — относительно папки ml/ (так манифест одинаков на обеих машинах).
"""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2

URFALL_LICENSE = "CC BY-NC-SA 4.0 (только некоммерческое)"
RWF_LICENSE = "RWF-2000: только исследования, без распространения и изменений (условия авторов)"
DFIRE_LICENSE = "D-Fire: см. LICENSE репозитория gaiasd/DFireDataset"
FURG_LICENSE = "FURG Fire Dataset: CC0 1.0"
KMU_LICENSE = "KMU CVPR Lab: только академические исследования (copyright KMU CVPR Lab)"
FIRESENSE_LICENSE = "FIRESENSE (CERTH, Bilkent), Zenodo 836749: CC BY 4.0"
MEVA_LICENSE = "MEVA (Kitware/IARPA DIVA, mevadata.org): CC BY 4.0"
SCF_LICENSE = "Surveillance Camera Fight (Akti et al. 2019, github seymanurakti/fight-detection-surv-dataset): MIT; клипы с YouTube"
LATE_TEST_RATIO = 0.4             # доля test у источников, добавленных после заморозки test_v1


@dataclass
class VideoRow:
    video_id: str
    file: str                     # относительно ml/
    source: str                   # urfall / rwf2000 / dfire / staged / ...
    license: str
    task: str                     # fall / fight / fire / zone_intrusion / ...
    label: str                    # positive (есть инцидент) / negative
    group_id: str                 # всё с одним group_id — в одном split (один человек/дубль/сцена)
    duration_s: float
    fps: float
    split: str = ""               # dev / test (заполняет splits.assign)
    predefined_split: str = ""    # если split задан авторами датасета
    tags: str = ""                # через ';': side, overhead, night, group, occlusion, adl_lying ...
    crop: str = ""                # "x1,y1,x2,y2" в долях, если нужна часть кадра
    sha256: str = ""

    @classmethod
    def columns(cls) -> list[str]:
        return [f.name for f in fields(cls)]


@dataclass
class Interval:
    video_id: str
    type: str                     # incident_type
    start_s: float
    end_s: float
    to_end: bool = False          # интервал длится до конца ролика (на hold_last_s продлевается)
    origin: str = "dataset"       # dataset / manual / journal

    @classmethod
    def columns(cls) -> list[str]:
        return [f.name for f in fields(cls)]


def video_meta(path: Path) -> tuple[float, float]:
    """(длительность, fps) по метаданным файла."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return round(n / fps, 3), round(fps, 3)


def short_id(prefix: str, rel: str) -> str:
    return f"{prefix}-{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:10]}"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while data := fh.read(chunk):
            h.update(data)
    return h.hexdigest()


# ---------------- UR Fall ----------------

def _urfall_labels(csv_path: Path) -> dict[str, list[tuple[int, int]]]:
    seq: dict[str, list[tuple[int, int]]] = defaultdict(list)
    if csv_path.exists():
        for r in csv.reader(csv_path.open()):
            if len(r) >= 3:
                seq[r[0]].append((int(r[1]), int(r[2])))
    return {k: sorted(v) for k, v in seq.items()}


def urfall(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    """Падение = от первого кадра «падает» (0) до конца клипа (дальше человек лежит)."""
    d = root / "urfall"
    if not d.exists():
        return [], []
    falls = _urfall_labels(d / "urfall-cam0-falls.csv")
    adls = _urfall_labels(d / "urfall-cam0-adls.csv")
    rows, ivs = [], []
    for f in sorted(d.glob("*.mp4")):
        name = f.stem                              # fall-01-cam0 / adl-05-cam0
        seq, cam = name.rsplit("-", 1)
        rel = f.relative_to(ml).as_posix()
        dur, fps = video_meta(f)
        view = "side" if cam == "cam0" else "overhead"
        if seq.startswith("fall"):
            labels = falls.get(seq, [])
            falling = [fr for fr, lab in labels if lab == 0]
            tags = [view]
            rows.append(VideoRow(name, rel, "urfall", URFALL_LICENSE, "fall", "positive", seq, dur, fps,
                                 tags=";".join(tags), crop="0.5,0,1,1"))
            if falling:
                ivs.append(Interval(name, "fall", round((falling[0] - 1) / fps, 3), dur, to_end=True))
        else:
            labels = adls.get(seq, [])
            tags = [view, "adl"] + (["adl_lying"] if any(lab == 1 for _, lab in labels) else [])
            rows.append(VideoRow(name, rel, "urfall", URFALL_LICENSE, "fall", "negative", seq, dur, fps,
                                 tags=";".join(tags), crop="0.5,0,1,1"))
    return rows, ivs


# ---------------- RWF-2000 ----------------

def rwf2000(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    d = root / "rwf2000" / "RWF-2000" / "RWF-2000"
    if not d.exists():
        return [], []
    rows, ivs = [], []
    for split_dir, ours in (("train", "dev"), ("val", "test")):
        for cls_dir in sorted((d / split_dir).iterdir()):
            positive = not cls_dir.name.endswith("NonFight")
            for f in sorted(cls_dir.glob("*.avi")):
                rel = f.relative_to(ml).as_posix()
                vid = short_id("rwf", rel)
                dur, fps = video_meta(f)
                rows.append(VideoRow(vid, rel, "rwf2000", RWF_LICENSE, "fight",
                                     "positive" if positive else "negative", vid, dur, fps,
                                     predefined_split=ours, tags="cctv"))
                if positive:                       # у RWF драка на уровне клипа: весь клип
                    ivs.append(Interval(vid, "fight", 0.0, dur, to_end=True))
    return rows, ivs


# ---------------- D-Fire surveillance videos ----------------

def dfire_videos(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    d = root / "d-fire" / "Videos"
    if not d.exists():
        return [], []
    rows, ivs = [], []
    for f in sorted(d.glob("*.mp4")):
        positive = f.stem.upper().startswith("VP")
        rel = f.relative_to(ml).as_posix()
        vid = f"dfire-{f.stem.lower()}"
        dur, fps = video_meta(f)
        rows.append(VideoRow(vid, rel, "dfire", DFIRE_LICENSE, "fire", "positive" if positive else "negative",
                             vid, dur, fps, tags="cctv" if positive else "cctv;hard_negative"))
        if positive:
            ivs.append(Interval(vid, "smoke", 0.0, dur, to_end=True))   # пламени нет — только дым
    return rows, ivs


def late_split(group_id: str) -> str:
    """Split источника, добавленного после заморозки test_v1: детерминированно по группе -> test_v2 / dev."""
    h = int(hashlib.sha256(f"late:{group_id}".encode()).hexdigest()[:12], 16) / 16 ** 12
    return "test" if h < LATE_TEST_RATIO else "dev"


# ---------------- FURG Fire Dataset ----------------

def _furg_fire_frames(xml: Path) -> list[int]:
    import re

    t = xml.read_text(errors="ignore")
    return [int(n) for n, a in re.findall(r"<frameNumber>(\d+)</frameNumber>\s*<annotations>(.*?)</annotations>", t, re.S)
            if re.search(r"\d+\s+\d+\s+\d+\s+\d+", a)]


def _furg_group(stem: str) -> str:
    s = stem.lower()
    for prefix in ("house", "car", "case2_", "hand_held_nasa_training"):
        if s.startswith(prefix):
            return f"furg-{prefix.rstrip('_')}"
    return f"furg-{s}"


def furg(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    d = root / "furg" / "repo"
    if not d.exists():
        return [], []
    xmls = {x.stem.lower(): x for x in d.glob("*.xml")}
    rows, ivs = [], []
    for f in sorted(d.glob("*.mp4")):
        xml = xmls.get(f.stem.lower())
        if xml is None:
            continue
        rel = f.relative_to(ml).as_posix()
        vid = f"furg-{f.stem.lower()}"
        dur, fps = video_meta(f)
        runs, start, prev = [], None, None                 # кадры с огнём -> интервалы (разрыв > 1 с — новый)
        for n in _furg_fire_frames(xml):
            if start is None:
                start = n
            elif n - prev > fps:
                runs.append((start, prev))
                start = n
            prev = n
        if start is not None:
            runs.append((start, prev))
        group = _furg_group(f.stem)
        tags = ["flame" if runs else "hard_negative"] + (["handheld"] if "hand_held" in f.stem else [])
        rows.append(VideoRow(vid, rel, "furg", FURG_LICENSE, "fire", "positive" if runs else "negative",
                             group, dur, fps, predefined_split=late_split(group), tags=";".join(tags)))
        for a, b in runs:
            ivs.append(Interval(vid, "fire", round(a / fps, 3), round((b + 1) / fps, 3),
                                to_end=(b + 1) / fps >= dur - 0.5))
    return rows, ivs


# ---------------- KMU Fire & Smoke ----------------

def kmu(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    d = root / "kmu"
    rows, ivs = [], []
    picks = [(f, True) for f in sorted((d / "flame").glob("flame*.avi"))] + \
            [(f, False) for f in sorted((d / "flame_like").glob("*.avi"))]
    for f, positive in picks:
        rel = f.relative_to(ml).as_posix()
        vid = f"kmu-{f.stem.lower()}"
        dur, fps = video_meta(f)
        rows.append(VideoRow(vid, rel, "kmu", KMU_LICENSE, "fire", "positive" if positive else "negative",
                             vid, dur, fps, predefined_split=late_split(vid),
                             tags="flame" if positive else "hard_negative"))
        if positive:
            ivs.append(Interval(vid, "fire", 0.0, dur, to_end=True))
    return rows, ivs


# ---------------- FIRESENSE (Zenodo 836749, CC BY 4.0) ----------------

def firesense(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    """Весь источник — новый test огня/дыма (fire_test_v3): добавлен после того, как test v1/v2 потрачен (29.11).

    fire/pos — пламя с первых секунд до конца (просмотрено 29.11) -> интервал fire на весь ролик;
    fire/neg — фары ночью, красные машины, толпа, блики. smoke/pos — дымовые шашки, дым из здания -> smoke
    на весь ролик; smoke/neg — без дыма. Огонь оцениваем только на fire/*, дым — только на smoke/*
    (тег fs_fire / fs_smoke, списки fire_test_v3_{flame,smoke}.txt): на пожарах есть и дым, у шашек — пламя.
    """
    d = root / "firesense"
    rows, ivs = [], []
    for sub, inc in (("fire", "fire"), ("smoke", "smoke")):
        for f in sorted((d / sub).glob("*/*.avi")):
            positive = f.parent.name == "pos"
            rel = f.relative_to(ml).as_posix()
            vid = f"fs-{sub}-{f.stem.split('.')[0].lower()}"
            dur, fps = video_meta(f)
            tags = [f"fs_{sub}", ("flame" if sub == "fire" else "smoke") if positive else "hard_negative"]
            rows.append(VideoRow(vid, rel, "firesense", FIRESENSE_LICENSE, "fire",
                                 "positive" if positive else "negative", vid, dur, fps,
                                 predefined_split="test", tags=";".join(tags)))
            if positive:
                ivs.append(Interval(vid, inc, 0.0, dur, to_end=True))
    return rows, ivs


# ---------------- MEVA (s3://mevadata-public-01, CC BY 4.0) ----------------

def meva(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    """Негативы огня/дыма: роли dev и test из selection.csv; группа = помещение (камеры одного зала — одна группа)."""
    sel = root / "meva" / "selection.csv"
    if not sel.exists():
        return [], []
    rows = []
    for s in csv.DictReader(sel.open(encoding="utf-8")):
        f = ml / s["file"]
        if s["role"] not in ("dev", "test") or not f.exists():
            continue
        dur, fps = video_meta(f)
        tags = "cctv;meva;" + ("indoor" if s["indoor"] == "1" else "outdoor")
        rows.append(VideoRow(f"meva-{s['name'].lower()}", s["file"], "meva", MEVA_LICENSE, "fire", "negative",
                             s["group"], dur, fps, predefined_split=s["role"], tags=tags))
        # те же записи — ложные драки в час на длинном CCTV без драк (FIGHT_M3_V2.md); свой id на задачу
        rows.append(VideoRow(f"mevafight-{s['name'].lower()}", s["file"], "meva", MEVA_LICENSE, "fight",
                             "negative", s["group"], dur, fps, predefined_split=s["role"], tags=tags))
    return rows, []


# ---------------- Surveillance Camera Fight (SCF), только test ----------------

def scf_sources(repo: Path) -> dict[str, str]:
    """videos.txt: строка с YouTube-ссылкой, под ней клипы «fi001: ...» / «nofi001: ...» -> {клип: id видео}."""
    import re

    out, cur = {}, None
    for line in (repo / "videos.txt").read_text(encoding="utf-8").splitlines():
        m = re.search(r"v=([A-Za-z0-9_-]{11})", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"\s*((?:no)?fi\d+)\s*:", line)
        if m and cur:
            out[m.group(1)] = cur
    return out


def rwf_sources(root: Path) -> set[str]:
    """YouTube id роликов RWF-2000 (имя файла <id>_<N>.avi)."""
    return {f.stem.rsplit("_", 1)[0] for f in (root / "rwf2000").rglob("*.avi")}


def scf(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    """Драки/не драки по 2 с с камер наблюдения (YouTube). Только test (fight_test_v2): на нём не учим.

    Клипы из тех же видео YouTube, что и RWF-2000 (на нём учили), и клипы без указанного источника — не берём."""
    repo = root / "scf" / "repo"
    if not repo.exists():
        return [], []
    src, rwf = scf_sources(repo), rwf_sources(root)
    rows, ivs = [], []
    for cls_dir, positive in (("fight", True), ("noFight", False)):
        for f in sorted((repo / cls_dir).glob("*.mp4")):
            yt = src.get(f.stem)
            if yt is None or yt in rwf:
                continue
            rel = f.relative_to(ml).as_posix()
            vid = f"scf-{f.stem}"
            dur, fps = video_meta(f)
            rows.append(VideoRow(vid, rel, "scf", SCF_LICENSE, "fight", "positive" if positive else "negative",
                                 f"scf-{yt}", dur, fps, predefined_split="test", tags="cctv;scf"))
            if positive:
                ivs.append(Interval(vid, "fight", 0.0, dur, to_end=True))
    return rows, ivs


# ---------------- UBI-Fights (наша разметка интервалов, reports/eval/FIGHT_UBI.md) ----------------

UBI_LICENSE = "UBI-Fights (SOCIA Lab, Univ. Beira Interior; копия Kaggle): только исследования; интервалы — наши"
UBI_HANDHELD = ("телефон", "ручная", "экшн", "балкон", "регистратор")


def ubi(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    """Роли dev/test из data/splits/fight_ubi_roles.csv (деление по камерам ДО разметки; утечки в SCF/RWF уже
    выкинуты). train сюда не входит — из него учим (как MEVA mine). Видео с дракой берём только со статусом done
    (no_fight / unclear — не в метрике); обычные видео — негативы (как у авторов). Группа = компонента «та же
    камера» при косинусе 0.72: test и dev по ней не пересекаются."""
    roles = ml / "data" / "splits" / "fight_ubi_roles.csv"
    status_f = ml / "data" / "annotations" / "ubi_fight_status.csv"
    if not roles.exists() or not status_f.exists():
        return [], []
    status = {r["video_id"]: r for r in csv.DictReader(status_f.open(encoding="utf-8"))}
    iv_by: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in csv.DictReader((ml / "data" / "annotations" / "ubi_fight_intervals.csv").open(encoding="utf-8")):
        iv_by[r["video_id"]].append((float(r["start_s"]), float(r["end_s"])))
    rows, ivs = [], []
    for r in csv.DictReader(roles.open(encoding="utf-8")):
        if r["role"] not in ("dev", "test"):
            continue
        f = ml / r["file"]
        if not f.exists():
            continue
        positive = r["label"] == "fight"
        st = status.get(r["video_id"], {})
        if positive and st.get("status") != "done":
            continue
        dur, fps = video_meta(f)
        note = st.get("note", "").lower()
        tags = ["ubi"] + (["handheld"] if any(w in note for w in UBI_HANDHELD) else []) + \
               (["night"] if "ноч" in note else []) + (["low_conf"] if "уверенность низкая" in note else [])
        rows.append(VideoRow(r["video_id"], r["file"], "ubi", UBI_LICENSE, "fight",
                             "positive" if positive else "negative", f"ubi-{r['group72']}", dur, fps,
                             predefined_split=r["role"], tags=";".join(tags)))
        for s, e in iv_by.get(r["video_id"], []):
            ivs.append(Interval(r["video_id"], "fight", s, min(e, dur), to_end=e >= dur - 0.5, origin="assistant"))
    return rows, ivs


SOURCES = {"urfall": urfall, "rwf2000": rwf2000, "dfire": dfire_videos, "furg": furg, "kmu": kmu,
           "firesense": firesense, "meva": meva, "scf": scf, "ubi": ubi}


def collect(ml: Path, sources: list[str] | None = None) -> tuple[list[VideoRow], list[Interval]]:
    root = ml / "data" / "raw"
    rows, ivs = [], []
    for name, fn in SOURCES.items():
        if sources and name not in sources:
            continue
        r, i = fn(root, ml)
        rows += r
        ivs += i
    return rows, ivs


# ---------------- M4: падения с камеры высоко в углу (reports/eval/FALL_M4.md) ----------------
# Разметка — OmniFall (huggingface simplexsigil2/omnifall, CC BY-NC-SA 4.0): секунды, классы 0 walk,
# 1 fall, 2 fallen, 3 sit_down, 4 sitting, 5 lie_down, 6 lying, 7 stand_up, 8 standing, 9 other.
# Split задан протоколом ДО замеров: test (-> fall_test_v2) = CAUCAFall целиком + Le2i Lecture_room/Office
# + MEVA fight_test; остальное — dev.

OMNIFALL_LICENSE = "разметка OmniFall: CC BY-NC-SA 4.0"
CAUCA_LICENSE = f"CAUCAFall (Mendeley 7w7fccy7ky v5): CC BY 4.0; {OMNIFALL_LICENSE}"
LE2I_LICENSE = f"Le2i Fall Detection (dat@UBFC 10.25666/DATAUBFC-2024-04-09): CC BY-NC-SA 3.0; {OMNIFALL_LICENSE}"
GMDCSA_LICENSE = f"GMDCSA24 (Zenodo 12921216): MIT; {OMNIFALL_LICENSE}"
LE2I_TEST_SCENES = ("Lecture_room", "Office")
FALL_MIN_LYING_S = 2.0          # «упал и встал» быстрее — не инцидент и не ложное: ролик не оцениваем
FALL_IGNORED: list[str] = []    # ролики, выкинутые по правилу выше (для отчёта)


def _omnifall_segments(ml: Path, name: str) -> dict[str, list[tuple[float, float, int]]]:
    f = ml / "data" / "raw" / "omnifall" / "labels" / f"{name}.csv"
    by: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    if f.exists():
        for r in csv.DictReader(f.open(encoding="utf-8")):
            by[r["path"]].append((float(r["start"]), float(r["end"]), int(r["label"])))
    return {k: sorted(v) for k, v in by.items()}


def fall_incidents(segs: list[tuple[float, float, int]], dur: float) -> tuple[list[tuple[float, float, bool]], bool]:
    """-> ([(start, end, to_end)], ignore). Падение = fall + на полу (fallen/lie_down/lying) >= FALL_MIN_LYING_S
    или до конца ролика; fall -> встал раньше — ignore."""
    out, ignore = [], False
    for i, (s, e, lab) in enumerate(segs):
        if lab != 1:
            continue
        j, end = i + 1, e
        while j < len(segs) and segs[j][2] in (2, 5, 6):         # fallen, а также «лёг/лежит» сразу после падения
            end = segs[j][1]
            j += 1
        if j >= len(segs):                                   # дальше разметки нет — лежит до конца ролика
            out.append((s, dur, True))
        elif end - e >= FALL_MIN_LYING_S:
            out.append((s, end, False))
        else:
            ignore = True                                    # упал и сразу встал / лёг дальше
    return out, ignore


def _adl_tags(segs: list[tuple[float, float, int]]) -> list[str]:
    labs = {lab for _, _, lab in segs}
    return ["adl"] + (["adl_lying"] if labs & {5, 6} else []) + (["adl_sit"] if labs & {3, 4} else [])


def _is_night(path: Path) -> bool:
    """ИК-ночь: кадр почти без цвета."""
    cap = cv2.VideoCapture(str(path))
    ok, im = cap.read()
    cap.release()
    return bool(ok) and float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1].mean()) < 25   # ИК ~10–14, день ~41–58 (CAUCAFall)


def _omnifall_rows(ml: Path, label_name: str, files: dict[str, Path], make) -> tuple[list[VideoRow], list[Interval]]:
    rows, ivs = [], []
    for key, segs in _omnifall_segments(ml, label_name).items():
        f = files.get(key)
        if f is None:
            continue
        dur, fps = video_meta(f)
        inc, ignore = fall_incidents(segs, dur)
        vid, group, split, tags = make(key, f)
        if ignore and not inc:
            FALL_IGNORED.append(vid)
            continue
        tags = tags + ([] if inc else _adl_tags(segs))
        rows.append(VideoRow(vid, f.relative_to(ml).as_posix(), tags[0], "", "fall",
                             "positive" if inc else "negative", group, dur, fps, predefined_split=split,
                             tags=";".join(tags)))
        ivs += [Interval(vid, "fall", round(s, 3), round(e, 3), to_end=te, origin="omnifall") for s, e, te in inc]
    return rows, ivs


def caucafall(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    d = root / "caucafall"
    stems = {p.stem: p for p in d.rglob("*.avi")}
    # в метках путь <тип>/<имя> (backwards/FallBackwardsS1), у нас — fall|adl/<имя>; имена уникальны
    files = {k: stems[k.split("/")[-1]] for k in _omnifall_segments(ml, "caucafall") if k.split("/")[-1] in stems}

    def make(key, f):
        tags = ["caucafall", "corner_high"] + (["night"] if _is_night(f) else [])
        return f"cauca-{f.stem}", "cauca", "test", tags
    rows, ivs = _omnifall_rows(ml, "caucafall", files, make)
    for r in rows:
        r.license = CAUCA_LICENSE
    return rows, ivs


def le2i(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    files = {f"{p.parent.name}/{p.stem}": p for p in (root / "le2i").glob("*/*.avi")}

    def make(key, f):
        scene = f.parent.name
        return (f"le2i-{scene.lower()}-{f.stem.split('_')[1]}", f"le2i-{scene}",
                "test" if scene in LE2I_TEST_SCENES else "dev", ["le2i", "corner_high", scene.lower()])
    rows, ivs = _omnifall_rows(ml, "le2i", files, make)
    for r in rows:
        r.license = LE2I_LICENSE
    return rows, ivs


def gmdcsa24(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    d = root / "gmdcsa24"
    files = {p.relative_to(d).with_suffix("").as_posix(): p for p in d.rglob("*.mp4")}

    def make(key, f):
        subj, kind, num = key.split("/")                        # Subject_1/Fall/01
        return (f"gmd-{subj.split('_')[1]}-{kind.lower()}-{num}", f"gmd-{subj}", "dev",
                ["gmdcsa24", "frontal_low"])
    rows, ivs = _omnifall_rows(ml, "GMDCSA24", files, make)
    for r in rows:
        r.license = GMDCSA_LICENSE
    return rows, ivs


def meva_fall(root: Path, ml: Path) -> tuple[list[VideoRow], list[Interval]]:
    """Ложные падения в час: MEVA dev (selection.csv, 2.7 ч) -> dev; fight_test (selection_fight_test.csv,
    4 ч, G421/G423) -> test падений. Для падений ни те, ни другие раньше не использовались."""
    rows = []
    for sel_name, role, split in (("selection.csv", "dev", "dev"), ("selection_fight_test.csv", "fight_test", "test")):
        sel = root / "meva" / sel_name
        if not sel.exists():
            continue
        for s in csv.DictReader(sel.open(encoding="utf-8")):
            f = ml / s["file"]
            if s["role"] != role or not f.exists():
                continue
            dur, fps = video_meta(f)
            tags = "cctv;meva;" + ("indoor" if s["indoor"] == "1" else "outdoor")
            rows.append(VideoRow(f"mevafall-{s['name'].lower()}", s["file"], "meva", MEVA_LICENSE, "fall",
                                 "negative", f"mevafall-{s['group']}-{split}", dur, fps, predefined_split=split,
                                 tags=tags))
    return rows, []


SOURCES.update({"caucafall": caucafall, "le2i": le2i, "gmdcsa24": gmdcsa24, "meva_fall": meva_fall})


# ---------------- чтение / запись ----------------

def write_csv(path: Path, items, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        for it in items:
            w.writerow(asdict(it))


def read_manifest(path: Path) -> list[VideoRow]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r["duration_s"], r["fps"] = float(r["duration_s"]), float(r["fps"])
            out.append(VideoRow(**r))
    return out


def read_intervals(path: Path) -> list[Interval]:
    out = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append(Interval(r["video_id"], r["type"], float(r["start_s"]), float(r["end_s"]),
                                r.get("to_end", "False") == "True", r.get("origin", "dataset")))
    return out
