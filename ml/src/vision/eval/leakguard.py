"""Сторож утечек: не даёт начать обучение или замер, если модель уже видела то, на чём её проверяют.

Раньше утечки находили после обучения и каждый раз по одной причине: сверяли обучение новой модели с проверкой,
но не сверяли, на чём училась её основа (1.0.0 внутри K, RWF train против UBI). Здесь сверяется всё сразу, ДО запуска:

    обучение  x  выбор (эпоха, порог)  x  проверка,  плюс всё, что видели родители модели (data/splits/lineage.yaml)

Четыре признака совпадения: тот же ролик; тот же файл под другим именем; та же камера, человек или сцена;
похожие кадры (ResNet-18, косинус >= COS). Потраченный test (data/splits/spent_tests.csv) второй раз как test не пройдёт.

    from vision.eval.leakguard import guard
    guard("fight-k3", train=[...], select=[...], check=[...], parents=["fight-1.0.0"])     # есть утечка — LeakError

Команды — scripts/leak_guard.py, описание — docs/LEAKS.md. Считает на процессоре, видеокарту не занимает.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[3]
COS = 0.84            # кадры без полей: одна камера — от 0.85, ниже все просмотренные пары разные (FIRE_V9.md, 25.12)
MIN_STD = 12.0        # чёрные и пустые кадры похожи у всех — не сравниваем
IMG, VID = {".jpg", ".jpeg", ".png", ".bmp"}, {".mp4", ".avi", ".mkv", ".mov"}
SAME_ID, SAME_FILE, SAME_GROUP, SIMILAR = "тот же ролик", "тот же файл", "та же камера, человек или сцена", "похожие кадры"
KINDS = (SAME_ID, SAME_FILE, SAME_GROUP, SIMILAR)


class LeakError(RuntimeError):
    """Утечка, потраченный test или проверка неполная: запускать нельзя."""


@dataclass(frozen=True)
class Clip:
    id: str
    file: str = ""                          # относительно ml/ или полный путь
    groups: frozenset = frozenset()         # "источник:группа" — камера, человек, сцена

    @property
    def path(self) -> Path:
        return Path(self.file) if os.path.isabs(self.file) else ML / self.file

    @property
    def key(self) -> str:
        return os.path.normcase(os.path.normpath(self.path)) if self.file else "id:" + self.id


# ---------------- какие ролики имеются в виду ----------------

GROUP_COLS = ("group", "group_id", "group72", "person")
CATALOG = ("data/manifest.csv", "data/splits/*_videos.csv", "data/splits/fight_ubi_roles.csv", "data/splits/fall_v6_*.csv",
           "data/raw/fight_extra.csv", "data/raw/meva/selection*.csv")


def _source(file: str) -> str:
    m = re.search(r"data/(?:raw|processed)/([^/]+)", file.replace("\\", "/"))
    return m[1].lower() if m else "?"


def _groups(row: dict, file: str) -> set[str]:
    g = {f"{_source(file)}:{row[c].strip()}" for c in GROUP_COLS if (row.get(c) or "").strip()}
    cam = re.search(r"\.(G\d{3})\b", file, re.I)
    if cam and _source(file) == "meva":
        g.add("meva-камера:" + cam[1].upper())
    if _source(file) == "rwf2000":                               # <id ролика YouTube>_<номер куска>.avi
        g.add("rwf-youtube:" + Path(file).stem.rsplit("_", 1)[0])
    return g


def _short(vid: str) -> str:
    """Один ролик MEVA в разных задачах зовётся meva-…, mevafight-…, mevav6-…"""
    return re.sub(r"^meva[a-z0-9]*-", "meva-", vid.lower())


def _rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


@lru_cache(maxsize=4)
def catalog(root: Path):
    """id -> файл и файл -> все группы, известные хоть одному списку проекта."""
    by_id, groups = {}, defaultdict(set)
    for pat in CATALOG:
        for p in sorted(root.glob(pat)):
            for r in _rows(p):
                file, vid = r.get("file") or "", r.get("video_id") or ("meva-" + r["name"] if r.get("name") else "")
                if not file or not vid:
                    continue
                c = Clip(vid, file)
                by_id.setdefault(_short(vid), file)
                groups[c.key] |= _groups(r, file)
    for p in root.glob("data/raw/ucf_crime/UCF_Crimes/Videos/*/*.mp4"):
        by_id.setdefault("ucf-" + p.stem.lower().replace("_x264", ""), p.relative_to(root).as_posix())
    for p in root.glob("data/raw/youtube/yt-*.*"):                     # id в таблицах — без «yt-»
        for vid in (p.stem, p.stem[3:]):
            by_id.setdefault(vid.lower(), p.relative_to(root).as_posix())
    return by_id, groups


def _clip(vid: str, file: str = "", row: dict | None = None) -> Clip:
    by_id, groups = catalog(ML)
    file = file or by_id.get(_short(vid), "")
    c = Clip(vid, file)
    return Clip(vid, file, frozenset(groups.get(c.key, set()) | _groups(row or {}, file)))


def resolve(specs) -> list[Clip]:
    """Список роликов из описаний: Clip; список.txt (id или пути); таблица.csv[role=dev|train,source=le2i]; маска файлов.

    Маска *.npz — признаки или трассы: имя файла = id ролика. Пустой результат — ошибка: опечатка не должна дать «утечки нет».
    """
    out: dict[str, Clip] = {}
    for s in [specs] if isinstance(specs, (str, Clip)) else specs or []:
        if isinstance(s, Clip):
            out.setdefault(s.key, s)
            continue
        m = re.fullmatch(r"(.+?)(?:\[(.+)\])?", s)
        path, cond = m[1], [x.split("=", 1) for x in (m[2] or "").split(",") if x]
        got = []
        if path.endswith(".csv"):
            for r in _rows(ML / path):
                if missing := [k for k, _ in cond if k not in r]:
                    raise LeakError(f"{s}: в таблице нет колонки {missing}")
                if all(r[k] in v.split("|") for k, v in cond):
                    got.append(_clip(r.get("video_id") or r.get("name") or Path(r["file"]).stem, r.get("file") or "", r))
        elif path.endswith(".txt"):
            for x in (ML / path).read_text(encoding="utf-8-sig").splitlines():
                if x := x.strip():
                    ext = Path(x).suffix.lower()
                    got.append(_clip(x if ext in IMG else Path(x).stem, x) if ext in IMG | VID else _clip(x))
        else:
            for p in sorted(ML.glob(path)):
                got.append(_clip(p.stem) if p.suffix == ".npz" else _clip(p.stem, p.relative_to(ML).as_posix()))
        if not got:
            raise LeakError(f"по описанию «{s}» не нашлось ни одного ролика")
        for c in got:
            out.setdefault(c.key, c)
    return list(out.values())


# ---------------- отпечатки кадров ----------------

def trim(im: np.ndarray) -> np.ndarray:
    """Обрезать чёрные и белые поля: иначе одна запись с полями и без не похожа сама на себя."""
    for ax in (0, 1):
        few = im[:, ::max(1, im.shape[1] // 160)] if ax == 0 else im[::max(1, im.shape[0] // 160)]     # ~160 точек на строку хватает
        lo, hi = np.percentile(few, (8, 92), axis=(1 - ax, 2))
        ok = np.flatnonzero(~((hi < 24) | (lo > 245)))
        if len(ok) > 20:
            im = im[ok[0]:ok[-1] + 1] if ax == 0 else im[:, ok[0]:ok[-1] + 1]
    return im


def read_frames(path: Path) -> list[np.ndarray] | None:
    """Кадры равномерно по ролику (до 8 с — 2, дальше 5–10); None — файла нет или не читается."""
    import cv2
    if path.suffix.lower() in IMG:
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if path.exists() else None
        return None if im is None else [trim(im)]
    cap, out = cv2.VideoCapture(str(path)), []
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25
    dur = total / fps
    n = 2 if dur <= 8 else int(np.clip(round(dur / 30), 5, 10))
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (k + 0.5) / n))
        ok, im = cap.read()
        if ok:
            out.append(trim(im))
    cap.release()
    return out or None


class Prints:
    """Отпечатки кадров на диске: второй раз тот же файл не читается, оборванный счёт продолжается."""

    def __init__(self, db: Path | None = None, embedder=None):
        db = db or ML / "data/processed/leak_cache/guard.sqlite"
        db.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db)
        self.db.execute("CREATE TABLE IF NOT EXISTS prints(key TEXT PRIMARY KEY, dim INT, feats BLOB)")
        self.embedder = embedder

    @staticmethod
    def _key(c: Clip) -> str:
        st = c.path.stat()
        return f"{c.key}|{st.st_size}|{st.st_mtime_ns}"

    def get(self, clips: list[Clip], log=lambda m: print(m, flush=True)) -> tuple[dict[str, np.ndarray], list[Clip]]:
        """-> {ключ ролика: признаки кадров (пусто — все кадры тёмные)}, [ролики, которые прочитать не удалось]."""
        from concurrent.futures import ThreadPoolExecutor
        out, lost, todo = {}, [], []
        for c in {c.key: c for c in clips}.values():
            if not c.file or not c.path.is_file():
                lost.append(c)
            elif row := self.db.execute("SELECT dim, feats FROM prints WHERE key=?", (self._key(c),)).fetchone():
                out[c.key] = np.frombuffer(row[1], np.float16).reshape(-1, row[0]).astype(np.float32)
            else:
                todo.append(c)
        if todo and self.embedder is None:
            from vision.eval.leaks import Embedder
            self.embedder = Embedder("cpu")
        with ThreadPoolExecutor(4) as pool:
            for a in range(0, len(todo), 64):
                part = todo[a:a + 64]
                for c, fr in zip(part, pool.map(lambda c: read_frames(c.path), part)):
                    if fr is None:
                        lost.append(c)
                        continue
                    fr = [f for f in fr if f.std() >= MIN_STD]
                    F = self.embedder(fr) if fr else np.zeros((0, 512), np.float32)
                    self.db.execute("INSERT OR REPLACE INTO prints VALUES(?,?,?)",
                                    (self._key(c), F.shape[1], F.astype(np.float16).tobytes()))
                    out[c.key] = F
                self.db.commit()
                if len(todo) > 640 and (a // 64) % 10 == 9:
                    log(f"  отпечатки кадров: {min(a + 64, len(todo))}/{len(todo)}")
        return out, lost


def sim_blocks(a: list[Clip], b: list[Clip], prints: dict, step: int = 256):
    """Куски таблицы «ролик a x ролик b»: (номера a, номера b, самый большой косинус их кадров). Ролики без кадров пропущены."""
    ia, ib = ([i for i, c in enumerate(x) if len(prints.get(c.key, ()))] for x in (a, b))
    if not ia or not ib:
        return
    B = np.concatenate([prints[b[j].key] for j in ib])
    sb = np.cumsum([0] + [len(prints[b[j].key]) for j in ib])[:-1]
    for s in range(0, len(ia), step):
        rows = ia[s:s + step]
        A = [prints[a[i].key] for i in rows]
        S = np.maximum.reduceat(np.concatenate(A) @ B.T, sb, axis=1)
        yield np.asarray(rows), np.asarray(ib), np.maximum.reduceat(S, np.cumsum([0] + [len(x) for x in A])[:-1], axis=0)


# ---------------- сравнение двух наборов ----------------

@dataclass
class Hit:
    kind: str
    a: str                 # ролик, который модель видела
    b: str                 # ролик, на котором выбирают или проверяют
    value: str = ""


def _digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def reviewed() -> set[frozenset]:
    """Похожие пары, которые человек посмотрел и признал разными: data/splits/leak_reviewed.csv (a,b,note)."""
    p = ML / "data/splits/leak_reviewed.csv"
    return {frozenset((r["a"], r["b"])) for r in _rows(p)} if p.exists() else set()


def _keyed(a: list[Clip], b: list[Clip]):
    """Совпадения по точному признаку: (вид, ключ, номера в a, номера в b)."""
    size = lambda cs: {c.key: c.path.stat().st_size for c in cs if c.file and c.path.is_file()}  # noqa: E731
    sa, sb = size(a), size(b)
    if a is b:                                                   # деление одного набора: одинаковый размер у двух файлов
        n = defaultdict(int)
        for v in sa.values():
            n[v] += 1
        both = {v for v, m in n.items() if m > 1}
    else:
        both = set(sa.values()) & set(sb.values())
    dig = {c.key: _digest(c.path) for c in (*a, *b) if (sa.get(c.key) or sb.get(c.key)) in both}     # читаем только такие
    ids = lambda c: {c.key} if c.path.suffix.lower() in IMG else {c.key, "id:" + _short(c.id)}  # noqa: E731
    for kind, keys in ((SAME_ID, ids), (SAME_FILE, lambda c: {dig[c.key]} if c.key in dig else ()), (SAME_GROUP, lambda c: c.groups)):
        idx = defaultdict(lambda: ([], []))
        for side, cs in enumerate((a, b)):
            for n, c in enumerate(cs):
                for k in keys(c):
                    idx[k][side].append(n)
        for k, (ia, ib) in idx.items():
            if ia and ib:
                yield kind, k, ia, ib


def compare(a: list[Clip], b: list[Clip], prints: dict, cos: float = COS) -> list[Hit]:
    """Для каждого совпавшего ролика с обеих сторон — одна пара, по самому сильному признаку (все пары — миллионы)."""
    of_a, of_b = {}, {}
    for kind, k, ia, ib in _keyed(a, b):
        for i in ia:
            of_a.setdefault(i, Hit(kind, a[i].id, b[ib[0]].id, k if kind == SAME_GROUP else ""))
        for j in ib:
            of_b.setdefault(j, Hit(kind, a[ia[0]].id, b[j].id, k if kind == SAME_GROUP else ""))
    seen, top = reviewed(), {}
    na, nb = {c.id: i for i, c in enumerate(a)}, {c.id: j for j, c in enumerate(b)}
    different = {(na[x], nb[y]) for p in seen if len(p) == 2 for x, y in (tuple(p), tuple(p)[::-1]) if x in na and y in nb}
    for ia, ib, M in sim_blocks(a, b, prints):
        for x, y in different:
            M[np.ix_(ia == x, ib == y)] = -1
        for r in np.flatnonzero(M.max(1) >= cos):
            c = int(M[r].argmax())
            of_a.setdefault(int(ia[r]), Hit(SIMILAR, a[ia[r]].id, b[ib[c]].id, f"{M[r, c]:.3f}"))
        for c in np.flatnonzero(M.max(0) >= cos):
            r = int(M[:, c].argmax())
            if M[r, c] > top.get(int(ib[c]), (0,))[0]:
                top[int(ib[c])] = (float(M[r, c]), int(ia[r]))
    for j, (v, i) in top.items():
        of_b.setdefault(j, Hit(SIMILAR, a[i].id, b[j].id, f"{v:.3f}"))
    return list({(h.a, h.b): h for h in (*of_a.values(), *of_b.values())}.values())


# ---------------- родословная и потраченные test ----------------

def lineage(names) -> dict[str, dict]:
    """Модели и все их предки. Модели нет в lineage.yaml — ошибка: неизвестно, на чём она училась."""
    import yaml
    book = yaml.safe_load((ML / "data/splits/lineage.yaml").read_text(encoding="utf-8"))
    out, todo = {}, list(names or [])
    while todo:
        n = todo.pop()
        if n in out:
            continue
        if n not in book:
            raise LeakError(f"модели «{n}» нет в data/splits/lineage.yaml: неизвестно, на чём она училась")
        out[n] = book[n]
        todo += book[n].get("parents") or []
    return out


def spent() -> list[dict]:
    p = ML / "data/splits/spent_tests.csv"
    return list(_rows(p)) if p.exists() else []


def spend(name: str, spec: str, model: str, note: str = "") -> None:
    """Записать test потраченным. Вызывается ДО прогона: оборванный прогон тоже тратит test."""
    p = ML / "data/splits/spent_tests.csv"
    new = not p.exists()
    with p.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "spec", "date", "model", "note"])
        w.writerow([name, spec, datetime.now().strftime("%Y-%m-%d"), model, note])


# ---------------- главный вход ----------------

@dataclass
class Report:
    name: str
    kind: str
    sizes: dict[str, int]
    blocks: list[tuple[str, list[Hit]]] = field(default_factory=list)      # из-за чего нельзя
    notes: list[str] = field(default_factory=list)                         # знать, но не мешает
    unknown: list[str] = field(default_factory=list)                       # проверить нельзя
    lost: list[str] = field(default_factory=list)                          # файл не прочитан, кадры не сверены
    drop: dict[str, set] = field(default_factory=lambda: {"train": set(), "select": set(), "check": set()})

    @property
    def ok(self) -> bool:
        return not self.blocks and not self.lost

    def text(self) -> str:
        out = [f"Сторож утечек: {self.name} ({self.kind}) — " + ("ЧИСТО, можно запускать" if self.ok else "НЕЛЬЗЯ ЗАПУСКАТЬ")]
        out.append("  роликов: " + ", ".join(f"{k} {v}" for k, v in self.sizes.items() if v))
        for title, hits in self.blocks:
            out.append(f"  УТЕЧКА  {title}")
            for k in KINDS:
                hs = [h for h in hits if h.kind == k]
                if hs:
                    e = max(hs, key=lambda h: h.value)
                    out.append(f"    {k}: в проверяемом наборе {len({h.b for h in hs})}, пример {e.a} ~ {e.b} {e.value}")
        if self.lost:
            out.append(f"  НЕ ПРОВЕРЕНО: не прочитано файлов {len(self.lost)}, например {', '.join(self.lost[:3])}")
        out += [f"  к сведению: {n}" for n in self.notes] + [f"  проверить нельзя: {u}" for u in self.unknown]
        if any(self.drop.values()):
            out.append("  убрать, чтобы стало чисто: " + ", ".join(f"из {k} {len(v)}" for k, v in self.drop.items() if v))
        return "\n".join(out)


def audit(name: str, train=(), select=(), check=(), parents=(), kind: str = "dev", accept_lost: str = "",
          cos: float = COS, prints: Prints | None = None, log=lambda m: print(m, flush=True)) -> Report:
    """Сверяет всё со всем и возвращает отчёт; сам ничего не запрещает — это делает guard()."""
    if kind not in ("dev", "test"):
        raise ValueError("kind: dev или test")
    fam = lineage(parents)
    S = {"train": resolve(train), "select": resolve(select), "check": resolve(check)}
    if not S["select"] and not S["check"]:
        raise LeakError("не указано, на чём проверяем (select или check)")
    if not S["train"] and not fam:
        raise LeakError("не указано, на чём училась модель (train или parents)")
    anc = {n: {"saw": resolve(m.get("saw")), "chose": resolve(m.get("chose"))} for n, m in fam.items()}
    rep = Report(name, kind, {k: len(v) for k, v in S.items()} | {f"видела {n}": len(a["saw"]) for n, a in anc.items() if a["saw"]})
    P, lost = (prints or Prints()).get([c for s in (*S.values(), *(x for a in anc.values() for x in a.values())) for c in s], log)
    dark = sum(not len(v) for v in P.values())
    if dark:
        rep.notes.append(f"роликов только с тёмными кадрами: {dark}, по кадрам не сверены")
    if lost and accept_lost:
        rep.unknown.append(f"не прочитано файлов: {len(lost)} — {accept_lost}")
    else:
        rep.lost = [c.id for c in lost]

    def look(title, a, b, drop_a=None, drop_b=None):
        hits = compare(a, b, P, cos) if a and b else []
        if hits:
            rep.blocks.append((title, hits))
            for h in hits:
                if drop_a:
                    rep.drop[drop_a].add(h.a)
                elif drop_b:
                    rep.drop[drop_b].add(h.b)

    look("обучение ↔ выбор", S["train"], S["select"], drop_a="train")
    look("обучение ↔ проверка", S["train"], S["check"], drop_a="train")
    look("выбор ↔ проверка", S["select"], S["check"], drop_a="select")
    for n, m in anc.items():                                      # родителя не переучить — чистим только проверку
        look(f"{n} училась ↔ выбор", m["saw"], S["select"], drop_b="select")
        look(f"{n} училась ↔ проверка", m["saw"], S["check"], drop_b="check")
        look(f"{n} выбирали по ↔ проверка", m["chose"], S["check"], drop_b="check")
        same = {c.key for c in m["chose"]} & {c.key for c in S["select"]}
        if same:
            rep.notes.append(f"по {len(same)} роликам выбора уже выбирали {n}: цифра на них будет завышена")
        rep.unknown += [f"{n}: {u}" for u in m_unknown(fam[n])]
    chk = {c.key: c.id for c in S["check"]}
    for r in spent():
        used = {chk[c.key] for c in resolve(r["spec"]) if c.key in chk}
        if used:
            line = f"потраченный test «{r['name']}» ({r['date']}, {r['model']}): {len(used)} роликов в проверке"
            if kind == "test":
                rep.blocks.append((line, []))
                rep.drop["check"] |= used
            else:
                rep.notes.append(line + "; это dev, честным test не называть")
    return rep


def m_unknown(m: dict) -> list[str]:
    u = m.get("unknown") or []
    return [u] if isinstance(u, str) else u


def save(rep: Report, sets: dict[str, list[Clip]] | None = None) -> Path:
    """reports/leaks/guard/<имя>/: отчёт, все пары и списки, что убрать."""
    d = ML / "reports/leaks/guard" / rep.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.txt").write_text(rep.text() + "\n", encoding="utf-8")
    (d / "report.json").write_text(json.dumps({
        "name": rep.name, "kind": rep.kind, "ok": rep.ok, "when": datetime.now().isoformat(timespec="seconds"), "sizes": rep.sizes,
        "blocks": {t: len({h.b for h in hs}) for t, hs in rep.blocks}, "notes": rep.notes, "unknown": rep.unknown, "lost": rep.lost,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    with (d / "pairs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["where", "kind", "seen", "checked", "value"])
        w.writerows([t, h.kind, h.a, h.b, h.value] for t, hs in rep.blocks for h in hs)
    for k, v in rep.drop.items():
        p = d / f"drop_{k}.txt"
        p.write_text("\n".join(sorted(v)) + "\n", encoding="utf-8") if v else p.unlink(missing_ok=True)
    return d


def guard(name: str, **kw) -> Report:
    """Ставить первой строкой обучения и замера. Чисто — отчёт, утечка — LeakError и список, что убрать."""
    rep = audit(name, **kw)
    d = save(rep)
    if not rep.ok:
        raise LeakError(f"{rep.text()}\n  подробно: {d}")
    print(rep.text(), flush=True)
    return rep


# ---------------- деление без утечки ----------------

def split(clips: list[Clip], k: int = 5, prints: Prints | None = None, cos: float = COS,
          log=lambda m: print(m, flush=True)) -> tuple[dict[str, int], list[list[str]]]:
    """Делит на k частей так, что всё связанное (файл, камера, человек, похожие кадры) лежит в одной части.

    -> {id: часть}, [связанные куски, большие первыми]. Связь передаётся по цепочке: A~B и B~C — все трое вместе.
    """
    P, lost = (prints or Prints()).get(clips, log)
    if lost:
        raise LeakError(f"не прочитано файлов {len(lost)}, например {lost[0].id}: делить вслепую нельзя")
    if len({c.id for c in clips}) != len(clips):
        raise LeakError("в наборе разные файлы с одним id")
    lab = np.arange(len(clips))                                  # номер куска каждого ролика

    def join(ns):
        own = np.unique(lab[ns])
        if len(own) > 1:
            lab[np.isin(lab, own)] = own[0]

    for _, _, ia, _ in _keyed(clips, clips):
        join(ia)
    at, apart = {c.id: i for i, c in enumerate(clips)}, defaultdict(set)
    for p in reviewed():
        if len(p) == 2 and p <= at.keys():
            x, y = (at[v] for v in p)
            apart[x].add(y)
            apart[y].add(x)
    for ia, ib, M in sim_blocks(clips, clips, P):
        for r, i in enumerate(ia):
            join([i] + [int(j) for j in ib[M[r] >= cos] if j not in apart[int(i)]])
    parts = defaultdict(list)
    for c in clips:
        parts[lab[at[c.id]]].append(c.id)
    chunks = sorted(parts.values(), key=lambda v: (-len(v), min(v)))
    size, out = [0] * k, {}
    for ch in chunks:
        j = int(np.argmin(size))
        size[j] += len(ch)
        out |= dict.fromkeys(ch, j)
    return out, chunks
