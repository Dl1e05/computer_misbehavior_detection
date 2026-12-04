"""UBI-Fights: деление на train / dev / test ПО КАМЕРАМ — до разметки (FIGHT_UBI.md, записано до разметки).

Видео UBI одной камеры не должны попасть и в обучение, и в test. «Та же камера» — по признакам Swin3D-T
(training/fight/ubi_windows.py): косинус = max по парам окон двух видео (до 64 окон на видео).

1. Исключённые из-за утечек в SCF test / RWF val (data/raw/ubi_fights/exclude.csv) — не берём никуда.
2. dev — группы на уровне 0.78 (связные компоненты), где есть ранее отложенные видео (номер % 5 == 0;
   на них смотрели метрики E/F/H, поэтому в test они не идут).
3. test — ЦЕЛЫЕ компоненты на уровне 0.72 (та же планка, что для утечек), не касающиеся dev и кроме самой
   крупной компоненты (цепочка похожих улиц/парковок, ~200 видео — в train); случайный порядок (seed 0), пока
   не наберётся TEST_SHARE видео с дракой и обычных от не-dev. Так test отделён от train/dev на 0.72.
4. train — остальное.

    python scripts/ubi_split.py

Выход: data/splits/fight_ubi_roles.csv (video_id, file, label, role, group72, group78) и сводка.
"""
from __future__ import annotations

import collections
import csv
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "fight"))

from ubi_windows import OUT, RAW  # noqa: E402

T_TEST, T_DEV, TEST_SHARE, SEED, WIN = 0.72, 0.78, 0.30, 0, 64


def similarity(vids: list[str]):
    """Косинус «та же камера» для всех пар видео: max по парам окон (GPU)."""
    import torch

    xs, owner = [], []
    for k, v in enumerate(vids):
        x = np.load(OUT / f"{v}.npz")["x"].astype(np.float32)
        idx = np.unique(np.linspace(0, len(x) - 1, min(WIN, len(x))).round().astype(int))
        x = x[idx]
        xs.append(x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6))
        owner += [k] * len(x)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(np.concatenate(xs)).to(dev)
    X = X.half() if dev.type == "cuda" else X
    own = torch.tensor(owner, device=dev)
    n = len(vids)
    M = torch.zeros(n, n, device=dev)
    for i in range(0, len(X), 4096):
        s = (X[i:i + 4096] @ X.T).float()
        m = torch.full((len(s), n), -1.0, device=dev).scatter_reduce(1, own.expand(len(s), -1), s, reduce="amax")
        M.index_reduce_(0, own[i:i + 4096], m, "amax", include_self=True)
    M = torch.maximum(M, M.T).cpu().numpy()
    np.fill_diagonal(M, 0)
    return M


def components(M: np.ndarray, t: float) -> list[int]:
    par = list(range(len(M)))

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in zip(*np.nonzero(np.triu(M >= t))):
        par[root(a)] = root(b)
    return [root(i) for i in range(len(M))]


def main() -> None:
    excl = {r["ubi_video"] for r in csv.DictReader((RAW / "exclude.csv").open(encoding="utf-8"))}
    files = {f"ubi-{q.stem.lower()}": q for k in ("fight", "normal") for q in (RAW / k).glob("*.mp4")}
    vids = sorted(v for v in files if v not in excl and (OUT / f"{v}.npz").exists()
                  and len(np.load(OUT / f"{v}.npz")["x"]))
    M = similarity(vids)
    c72, c78 = components(M, T_TEST), components(M, T_DEV)
    n = len(vids)
    fight = [v.startswith("ubi-f") for v in vids]
    hold = {i for i, v in enumerate(vids) if int(v.split("_")[1]) % 5 == 0}
    dev78 = {c78[i] for i in hold}
    role = ["dev" if c78[i] in dev78 else "" for i in range(n)]
    size72 = collections.Counter(c72)
    giant = max(size72, key=size72.get)
    blocked = {c72[i] for i in range(n) if role[i] == "dev"} | {giant}
    groups = collections.defaultdict(list)
    for i in range(n):
        if c72[i] not in blocked:
            groups[c72[i]].append(i)
    rest = [i for i in range(n) if role[i] != "dev"]
    need_f = round(TEST_SHARE * sum(fight[i] for i in rest))
    need_n = round(TEST_SHARE * sum(not fight[i] for i in rest))
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    got_f = got_n = 0
    for g in keys:
        gf = sum(fight[i] for i in groups[g])
        gn = len(groups[g]) - gf
        if (gf and got_f < need_f) or (gn and got_n < need_n):
            if (gf and got_f + gf > need_f + 2) or (gn and got_n + gn > need_n + 5):
                continue                                           # крупная группа перебрала бы квоту
            for i in groups[g]:
                role[i] = "test"
            got_f, got_n = got_f + gf, got_n + gn
        if got_f >= need_f and got_n >= need_n:
            break
    role = [r or "train" for r in role]
    out = ROOT / "data" / "splits" / "fight_ubi_roles.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "file", "label", "role", "group72", "group78"])
        for i, v in enumerate(vids):
            w.writerow([v, files[v].relative_to(ROOT).as_posix(), "fight" if fight[i] else "normal", role[i],
                        f"g72-{c72[i]}", f"g78-{c78[i]}"])
    for r in ("train", "dev", "test"):
        ids = [i for i in range(n) if role[i] == r]
        nf = sum(fight[i] for i in ids)
        print(f"{r:5s}: видео {len(ids)} (с дракой {nf}, обычных {len(ids) - nf})")
    leak = max((M[i, j] for i in range(n) if role[i] == "test" for j in range(n) if role[j] != "test"), default=0)
    print(f"исключено (утечки): {len(excl)}; самая похожая пара test ↔ не-test: косинус {leak:.3f} (< {T_TEST}) -> "
          f"{out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
