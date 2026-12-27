"""Драка и падение с другим детектором людей: одни и те же ролики и веса, меняется только детектор (reports/eval/DET_SWAP.md).

    python training/common/det_swap.py lists                       # чистые списки и проверка утечки, без видеокарты
    python training/common/det_swap.py trace yolo26s fight         # запись треков, видеокарта; прерванное продолжается
    python training/common/det_swap.py trace yolo26s fall
    python training/common/det_swap.py trace yolo26n fight --control   # повторяет ли сегодняшний код старую запись yolo26n
    python training/common/det_swap.py control                     # сверка контроля
    python training/common/det_swap.py report                      # сравнение, процессор

configs/, веса и старые трассы только читаются. Новые трассы — data/processed/det_swap/<модель>[_control]/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("training/fight", "training/fall", "src", "scripts")]
sys.stdout.reconfigure(encoding="utf-8")
OUT, RUNS = ROOT / "data/processed/det_swap", ROOT / "runs/det_swap"
OLD_FIGHT, OLD_FALL = ROOT / "data/processed/fight/trace_j", ROOT / "data/processed/fall/trace_v5"
K_THR, HARE_NEG, GYM_H = 0.85, 600, 4.0


# ---------- списки ----------

def leaked(task: str) -> set:
    """Ролики с утечкой, найденные сторожем (det_swap_guard.py): в сравнение не идут."""
    f = RUNS / f"leak_{task}.json"
    if not f.exists():
        raise SystemExit(f"нет {f}: сначала det_swap_guard.py {task}")
    return set(json.loads(f.read_text(encoding="utf-8")))


def fight_lists(clean: bool = True):
    """-> {набор: [video_id]}, справка. Без test, без камер из обучения J2, без похожих на RWF train; clean — и без найденного сторожем."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    import train_clean as C                                      # при импорте прячет видеокарту: он только для процессора
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import train_j as J
    roles, iv = J.ubi_train_info()
    ids = {s: sorted(f.stem for f in (OLD_FIGHT / s).glob("*.npz")) for s in ("ubi_train", "ubi_dev", "meva_mine", "meva_mine2")}
    seen = {roles[v]["group72"] for v in ids["ubi_train"]}
    shared, link = {v for v in ids["ubi_dev"] if roles[v]["group72"] in seen}, C.linked()
    out = {s: [v for v in ids[s] if v not in shared | link] for s in ("ubi_train", "ubi_dev")}
    gym = [(s, v) for s in ("meva_mine", "meva_mine2") for v in ids[s] if C.meva_room(v) == "gym"]
    random.Random(0).shuffle(gym)
    h = 0.0
    for s, v in gym:
        if h >= GYM_H * 3600:
            break
        out.setdefault(s, []).append(v)
        h += float(np.load(OLD_FIGHT / s / f"{v}.npz")["dur"])
    if clean:
        bad = leaked("fight")
        out = {s: [v for v in q if v not in bad] for s, q in out.items()}
    return out, {"roles": roles, "iv": iv, "shared": shared, "link": link}


def fall_rows():
    from videos_v5 import read
    rows = [r for r in read() if r.role == "dev"]
    neg = sorted((r for r in rows if r.source == "hare" and r.label == "negative"), key=lambda r: r.video_id)
    keep = {r.video_id for r in random.Random(0).sample(neg, HARE_NEG)}
    return [r for r in rows if not (r.source == "hare" and r.label == "negative") or r.video_id in keep]


def cmd_lists() -> None:
    import torch
    import train_j2 as J2
    from train_v5 import assign_folds
    from videos_v5 import read
    lst, i = fight_lists()
    roles, iv = i["roles"], i["iv"]
    ubi = lst["ubi_train"] + lst["ubi_dev"]
    dur = {(s, v): float(np.load(OLD_FIGHT / s / f"{v}.npz")["dur"]) / 3600 for s, q in lst.items() for v in q}
    print("ДРАКА:", {s: (len(q), round(sum(dur[s, v] for v in q), 2)) for s, q in lst.items()}, "(роликов, ч); драк",
          sum(len(iv.get(v, [])) for v in ubi), "; обычных, ч", round(sum(h for (s, v), h in dur.items() if s[:3] == "ubi" and not iv.get(v)), 2))
    print("  test среди них:", sum(roles[v]["role"] == "test" for v in ubi), "; похожих на RWF train:", len(set(ubi) & i["link"]),
          "; dev-камер из обучения J2:", len(set(lst["ubi_dev"]) & i["shared"]))
    _, fold, _, _, _ = J2.load_all()
    g = defaultdict(set)
    for s in ("ubi_train", "meva_mine", "meva_mine2"):
        for v in (f.stem for f in (OLD_FIGHT / s).glob("*.npz")):
            g[J2.group_of(s, v, roles)].add(fold[v])
    print("  групп камер в двух частях J2:", sum(len(x) > 1 for x in g.values()))
    rows, full = fall_rows(), [r for r in read() if r.role in ("dev", "train")]
    folds = assign_folds([r for r in full if r.role == "dev"])
    c = defaultdict(lambda: [0, 0.0])
    for r in rows:
        c[r.source, r.label][0] += 1
        c[r.source, r.label][1] += (r.duration_s + 5) / 3600
    print("ПАДЕНИЕ:", {"/".join(k): (n, round(h, 2)) for k, (n, h) in c.items()}, "всего, ч", round(sum(h for _, h in c.values()), 2))
    train_g = {r.group for r in full if r.role == "train"}
    print("  групп dev без части:", len({r.group for r in rows} - set(folds)), "; групп dev в постоянном обучении:",
          len({r.group for r in rows} & train_g), "; роликов test:", sum(r.role == "test" for r in rows))
    test_f = {r.file for r in read() if r.role == "test"}
    print("  файлов test среди них:", sum(r.file in test_f for r in rows))
    for n in ("v5_a", "v5_a_nohare"):
        ck = torch.load(ROOT / f"weights/fall/{n}.pt", map_location="cpu", weights_only=False)
        print(" ", n, {k: (len(v) if k == "state_dicts" else v) for k, v in ck.items() if isinstance(v, (int, float, str, bool, list, dict))
                       and (k == "state_dicts" or len(str(v)) < 300)})
    for m in ("yolo26n", "yolo26s"):
        ck = torch.load(ROOT / f"weights/{m}.pt", map_location="cpu", weights_only=False)
        print(" ", m, "учился на:", ck.get("train_args", {}).get("data"), "; с весов:", ck.get("train_args", {}).get("model"))


# ---------- запись ----------

def swap(module, model: str) -> None:
    read = module.load_yaml

    def load_yaml(name):
        cfg = read(name)
        if name == "app.yaml":
            cfg["detector"]["weights"] = f"weights/{model}.pt"
            print("детектор:", cfg["detector"]["weights"], flush=True)
        return cfg
    module.load_yaml = load_yaml


def control_ids():
    lst, i = fight_lists()
    pos = [v for v in lst["ubi_dev"] + lst["ubi_train"] if i["iv"].get(v)]
    fight = set(random.Random(1).sample(pos, 12))
    rows = fall_rows()
    fall = {r.video_id for s, n in (("hare", 24), ("gmdcsa24", 8), ("le2i", 4), ("meva", 2))
            for r in random.Random(1).sample([r for r in rows if r.source == s], n)}
    return fight, fall


def cmd_trace(model: str, task: str, control: bool, limit: int) -> None:
    base = OUT / (model + ("_control" if control else ""))
    base.mkdir(parents=True, exist_ok=True)
    fight_c, fall_c = control_ids() if control else (None, None)
    if task == "fight":
        os.environ["FIGHT_TRACE_DIR"] = str(base / "fight")
        import trace_m3 as M
        swap(M, model)
        lst, orig = fight_lists()[0], M.rows_for
        for s, keep in lst.items():
            keep = set(keep) & fight_c if control else set(keep)
            if not keep:
                continue
            M.rows_for = lambda name, keep=keep: [r for r in orig(name) if r.video_id in keep]
            sys.argv = ["trace_m3.py", "--set", s, "--chunk", "8"] + (["--limit", str(limit)] if limit else [])
            M.main()
    else:
        import trace_v5 as M
        swap(M, model)
        M.TRACE = base / "fall"
        keep = {r.video_id for r in fall_rows()} if not control else fall_c
        read = M.read
        M.read = lambda: [r for r in read() if r.video_id in keep]
        sys.argv = ["trace_v5.py", "--role", "dev", "--no-frames"] + (["--limit", str(limit)] if limit else [])
        M.main()


def cmd_control() -> None:
    """Старая запись yolo26n против сегодняшней: те же вызовы, оценки, рамки?"""
    base = OUT / "yolo26n_control"
    for f in sorted((base / "fight").glob("*/*.npz")):
        a, b = np.load(f), np.load(OLD_FIGHT / f.parent.name / f.name)
        same = len(a["t"]) == len(b["t"]) and np.allclose(a["t"], b["t"], atol=.01)
        d = float(np.abs(a["p0"] - b["p0"]).max()) if same and len(a["t"]) else 0.0
        print(f"драка {f.stem}: вызовов {len(b['t'])} -> {len(a['t'])}, время {'то же' if same else 'ДРУГОЕ'}, оценка ±{d:.3f}")
    n = same = 0
    for f in sorted((base / "fall").glob("*.npz")):
        a, b = np.load(f), np.load(OLD_FALL / f.name)
        ok = len(a["fi"]) == len(b["fi"]) and np.array_equal(a["fi"], b["fi"]) and np.allclose(a["bbox"], b["bbox"], atol=2)
        n, same = n + 1, same + ok
        if not ok:
            print(f"падение {f.stem}: рамок {len(b['fi'])} -> {len(a['fi'])}")
    print(f"падение: совпало {same} из {n}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["lists", "trace", "control", "report"])
    p.add_argument("model", nargs="?", default="yolo26s")
    p.add_argument("task", nargs="?", choices=["fight", "fall"])
    p.add_argument("--control", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "trace":
        cmd_trace(a.model, a.task, a.control, a.limit)
    elif a.cmd == "report":
        from det_swap_report import main
        main(a.model)
    else:
        {"lists": cmd_lists, "control": cmd_control}[a.cmd]()
