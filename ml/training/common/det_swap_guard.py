"""DET_SWAP через сторожа утечек (docs/LEAKS.md): каждая часть проверки против обучения именно той сети, что её оценивает.

    python training/common/det_swap_guard.py fight | fall      # процессор; -> runs/det_swap/leak_<задача>.json и reports/leaks/guard/det-swap-*

Роликов с утечкой в главном сравнении быть не должно: det_swap_report.py исключает всё из leak_*.json.
"""
import json
import sys
from collections import Counter

from det_swap import OLD_FIGHT, ROOT, RUNS, fall_rows, fight_lists

import torch
from vision.eval import leakguard as G

torch.set_num_threads(2)
PRINTS = None                                    # None — отпечатки самого сторожа


def run(name, train, check, parents, bad, why):
    rep = G.audit(name, train=train, check=check, parents=parents, prints=PRINTS)
    if PRINTS is None:
        G.save(rep)
    hit = {}
    for title, hs in rep.blocks:
        ids = {c.id for c in check}
        for h in hs:
            if h.b in ids:
                hit.setdefault(h.b, f"{title}: {h.kind}")
    bad |= hit
    why.update(hit.values())
    print(f"{name}: проверяем {len(check)}, обучение {len(train)}, с утечкой {len(hit)}, не прочитано {len(rep.lost)}", flush=True)
    return rep


def fight():
    import train_j2 as J2
    lst, info = fight_lists(clean=False)
    _, fold, rows, _, _ = J2.load_all()
    clip = {v: G._clip(v) for v in set(fold) | {v for q in lst.values() for v in q}}
    print("без файла:", sum(not c.file for c in clip.values()))
    if PRINTS is not None:                                       # второй проход: только UBI и RWF, у MEVA полей нет
        fold = {v: k for v, k in fold.items() if not v.startswith("meva")}
        lst = {s: q for s, q in lst.items() if s.startswith("ubi")}
    bad, why = {}, Counter()
    oof = [v for s, q in lst.items() if s != "ubi_dev" for v in q]
    for k in sorted(set(fold.values())):
        rep = run(f"det-swap-fight-{k}", [clip[v] for v in fold if fold[v] != k], [clip[v] for v in oof if fold[v] == k], ["fight-1.0.0"], bad, why)
    rep = run("det-swap-fight-dev", [clip[v] for v in fold], [clip[v] for v in lst["ubi_dev"]], ["fight-1.0.0"], bad, why)
    left = [v for q in lst.values() for v in q if v not in bad]
    iv = info["iv"]
    print("осталось чистых:", len(left), "из", sum(map(len, lst.values())), "; драк", sum(len(iv.get(v, [])) for v in left if v.startswith("ubi")),
          "; обычных UBI:", sum(v.startswith("ubi") and not iv.get(v) for v in left), "; спортзал:", sum(not v.startswith("ubi") for v in left))
    return bad, why, rep


def fall():
    from train_v5 import assign_folds
    from videos_v5 import read
    full = [r for r in read() if r.role in ("dev", "train")]
    folds = assign_folds([r for r in full if r.role == "dev"])
    clip = {r.video_id: G._clip(r.video_id, r.file, vars(r)) for r in full}
    rows, bad, why = fall_rows(), {}, Counter()
    rep = run("det-swap-fall-hare", [clip[r.video_id] for r in full if r.source != "hare"],
              [clip[r.video_id] for r in rows if r.source == "hare"], ["yolo-coco"], bad, why)
    for k in range(5):
        chk = [clip[r.video_id] for r in rows if r.source in ("gmdcsa24", "meva") and folds[r.group] == k]
        if chk:
            rep = run(f"det-swap-fall-{k}", [clip[r.video_id] for r in full if r.role == "train" or folds[r.group] != k], chk, ["yolo-coco"], bad, why)
    src = {r.video_id: r.source for r in rows}
    # пары HARE ~ другие наборы просмотрены глазами (25.12): комната с красным матом и автовокзал, спортзал, UR — места разные
    bad = {v: w for v, w in bad.items() if src[v] != "hare"}
    # GMDCSA24: люди 2 и 3 сняты в одной комнате, а сети, не видевшей обоих, нет — оба целиком
    bad |= {r.video_id: "GMDCSA24: одна комната у людей 2 и 3" for r in rows if r.group in ("gmd-Subject_2", "gmd-Subject_3")}
    main = [r for r in rows if r.source in ("hare", "gmdcsa24", "meva")]
    print("осталось чистых:", Counter((r.source, r.label) for r in main if r.video_id not in bad), "; убрано:",
          Counter((r.source, r.label) for r in main if r.video_id in bad))
    return bad, why, rep


if __name__ == "__main__":
    bad, why, rep = {"fight": fight, "fall": fall}[sys.argv[1]]()
    print("причины:", dict(why))
    if sys.argv[1] == "fight":                                   # сторож обрезает поля один раз и часть копий пропускает: ещё раз с двумя проходами
        one = G.trim
        G.trim = lambda im: one(one(im))
        PRINTS = G.Prints(ROOT / "data/processed/det_swap/prints_trim2.sqlite")
        more, _, _ = fight()
        print("добавил второй проход:", len(set(more) - set(bad)))
        bad = more | bad
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"leak_{sys.argv[1]}.json").write_text(json.dumps(bad, ensure_ascii=False, indent=1), encoding="utf-8")
