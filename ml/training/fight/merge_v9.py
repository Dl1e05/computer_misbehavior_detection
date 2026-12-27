"""merge_s на трассах dev (FIGHT_V9.md, 20.12): сколько повторных тревог уходит и не склеиваются ли разные драки.

    python training/fight/merge_v9.py            # K = J2 0.85; кэш оценок — analyze_v9.py scores

Симуляция по трассам (как analyze_v9): эпизод = вызовы ступени 2 с одним episode id; подтверждение — первый вызов с
оценкой >= порога. Склейка — как в rules/fight.py: новый эпизод, начатый после подтверждения недавней драки и не позже
merge_s после её последней активности, продолжает её (подтверждение не шлёт). Рамок групп в трассах нет, поэтому две
границы: members — только общий участник (меньше склеек, чем в правиле); any — любой эпизод на этой камере (худший
случай: как если бы рамки всегда пересекались). Последняя активность ≈ последний вызов эпизода (до +3 с позже, чем в
правиле, — тоже в сторону лишних склеек).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import analyze_v9 as A  # noqa: E402
from vision.eval.matching import match_video, summarize  # noqa: E402

THR = 0.85
EARLY_S = 10.0          # подтверждение «до начала» драки не раньше 10 с — ранняя тревога той же драки, не другая


def episodes(d, sc: np.ndarray, thr: float) -> list[dict]:
    """Эпизоды ролика по порядку начала: t0, первая группа, участники, последний вызов, время подтверждения."""
    eps: dict[str, dict] = {}
    for i, e in enumerate(d["ep"]):
        e = str(e)
        t = float(d["t"][i])
        g = {x for x in str(d["grp"][i]).split(",") if x}
        x = eps.setdefault(e, {"t0": t, "first": g, "members": set(), "last": t, "conf": None})
        x["members"] |= g
        x["last"] = max(x["last"], t)
        if x["conf"] is None and sc[i] >= thr:
            x["conf"] = t
    return sorted(eps.values(), key=lambda x: x["t0"])


def simulate(eps: list[dict], merge_s: float, mode: str, window: str = "ext"
             ) -> tuple[list[float], list[tuple[float, float]]]:
    """-> время подтверждений, которые уходят; [(подтверждение склеенного эпизода, подтверждение драки, к которой
    его приклеили)]. window — откуда считать merge_s: ext — от последней активности драки, склеенные эпизоды её
    продлевают; orig — от последней активности подтверждённого эпизода (склеенные не продлевают); fixed — от времени
    подтверждения (как окно повторов BE для других типов)."""
    recs: list[dict] = []
    sent, merged = [], []
    for e in eps:
        hit = None
        if merge_s > 0:
            ok = [r for r in recs if r["conf"] <= e["t0"] <= (r["conf"] if window == "fixed" else r["last"]) + merge_s
                  and (mode == "any" or r["members"] & e["first"])]
            hit = max(ok, key=lambda r: r["last"]) if ok else None
        if hit is not None:
            hit["members"] |= e["members"]
            if window == "ext":
                hit["last"] = max(hit["last"], e["last"])
            if e["conf"] is not None:
                merged.append((e["conf"], hit["conf"]))
            continue
        if e["conf"] is not None:
            sent.append(e["conf"])
            recs.append({"conf": e["conf"], "members": set(e["members"]), "last": e["last"]})
    return sent, merged


def interval_of(t: float, ivs) -> int | None:
    return next((i for i, (a, z) in enumerate(ivs) if a - A.BEFORE_S <= t <= z + A.AFTER_S), None)


def main() -> None:
    traces, rows, scores, room = A.load_meta()
    sets_ubi = ("ubi_dev", "ubi_train")
    print(f"K: J2 >= {THR}. UBI — {sum(len([1 for r in rows[s] for _ in r[2]]) for s in sets_ubi)} драк; "
          f"MEVA — ложные. Повторы = лишние подтверждения внутри одной драки.")
    hdr = (f"{'окно':>5} {'merge_s':>7} {'режим':>7} | {'UBI найдено':>11} {'повторы':>7} {'ложных':>6} "
           f"{'ложн/ч обыч':>11} {'p50/p95, с':>11} | {'склеено разных':>14} {'потеряно':>8} "
           f"{'из них ранняя тревога':>21} | {'MEVA ложных (зал)':>17}")
    print(hdr)
    base_found = None
    runs = [("-", 0, "-")] + [(w, m, mode) for w in ("ext", "orig", "fixed") for m in (10, 15, 20, 30)
                               for mode in ("members", "any")]
    for win, merge_s, mode in runs:
        res, wrong, found_set, early = {}, 0, set(), 0
        for s, rw in rows.items():
            if s == "ucf_train":
                continue
            out = []
            for vid, dur, ivs in rw:
                d = traces[s].get(vid)
                if d is None or not len(d["t"]):
                    out.append(match_video(vid, dur, ivs, [], A.BEFORE_S, A.AFTER_S))
                    continue
                sent, merged = simulate(episodes(d, scores[(s, vid, "j2")], THR), merge_s, mode, win)
                r = match_video(vid, dur, ivs, sent, A.BEFORE_S, A.AFTER_S)
                out.append(r)
                for i, (a, _z) in enumerate(ivs):
                    if any(interval_of(t, ivs) == i for t in sent):
                        found_set.add((s, vid, i))
                for tc, tbase in merged:                          # склеенное подтверждение — в другой драке?
                    i, j = interval_of(tc, ivs), interval_of(tbase, ivs)
                    if i is not None and i != j:
                        if j is None and 0 <= ivs[i][0] - tbase <= EARLY_S:
                            early += 1                            # тревога пришла до начала разметки — та же драка
                        else:
                            wrong += 1
            res[s] = out
        ubi = summarize(res["ubi_dev"] + res["ubi_train"])
        norm = summarize([r for s in sets_ubi for r in res[s] if not r.intervals])
        meva = [r for s in res if s.startswith("meva") for r in res[s]]
        gym = summarize([r for r in meva if room.get(r.video_id.rsplit(".", 1)[-1]) == "gym"])
        mv = summarize(meva)
        ubi_found = {k for k in found_set if k[0] in sets_ubi}
        if base_found is None:
            base_found = ubi_found
        lost = len(base_found - ubi_found)
        print(f"{win:>5} {merge_s:>7} {mode:>7} | {ubi['tp']:>4}/{ubi['intervals']:<6} {ubi['duplicates']:>7} "
              f"{ubi['fp']:>6} {norm['fp_per_hour'] or 0:>11.2f} {ubi['delay_p50_s']:>5}/{ubi['delay_p95_s']:<6} | "
              f"{wrong:>14} {lost:>8} {early:>21} | {mv['fp']:>9} ({gym['fp']})")


if __name__ == "__main__":
    main()
