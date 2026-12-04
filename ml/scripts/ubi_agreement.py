"""Согласие разметки ассистента и человека на слепой выборке UBI test (annotate_ubi.py --check 10).

Для каждого видео выборки:
- статус: совпал ли (done / no_fight / unclear);
- время драки: IoU множеств секунд «драка» (объединения интервалов) у ассистента и человека;
- инциденты: доля интервалов человека, которые пересекаются хоть с одним интервалом ассистента (и наоборот);
- границы: |разница начала| и |разница конца| у пересекающихся пар.

Порог доверия записан ДО проверки (reports/eval/FIGHT_UBI.md): разметка ассистента для test принимается, если по
видео, где оба поставили done, средний IoU времени >= 0.5 и >= 80% инцидентов человека найдены ассистентом;
иначе test размечает человек.

    python scripts/ubi_agreement.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"


def load(prefix: str):
    iv, st = {}, {}
    for r in csv.DictReader((ANN / f"{prefix}_intervals.csv").open(encoding="utf-8")):
        iv.setdefault(r["video_id"], []).append((float(r["start_s"]), float(r["end_s"])))
    for r in csv.DictReader((ANN / f"{prefix}_status.csv").open(encoding="utf-8")):
        st[r["video_id"]] = r["status"]
    return iv, st


def seconds(intervals, step: float = 0.5) -> set:
    return {round(t, 1) for s, e in intervals for t in np.arange(s, e, step)}


def overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def main() -> None:
    a_iv, a_st = load("ubi_fight")
    h_iv, h_st = load("ubi_fight_check")
    rows, ious, hits, n_h, a_hits, n_a, ds, de = [], [], 0, 0, 0, 0, [], []
    for vid in sorted(h_st):
        sa, sh = a_st.get(vid, "—"), h_st[vid]
        A, H = a_iv.get(vid, []), h_iv.get(vid, [])
        iou = None
        if sa == sh == "done":
            sA, sH = seconds(A), seconds(H)
            iou = len(sA & sH) / max(1, len(sA | sH))
            ious.append(iou)
            for h in H:
                n_h += 1
                m = [a for a in A if overlaps(a, h)]
                if m:
                    hits += 1
                    ds.append(min(abs(a[0] - h[0]) for a in m))
                    de.append(min(abs(a[1] - h[1]) for a in m))
            n_a += len(A)
            a_hits += sum(any(overlaps(a, h) for h in H) for a in A)
        rows.append((vid, sa, sh, iou, A, H))
    print("| видео | ассистент | человек | IoU времени | ассистент | человек |")
    print("|---|---|---|---|---|---|")
    for vid, sa, sh, iou, A, H in rows:
        f = lambda X: "; ".join(f"{s:g}–{e:g}" for s, e in X) or "—"  # noqa: E731
        print(f"| {vid} | {sa} | {sh} | {'—' if iou is None else f'{iou:.2f}'} | {f(A)} | {f(H)} |")
    same = sum(sa == sh for _, sa, sh, *_ in rows)
    print(f"\nстатус совпал: {same}/{len(rows)}")
    if ious:
        rec = hits / max(1, n_h)
        print(f"оба done: {len(ious)} видео; средний IoU времени {np.mean(ious):.2f}; инцидентов человека найдено "
              f"ассистентом {hits}/{n_h} ({rec:.0%}); интервалов ассистента подтверждено {a_hits}/{n_a}; "
              f"границы: начало медиана {np.median(ds):.1f} с, конец {np.median(de):.1f} с")
        ok = np.mean(ious) >= 0.5 and rec >= 0.8
        print(f"порог доверия (IoU >= 0.5 и >= 80% инцидентов): {'ВЫПОЛНЕН' if ok else 'НЕ выполнен'}")


if __name__ == "__main__":
    main()
