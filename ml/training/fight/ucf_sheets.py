"""Драка V9: листы кадров роликов UCF-Crime для разметки ассистентом (вслепую — без оценок моделей; FIGHT_V9.md).

    python training/fight/ucf_sheets.py overview Fighting           # 16 кадров на ролик, 4 ролика на лист — сцена
    python training/fight/ucf_sheets.py normals                     # обычные ролики: 4 кадра, 24 ролика на лист
    python training/fight/ucf_sheets.py detail Assault006 [t0 t1 step]   # кадр раз в step с (по умолчанию 2)

Выход: runs/fight/v9/sheets/*.png. На плитке — время в секундах от начала ролика.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ML = Path(__file__).resolve().parents[2]
RAW = ML / "data" / "raw" / "ucf_crime" / "UCF_Crimes" / "Videos"
OUT = ML / "runs" / "fight" / "v9" / "sheets"
TW, TH = 320, 240          # родной размер UCF-Crime


def find(name: str) -> Path:
    hits = list(RAW.glob(f"*/{name}_x264.mp4")) or list(RAW.glob(f"*/{name}.mp4"))
    if not hits:
        sys.exit(f"нет ролика {name}")
    return hits[0]


def grab(path: Path, times: list[float]) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    want = sorted({max(0, round(t * fps)) for t in times})
    out, i, k = [], 0, 0
    while k < len(want):
        ok, img = cap.read()
        if not ok:
            break
        if i == want[k]:
            out.append((i / fps, img))
            k += 1
        i += 1
    cap.release()
    return out


def tile(t: float, img: np.ndarray, label: str = "") -> np.ndarray:
    im = cv2.resize(img, (TW, TH), interpolation=cv2.INTER_AREA)
    txt = f"{label} {t:.0f}s" if label else f"{t:.0f}s"
    cv2.putText(im, txt, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(im, txt, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return im


def grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    while len(tiles) % cols:
        tiles.append(np.zeros((TH, TW, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return n / fps


def overview(cls: str, only: list[str] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in (RAW / cls).glob("*.mp4") if not only or f.stem.replace("_x264", "") in only)
    for p in range(0, len(files), 4):
        block = []
        for f in files[p:p + 4]:
            d = duration(f)
            ts = list(np.linspace(0.5, max(d - 0.5, 0.5), 8))
            name = f.stem.replace("_x264", "")
            block.append(grid([tile(t, im, name if j == 0 else "") for j, (t, im) in enumerate(grab(f, ts))], 8))
        sheet = np.vstack(block)
        dst = OUT / f"ov_{cls}_{'sel_' if only else ''}{p // 4:02d}.png"
        cv2.imwrite(str(dst), sheet)
        print(dst.relative_to(ML), [f.stem for f in files[p:p + 4]])


def normals() -> None:
    """Обычные ролики Testing_Normal — только метка сцены (помещение / улица, камера)."""
    global TW, TH
    OUT.mkdir(parents=True, exist_ok=True)
    TW, TH = 160, 120
    files = sorted((RAW / "Testing_Normal_Videos_Anomaly").glob("*.mp4"))
    per = 24
    for p in range(0, len(files), per):
        rows = []
        for q in range(p, min(p + per, len(files)), 4):
            row = []
            for f in files[q:q + 4]:
                d = duration(f)
                name = f.stem.replace("_x264", "").replace("Normal_Videos_", "N")
                row += [tile(t, im, name if j == 0 else "") for j, (t, im) in
                        enumerate(grab(f, list(np.linspace(1, max(d - 1, 1), 4))))]
            rows.append(grid(row, 16))
        dst = OUT / f"nv_{p // per:02d}.png"
        cv2.imwrite(str(dst), np.vstack([r if r.shape[1] == 16 * TW else np.hstack(
            [r, np.zeros((r.shape[0], 16 * TW - r.shape[1], 3), np.uint8)]) for r in rows]))
        print(dst.relative_to(ML), files[p].stem, "..", files[min(p + per, len(files)) - 1].stem)
    TW, TH = 320, 240


def detail(name: str, t0: float | None, t1: float | None, step: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = find(name)
    d = duration(f)
    t0, t1 = t0 or 0.0, min(t1 or d, d)
    ts = list(np.arange(t0, t1, step))
    fr = grab(f, ts)
    per = 24
    for p in range(0, len(fr), per):
        dst = OUT / f"d_{name}_{int(t0)}_{p // per:02d}.png"
        cv2.imwrite(str(dst), grid([tile(t, im) for t, im in fr[p:p + per]], 6))
        print(dst.relative_to(ML), f"{fr[p][0]:.0f}-{fr[min(p + per, len(fr)) - 1][0]:.0f} s из {d:.0f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "normals":
        normals()
    elif a[0] == "overview":
        overview(a[1], a[2:] or None)
    else:
        detail(a[1], float(a[2]) if len(a) > 2 else None, float(a[3]) if len(a) > 3 else None,
               float(a[4]) if len(a) > 4 else 2.0)
