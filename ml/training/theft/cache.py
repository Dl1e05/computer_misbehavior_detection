"""R1: признаки замороженной Swin3D-T (Kinetics-400) для всех роликов — один раз; головы учатся на кэше.

Окно = 16 кадров при 8 к/с (2 с), весь кадр в квадрате 224 (как full_frame M3), шаг 1 с. Признак окна — выход Swin3D-T
перед последним слоем (768), FP16. Код модели и подготовки кадра — из vision.analytics.fight_video (только импорт).

    python training/theft/cache.py                   # все ролики (UCF + MEVA mine/dev/theft); готовые пропускает
    python training/theft/cache.py --roles meva_theft

Выход: data/processed/theft/feats/<source>/<id>.npz (x: (N, 768) float16; t: конец окна, с; dur: длина ролика, с).
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sets import all_videos  # noqa: E402
from vision.analytics.fight_video import ARCHS, build_model, to_input  # noqa: E402

FEATS = ROOT / "data" / "processed" / "theft" / "feats"
ARCH, FPS, STEPS, STRIDE = "swin3d_t", 8.0, 16, 8          # окно 2 с, шаг 1 с
SIZE = ARCHS[ARCH][0]


def feat_path(v: dict) -> Path:
    return FEATS / v["source"] / f"{v['id']}.npz"


def square(im: np.ndarray) -> np.ndarray:
    """Весь кадр в квадрате SIZE (как full_frame M3, но сначала уменьшаем, потом поля — в 2 раза быстрее), RGB."""
    h, w = im.shape[:2]
    k = SIZE / max(h, w)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    im = cv2.copyMakeBorder(im, top, SIZE - nh - top, left, SIZE - nw - left, cv2.BORDER_CONSTANT)
    return np.ascontiguousarray(im[:, :, ::-1])


def frames_8fps(path: Path, info: dict):
    """Кадры ролика при 8 к/с (ближайший к k/8 с), по одному — в памяти не держим. info["dur"] — длина, с."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    i, k, last = 0, 0, None
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i == int(round(k * fps / FPS)):
            ok, f = cap.retrieve()
            if ok:
                last = square(f)
            if last is not None:
                yield last
                k += 1
                while int(round(k * fps / FPS)) == i:          # исходник < 8 к/с: тот же кадр ещё раз
                    yield last
                    k += 1
        i += 1
    cap.release()
    info["dur"] = (n or i) / fps


def windows(frames):
    """Окна по 16 кадров с шагом 8 -> (конец окна, с; клип (16, S, S, 3)); короткий ролик — одно окно,
    дополненное первым кадром (как cut M3)."""
    from collections import deque
    buf, f = deque(maxlen=STEPS), -1
    for f, im in enumerate(frames):
        buf.append(im)
        if f >= STEPS - 1 and (f - STEPS + 1) % STRIDE == 0:
            yield (f + 1) / FPS, np.stack(buf)
    if 0 <= f < STEPS - 1:
        w = list(buf)
        yield (f + 1) / FPS, np.stack([w[0]] * (STEPS - len(w)) + w)


def main() -> None:
    import torch
    from torch import nn

    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", nargs="*", default=None, help="только эти роли (train val test meva_mine meva_dev meva_theft)")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    vids = [v for v in all_videos() if args.roles is None or v["role"] in args.roles]
    todo = [v for v in vids if not feat_path(v).exists()]
    print(f"роликов {len(vids)}, без признаков {len(todo)}", flush=True)
    if not todo:
        return
    model = build_model(pretrained=True, arch=ARCH)
    model.head = nn.Identity()
    model = model.cuda().eval().half()
    t0 = time.time()
    for n, v in enumerate(todo, 1):
        info: dict = {}
        q: queue.Queue = queue.Queue(maxsize=64)

        def produce(path=ROOT / v["path"]):
            """Отдельный поток: декодирование и подготовка окон, пока GPU считает предыдущие."""
            try:
                for te, clip in windows(frames_8fps(path, info)):
                    q.put((te, to_input(clip, ARCH)))
            finally:
                q.put(None)

        th = threading.Thread(target=produce, daemon=True)
        th.start()
        feats, t, batch = [], [], []

        def run():
            with torch.inference_mode():
                feats.append(model(torch.from_numpy(np.stack(batch)).cuda().half()).float().cpu().numpy())
            batch.clear()

        while (item := q.get()) is not None:
            t.append(item[0])
            batch.append(item[1])
            if len(batch) == args.batch:
                run()
        if batch:
            run()
        th.join()
        dur = info.get("dur", 0.0)
        t = np.array(t, np.float32)
        x = np.concatenate(feats).astype(np.float16) if feats else np.zeros((0, 768), np.float16)
        dst = feat_path(v)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez(tmp, x=x, t=t, dur=np.float32(dur))
        tmp.replace(dst)
        if n % 10 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"  {n}/{len(todo)}  {el / 60:.1f} мин, осталось ~{el / n * (len(todo) - n) / 60:.0f} мин", flush=True)
    print("готово")


if __name__ == "__main__":
    main()
