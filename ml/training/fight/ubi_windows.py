"""M3 v7: UBI-Fights — признаки окон «весь кадр» замороженной Swin3D-T и отпечатки кадров, один проход.

UBI-Fights (Degardin & Proença, IJCB 2020): 1 000 видео с камер (216 с дракой / 784 обычных), 640x360, 30 к/с.
Сайт авторов закрыт («деятельность приостановлена»), разметки по кадрам нет — копия с Kaggle (перезалив третьего
лица) содержит только видео: data/raw/ubi_fights/{fight,normal}/*.mp4 (214 + 783). Только для исследований.

Кадры — как в работе: 8 к/с (process_fps), «весь кадр» вписан в квадрат с чёрными полями и сжат до 224
(fight_video.full_frame; здесь — фильтрами ffmpeg: pad + scale area). Окно = 16 кадров (2 с):
  fight  — окно каждую 1 с (потом выбираем окна с дракой по оценке модели — разметки нет);
  normal — окно каждые 4 с (все — «не драка»).
Признак окна — Swin3D-T (Kinetics-400) перед последним слоем, FP16, как cache_features.py (без отражения).
Отпечаток кадра (2 к/с) — dHash 64 бита по картинке без чёрных полей, в трёх масштабах центра (100/90/80%):
устойчив к пересжатию, другому размеру, обрезке ~10% и добавленным полосам (контрольная проба на клипах SCF,
FIGHT_M3_V3.md) — для проверки утечек в SCF test и RWF val.

    python training/fight/ubi_windows.py            # все видео UBI (~79 ч видео), повторный запуск докачивает
    python training/fight/ubi_windows.py --ref      # отпечатки и признаки клипов SCF test + RWF val (для утечек)

Выход: data/processed/fight/ubi/<video_id>.npz (t — конец окна, с; x — (n, 768) fp16; h (m, 3), ht, hs — отпечатки,
их время и яркостной разброс кадра); --ref -> data/processed/fight/ubi/ref.npz.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vision.analytics.fight_video import ARCHS, STEPS, build_model  # noqa: E402

RAW = ROOT / "data" / "raw" / "ubi_fights"
OUT = ROOT / "data" / "processed" / "fight" / "ubi"
SIZE, FPS, HASH_EVERY = 224, 8, 4          # 224 — Swin3D-T; 8 к/с; отпечаток каждый 4-й кадр = 2 к/с
HASH_SCALES = (1.0, 0.9, 0.8)
STRIDE_S = {"fight": 1, "normal": 4}


def video_id(path: Path) -> str:
    return f"ubi-{path.stem.lower()}"


def probe_wh(path: Path) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    w, h = (int(v) for v in out.split(",")[:2])
    return w, h


def frames(path: Path):
    """Кадры 8 к/с, вписанные в квадрат 224 (RGB uint8) + границы картинки без полей."""
    w, h = probe_wh(path)
    side = max(w, h)
    x0, y0 = (side - w) // 2, (side - h) // 2
    vf = f"fps={FPS},pad={side}:{side}:{x0}:{y0}:black,scale={SIZE}:{SIZE}:flags=area"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo",
                          "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=SIZE * SIZE * 3 * 32)
    k = SIZE / side
    box = (round(x0 * k), round(y0 * k), round((x0 + w) * k), round((y0 + h) * k))
    n = SIZE * SIZE * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(SIZE, SIZE, 3), box
    finally:
        p.stdout.close()
        p.wait()


def dhash(img: np.ndarray, box) -> tuple[list[int], float]:
    """dHash 64 бита центра картинки (без чёрных полос) в масштабах HASH_SCALES + разброс яркости кадра."""
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    rows, cols = np.flatnonzero(g.mean(1) > 20), np.flatnonzero(g.mean(0) > 20)
    if len(rows) >= 8 and len(cols) >= 8:                          # отрезаем чёрные полосы
        g = g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = g.shape
    out = []
    for sc in HASH_SCALES:
        dy, dx = int(h * (1 - sc) / 2), int(w * (1 - sc) / 2)
        s = cv2.resize(g[dy:h - dy, dx:w - dx], (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
        out.append(int(np.packbits((s[:, 1:] > s[:, :-1]).flatten()).view(">u8")[0]))
    return out, float(g.std())


class Encoder:
    """Swin3D-T до последнего слоя; нормировка на GPU."""

    def __init__(self):
        import torch
        from torch import nn

        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = build_model(pretrained=True, arch="swin3d_t")
        m.head = nn.Identity()
        self.model = m.to(self.dev).eval()
        self.half = self.dev.type == "cuda"
        if self.half:
            self.model.half()
        _, mean, std = ARCHS["swin3d_t"]
        self.mean = torch.tensor(mean, device=self.dev).view(1, 3, 1, 1, 1)
        self.std = torch.tensor(std, device=self.dev).view(1, 3, 1, 1, 1)

    def __call__(self, clips: list[np.ndarray]) -> np.ndarray:
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(np.stack(clips)).to(self.dev)                 # (B, T, H, W, 3) uint8
            x = x.permute(0, 4, 1, 2, 3).float().div_(255).sub_(self.mean).div_(self.std)
            return self.model(x.half() if self.half else x).float().cpu().numpy().astype(np.float16)


def process(path: Path, enc: Encoder, stride_s: float, batch: int = 16, every_frame_hash: bool = False) -> dict:
    """Окна (конец каждые stride_s с) -> признаки; отпечатки кадров."""
    stride = max(1, round(stride_s * FPS))
    buf: list[np.ndarray] = []
    pend, ts, xs, h, ht, hs = [], [], [], [], [], []
    for i, (img, box) in enumerate(frames(path)):
        if every_frame_hash or i % HASH_EVERY == 0:
            v, s = dhash(img, box)
            h.append(v)
            ht.append(i / FPS)
            hs.append(s)
        buf.append(img)
        if len(buf) > STEPS:
            buf.pop(0)
        if len(buf) == STEPS and (i + 1 - STEPS) % stride == 0:
            pend.append(np.stack(buf))
            ts.append((i + 1) / FPS)
            if len(pend) == batch:
                xs.append(enc(pend))
                pend = []
    if pend:
        xs.append(enc(pend))
    x = np.concatenate(xs) if xs else np.zeros((0, 768), np.float16)
    return {"t": np.array(ts, np.float32), "x": x, "h": np.array(h, np.uint64).reshape(-1, len(HASH_SCALES)),
            "ht": np.array(ht, np.float32),
            "hs": np.array(hs, np.float32)}


def ref_rows() -> list[tuple[str, Path]]:
    """Клипы, с которыми сверяем UBI: SCF (test v2) и RWF val (выбор моделей)."""
    from vision.eval.datasets import read_manifest

    want = set((ROOT / "data" / "splits" / "fight_test_v2.txt").read_text(encoding="utf-8").split())
    want |= set((ROOT / "data" / "splits" / "fight_m2_val.txt").read_text(encoding="utf-8").split())
    return [(r.video_id, ROOT / r.file) for r in read_manifest(ROOT / "data" / "manifest.csv")
            if r.task == "fight" and r.video_id in want and (r.video_id.startswith(("scf-", "rwf-")))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", action="store_true", help="отпечатки + признак 1 окна клипов SCF test и RWF val")
    ap.add_argument("--limit", type=int, default=0, help="только первые N видео каждой папки (проверка)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    enc = Encoder()
    if args.ref:
        rows = ref_rows()
        ids, x, h, hid, hs, ht = [], [], [], [], [], []
        for n, (vid, path) in enumerate(rows, 1):
            d = process(path, enc, stride_s=1, every_frame_hash=True)
            ids.append(vid)
            x.append(d["x"].astype(np.float32).mean(0) if len(d["x"]) else np.zeros(768, np.float32))
            h += list(d["h"])
            hs += list(d["hs"])
            ht += list(d["ht"])
            hid += [len(ids) - 1] * len(d["h"])
            if n % 50 == 0:
                print(f"  {n}/{len(rows)}", flush=True)
        np.savez(OUT / "ref.npz", video_id=np.array(ids), x=np.stack(x), h=np.array(h, np.uint64).reshape(-1, 3),
                 hid=np.array(hid, np.int32), hs=np.array(hs, np.float32), ht=np.array(ht, np.float32),
                 path=np.array([str(p.relative_to(ROOT)) for _, p in rows]))
        print(f"ref: {len(ids)} клипов, отпечатков {len(h)} -> {(OUT / 'ref.npz').relative_to(ROOT)}")
        return
    todo = []
    for kind in ("fight", "normal"):
        files = sorted((RAW / kind).glob("*.mp4"))
        todo += [(kind, f) for f in (files[:args.limit] if args.limit else files)]
    left = [(k, f) for k, f in todo if not (OUT / f"{video_id(f)}.npz").exists()]
    print(f"UBI: видео {len(todo)}, осталось {len(left)}", flush=True)
    for n, (kind, f) in enumerate(left, 1):
        d = process(f, enc, STRIDE_S[kind])
        tmp = OUT / f"{video_id(f)}.tmp.npz"
        np.savez(tmp, label=np.int8(kind == "fight"), **d)
        tmp.replace(OUT / f"{video_id(f)}.npz")                      # недописанный файл не считается готовым
        if n % 20 == 0 or n == len(left):
            print(f"  {n}/{len(left)} ({kind})", flush=True)
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
