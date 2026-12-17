"""M3 v5: признаки замороженной Swin3D-T (Kinetics-400) для всех клипов — один раз, дальше голова учится за секунды.

Признак клипа = выход Swin3D-T перед последним слоем (768 чисел), FP16, как в работе (VideoFightScorer). Для
клипов train считаем ещё и отражённый по горизонтали клип (то же, что аугментация flip при обучении).

    python training/fight/cache_features.py --clips-dir m3_clips_v3
    python training/fight/cache_features.py --clips-dir m3_clips_v3_meva

Выход: data/processed/fight/feats_swin3d_t/<clips-dir>.npz (video_id, clip, kind, label, split, x, x_flip).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vision.analytics.fight_video import build_model, to_input  # noqa: E402

CLIPS_ROOT = ROOT / "data" / "processed" / "fight"
ARCH = "swin3d_t"


class Clips:
    """Клип и его отражение; на уровне модуля — чтобы DataLoader с процессами работал на Windows."""

    def __init__(self, files, root: Path):
        self.files, self.root = files, root

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x = np.load(self.root / self.files[i])
        return to_input(x, ARCH), to_input(np.ascontiguousarray(x[:, :, ::-1]), ARCH)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    clips = CLIPS_ROOT / args.clips_dir
    rows = list(csv.DictReader((clips / "index.csv").open(encoding="utf-8")))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=True, arch=ARCH)
    model.head = nn.Identity()
    model = model.to(dev).eval()
    if dev.type == "cuda":
        model.half()
    dl = DataLoader(Clips([r["file"] for r in rows], clips), batch_size=args.batch, num_workers=args.workers)
    xs, xf = [], []
    with torch.no_grad():
        for n, (a, b) in enumerate(dl, 1):
            for t, out in ((a, xs), (b, xf)):
                t = t.to(dev)
                out.append(model(t.half() if dev.type == "cuda" else t).float().cpu().numpy())
            if n % 50 == 0:
                print(f"  {n * args.batch}/{len(rows)}", flush=True)
    out = CLIPS_ROOT / f"feats_{ARCH}" / f"{args.clips_dir}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, clip=np.array([r["file"] for r in rows]),
             **{k: np.array([r[k] for r in rows]) for k in ("video_id", "kind", "split")},
             label=np.array([int(r["label"]) for r in rows]), x=np.concatenate(xs), x_flip=np.concatenate(xf))
    print(f"признаков: {len(rows)} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
