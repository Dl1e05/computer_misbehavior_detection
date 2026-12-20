"""Лист вырезок для просмотра глазами: python training/fire/v8/sheet.py vid_ubi 1 out.png [N] (det: 0 дым, 1 огонь)."""
import sys
from pathlib import Path

import cv2
import numpy as np

src, det, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 96
z = np.load(Path(__file__).resolve().parents[3] / f"data/processed/fire/v8/crops/{src}.npz")
idx = np.where((z["y"] == 0) & (z["det"] == det))[0]
idx = idx[np.argsort(-z["conf"][idx])][:n]
S, C = 120, 16
sheet = np.zeros(((len(idx) + C - 1) // C * S, C * S, 3), np.uint8)
for k, i in enumerate(idx):
    im = cv2.resize(cv2.imdecode(z["jpg"][z["off"][i]:z["off"][i + 1]], 1), (S, S))
    cv2.putText(im, f"{i} {z['conf'][i]:.2f}", (2, 10), 0, 0.35, (0, 255, 255), 1)
    sheet[k // C * S:k // C * S + S, k % C * S:k % C * S + S] = im
cv2.imwrite(out, sheet)
print(len(idx), [str(z["ref"][i]) for i in idx[:12]])
