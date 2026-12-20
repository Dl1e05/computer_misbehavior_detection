"""Кадры ложных событий из json evaluate.py: python training/fire/v8/events_sheet.py table.json вариант[,вариант] out.png часть[,часть]"""
import json
import sys

import cv2
import numpy as np

from cache import ROOT, video_list

tab, names, out, parts = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2].split(","), sys.argv[3], sys.argv[4].split(",")
files = {v["video_id"]: v["file"] for v in video_list()}
ims = []
for n in names:
    for p in parts:
        for vid, inc, t, box, fp in tab[n]["parts"][p]["events"]:
            if not fp:
                continue
            c = cv2.VideoCapture(str(ROOT / files[vid]))
            c.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, im = c.read()
            c.release()
            if not ok:
                continue
            h, w = im.shape[:2]
            x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255) if inc == "fire" else (255, 0, 0), max(2, w // 300))
            s = int(max(x2 - x1, y2 - y1, 60) * 1.2)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            z = im[max(0, cy - s):cy + s, max(0, cx - s):cx + s]
            tile = np.hstack([cv2.resize(im, (300, 200)), cv2.resize(z, (200, 200))])
            cv2.putText(tile, f"{n} {inc} {vid[-24:]} {t:.0f}s", (3, 12), 0, 0.4, (0, 0, 0), 3)
            cv2.putText(tile, f"{n} {inc} {vid[-24:]} {t:.0f}s", (3, 12), 0, 0.4, (0, 255, 255), 1)
            ims.append(tile)
while len(ims) % 4:
    ims.append(np.zeros_like(ims[0]))
cv2.imwrite(out, np.vstack([np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)]))
print(len(ims))
