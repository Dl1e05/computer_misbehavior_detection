"""FastYolo даёт те же рамки и точки, что predict() ultralytics (CPU; нет весов или демо-ролика — пропуск)."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "data/demo/cam-fight.mp4"


@pytest.mark.parametrize("weights,classes", [("yolo26n.pt", [0]), ("yolo26n-pose.pt", None)])
def test_same_as_ultralytics(weights, classes):
    path = ROOT / "weights" / weights
    if not path.exists() or not CLIP.exists():
        pytest.skip("нет весов или демо-ролика")
    import cv2
    from ultralytics import YOLO

    from vision.inference.fast import FastYolo

    cap = cv2.VideoCapture(str(CLIP))
    frames = [cap.read()[1] for _ in range(30)][::29]
    batch = [frames[0], frames[1][:, :300], np.zeros((240, 320, 3), np.uint8)]     # разные размеры и пустой кадр
    want = YOLO(str(path)).predict(batch, imgsz=640, conf=0.25, classes=classes, device="cpu", verbose=False)
    got = FastYolo(YOLO(str(path)), 640, 0.25, "cpu")(batch, classes)
    assert sum(map(len, got)) and not len(got[2])
    for r, g in zip(want, got):
        assert np.allclose(r.boxes.data.numpy(), g[:, :6], atol=0.01)
        if classes is None and len(g):
            assert np.allclose(r.keypoints.data.numpy().reshape(len(g), -1), g[:, 6:], atol=0.01)
