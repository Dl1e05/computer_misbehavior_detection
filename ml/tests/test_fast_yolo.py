"""FastYolo даёт те же рамки и точки, что predict() ultralytics (CPU; нет весов или демо-ролика — пропуск)."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "data/demo/cam-fight.mp4"
FIRE_CLIP = ROOT / "data/demo/cam-fire.mp4"


@pytest.mark.parametrize("weights,classes", [("yolo26n.pt", [0]), ("yolo26n-pose.pt", None), ("fire/1.0.0/model.pt", (0, 1))])
def test_same_as_ultralytics(weights, classes):
    path = ROOT / "weights" / weights
    clip = FIRE_CLIP if weights.startswith("fire/") else CLIP
    if not path.exists() or not clip.exists():
        pytest.skip("нет весов или демо-ролика")
    import cv2
    from ultralytics import YOLO

    from vision.inference.fast import FastYolo

    cap = cv2.VideoCapture(str(clip))
    frames = [cap.read()[1] for _ in range(30)][::29]
    batch = [frames[0], frames[1][:, :300], np.zeros((240, 320, 3), np.uint8)]     # разные размеры и пустой кадр
    want = YOLO(str(path)).predict(batch, imgsz=640, conf=0.25, classes=list(classes) if classes else None, device="cpu", verbose=False)
    got = FastYolo(YOLO(str(path)), 640, 0.25, "cpu")(batch, classes)
    assert sum(map(len, got)) and not len(got[2])
    for r, g in zip(want, got):
        assert np.allclose(r.boxes.data.numpy(), g[:, :6], atol=0.01)
        if classes is None and len(g):
            assert np.allclose(r.keypoints.data.numpy().reshape(len(g), -1), g[:, 6:], atol=0.01)


def test_part_of_batch_reuses_prepared_frames_with_same_numbers():
    """Огню достаётся часть пачки детектора: вход сети — как если бы кадры готовили заново."""
    import torch

    from vision.inference.fast import FastYolo

    y = object.__new__(FastYolo)
    y._torch, y.imgsz, y.stride, y.device, y.dtype = torch, 640, 32, torch.device("cpu"), torch.float32
    rng = np.random.default_rng(0)
    a, b, wide = (rng.integers(0, 255, s, np.uint8) for s in ((480, 640, 3), (480, 640, 3), (360, 640, 3)))
    for batch, part in (([a, b], [b]), ([a, wide], [wide]), ([a, b, wide], [a, wide]), ([a, b], [wide])):
        FastYolo.forget()
        want = y.prepare(part)
        FastYolo.forget()
        y.prepare(batch)
        assert torch.equal(y.prepare(part), want)
    FastYolo.forget()
    assert FastYolo._prepared == (None, None, None)
