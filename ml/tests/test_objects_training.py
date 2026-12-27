"""Сборка выборки детектора предметов: слияние разметки с учителем, замазывание, нарезка, NMS."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/objects"))
from build_set import cut, hide, merge  # noqa: E402
from eval_recall import nms, tiles  # noqa: E402

GT = np.array([[100, 100, 200, 200]], float)


def test_human_label_wins_sure_teacher_adds_unsure_is_hidden():
    teacher = np.array([[105, 100, 200, 205, 0.9, 63],          # та же сумка, учитель назвал ноутбуком
                        [400, 400, 450, 440, 0.8, 63], [600, 600, 650, 650, 0.2, 24]], float)
    labels, unsure = merge(GT, teacher)
    assert labels[:, 0].tolist() == [0, 1] and len(unsure) == 1
    im = np.random.default_rng(0).integers(0, 255, (800, 800, 3), np.uint8)
    out = hide(im, unsure, labels)
    assert out[600:650, 600:650].std((0, 1)).max() == 0 and (out[100:200, 100:200] == im[100:200, 100:200]).all()


def test_cut_drops_things_mostly_outside():
    im = np.zeros((400, 400, 3), np.uint8)
    _, inside = cut(im, np.array([[0, 100, 100, 200, 200]], float), (0, 0, 240, 240))
    _, outside = cut(im, np.array([[0, 220, 100, 320, 200]], float), (0, 0, 240, 240))
    assert inside == ["0 0.625000 0.625000 0.416667 0.416667"] and outside == []


def test_tiles_cover_frame_and_nms_joins_doubles():
    t = tiles(1920, 1080)
    assert len(t) == 5 and max(x[2] for x in t) == 1920 and max(x[3] for x in t) == 1080
    b = np.array([[0, 0, 10, 10, 0.5, 0], [1, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.3, 0]], float)
    assert nms(b)[:, 4].tolist() == [0.9, 0.3]


# ---------- детектор предметов узла ----------

def test_object_detector_maps_coco_classes_and_joins_doubles():
    from vision.inference.objects import class_map, merge_same_place
    assert class_map({0: "person", 24: "backpack", 26: "handbag", 62: "tv", 63: "laptop"}) == {24: 0, 26: 0, 62: 3, 63: 1}
    b = np.array([[0, 0, 100, 100, 0.4, 0], [2, 0, 100, 100, 0.6, 0], [0, 0, 100, 100, 0.5, 1]], np.float32)
    assert merge_same_place(b)[:, 4].tolist() == [np.float32(0.6), np.float32(0.5)]      # другой класс остаётся


def test_object_detector_without_weights_is_off_not_crash(tmp_path):
    from vision.inference.objects import ObjectDetector
    d = ObjectDetector(str(tmp_path / "нет.pt"))
    assert not d.available and "нет весов" in d.reason
    assert [o.shape for o in d([np.zeros((10, 10, 3), np.uint8)])] == [(0, 6)]


def test_whole_frame_box_and_weak_class_are_dropped():
    from vision.inference.objects import keep_plausible
    b = np.array([[0, 0, 900, 900, 0.9, 1], [10, 10, 60, 60, 0.16, 0], [10, 10, 60, 60, 0.16, 1]], np.float32)
    out = keep_plausible(b, (1000, 1000), {0: 0.15, 1: 0.25}, 0.3)
    assert out[:, 5].tolist() == [0]                                 # кадр целиком и ноутбук 0.16 — долой
    assert len(keep_plausible(np.zeros((0, 6), np.float32), (10, 10), {}, 0.3)) == 0
