"""Проверка утечки: кэш эмбеддингов и чистые списки — без GPU и без настоящих картинок."""
from pathlib import Path

import numpy as np
import yaml

from vision.eval.leaks import EmbCache, check, clean_lists, embed_missing, nearest


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def test_cache_resumes_and_reads_back(tmp_path):
    c = EmbCache(tmp_path)
    calls = []

    def fake(ims):
        calls.append(len(ims))
        return np.stack([_unit(np.r_[im, np.zeros(511)]) for im in ims])

    items = [(f"k{i}", (lambda i=i: np.array([i + 1.0]))) for i in range(5)]
    embed_missing(c, items, embedder=fake, log=lambda m: None)
    embed_missing(EmbCache(tmp_path), items, embedder=fake, log=lambda m: None)   # второй раз — всё из кэша
    assert sum(calls) == 5
    assert np.allclose(EmbCache(tmp_path).get(["k3"])[0][0], 1.0, atol=1e-3)


def test_nearest_and_clean_lists(tmp_path):
    c = EmbCache(tmp_path / "cache")
    c.add(["ref", "same", "other"], np.stack([_unit([1, 0] + [0] * 510), _unit([0.99, 0.05] + [0] * 510),
                                               _unit([0, 1] + [0] * 510)]))
    best, arg = nearest(c, ["same", "other"], ["ref"])
    assert best[0] > 0.99 and best[1] < 0.1

    base = tmp_path / "ds"
    base.mkdir()
    a, b = base / "a.jpg", base / "b.jpg"
    (base / "train.txt").write_text(f"{a}\n{b}\n", encoding="utf-8")
    (base / "val.txt").write_text(f"{b}\n", encoding="utf-8")
    from vision.eval.leaks import Hit
    res = {"drop_cos": 0.85, "hits": {str((base / "train.txt").relative_to(tmp_path)): [Hit(str(a), 0.95, "ref")]}}
    cfg, dropped = clean_lists(res, tmp_path, tmp_path / "out", {"path": str(base), "train": "train.txt", "val": "val.txt"})
    assert dropped == 1
    assert Path(cfg["train"][0]).read_text(encoding="utf-8").split() == [str(b)]
    assert Path(cfg["val"][0]).read_text(encoding="utf-8").split() == [str(b)]


def test_check_finds_copy_of_test_image(tmp_path, monkeypatch):
    """Картинка train — копия картинки image-test -> утечка; другая картинка — нет."""
    import cv2

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "manifest.csv").write_text("video_id,file,source,license,task,label,group_id,duration_s,fps,"
                                                    "split,predefined_split,tags,crop,sha256\n", encoding="utf-8")
    ds = tmp_path / "ds"
    ds.mkdir()
    rng = np.random.default_rng(0)
    img_test, img_copy, img_other = (rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(3))
    img_copy[:] = img_test
    for n, im in (("t.jpg", img_test), ("copy.jpg", img_copy), ("other.jpg", img_other)):
        cv2.imwrite(str(ds / n), im)
    (ds / "test.txt").write_text(f"{ds / 't.jpg'}\n", encoding="utf-8")
    (ds / "train.txt").write_text(f"{ds / 'copy.jpg'}\n{ds / 'other.jpg'}\n", encoding="utf-8")
    (ds / "val.txt").write_text("", encoding="utf-8")
    y = tmp_path / "data.yaml"
    y.write_text(yaml.safe_dump({"path": "ds", "train": "train.txt", "val": "val.txt", "test": "test.txt"}), encoding="utf-8")

    def fake_embedder(ims):                                  # «эмбеддинг» = сами пиксели: копия совпадает точно
        return np.stack([_unit(cv2.resize(im, (16, 32)).astype(np.float32).ravel()[:512] - 127) for im in ims])

    import vision.eval.leaks as L
    monkeypatch.setattr(L, "Embedder", lambda: fake_embedder)
    res = check(y, tmp_path, "fire", 0.85, log=lambda m: None, image_test=True)
    assert not check(y, tmp_path, "fire", 0.85, log=lambda m: None)["hits"][str(Path("ds") / "train.txt")]
    hits = res["hits"][str(Path("ds") / "train.txt")]
    assert [Path(h.image).name for h in hits if h.cos >= 0.85] == ["copy.jpg"]
