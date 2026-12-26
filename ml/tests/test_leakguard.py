"""Сторож утечек: каждая утечка, которая у нас уже была, должна останавливать запуск. Без видеокарты и настоящих роликов."""
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import vision.eval.leakguard as G

REAL = Path(__file__).resolve().parents[1]


def fake_embedder(ims):
    """«Признаки» = сами пиксели: копия совпадает, чужая картинка — нет."""
    x = np.stack([cv2.resize(i, (16, 11)).astype(np.float32).ravel()[:512] - 127 for i in ims])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def ml(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ML", tmp_path)
    G.catalog.cache_clear()
    (tmp_path / "data/splits").mkdir(parents=True)
    (tmp_path / "data/splits/lineage.yaml").write_text("{}", encoding="utf-8")
    yield tmp_path
    G.catalog.cache_clear()


def img(ml, name, seed, quality=None):
    p = ml / f"data/raw/set/{name}"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), np.random.default_rng(seed).integers(0, 255, (11, 16, 3), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality] if quality else [])
    return p.relative_to(ml).as_posix()


def table(ml, name, rows):
    (ml / f"data/splits/{name}.csv").write_text("\n".join(["video_id,file,group,role", *(",".join(r) for r in rows)]) + "\n", encoding="utf-8")
    return f"data/splits/{name}.csv"


def book(ml, **models):
    (ml / "data/splits/lineage.yaml").write_text(yaml.safe_dump(models), encoding="utf-8")


def audit(ml, **kw):
    return G.audit("t", prints=G.Prints(ml / "p.sqlite", fake_embedder), log=lambda m: None, **kw)


def kinds(rep):
    return {h.kind for _, hs in rep.blocks for h in hs}


def test_clean_sets_pass(ml):
    a = table(ml, "a", [("v1", img(ml, "1.png", 1), "roomA", "")])
    b = table(ml, "b", [("v2", img(ml, "2.png", 2), "roomB", "")])
    assert audit(ml, train=[a], check=[b], kind="test").ok


def test_same_file_under_other_name(ml):
    f = img(ml, "1.png", 1)
    shutil.copy(ml / f, ml / "data/raw/set/copy.png")
    a, b = table(ml, "a", [("v1", f, "A", "")]), table(ml, "b", [("v2", "data/raw/set/copy.png", "B", "")])
    rep = audit(ml, train=[a], check=[b])
    assert not rep.ok and kinds(rep) == {G.SAME_FILE}
    assert rep.drop["train"] == {"v1"}


def test_same_room_or_person(ml):
    a, b = (table(ml, n, [(f"v{i}", img(ml, f"{i}.png", i), "room7", "")]) for n, i in (("a", 1), ("b", 2)))
    assert kinds(audit(ml, train=[a], check=[b])) == {G.SAME_GROUP}


def test_group_known_only_to_another_list(ml):
    """Комната записана в одном списке, а проверяем по другому, где её нет."""
    f1, f2 = img(ml, "1.png", 1), img(ml, "2.png", 2)
    table(ml, "rooms_videos", [("v1", f1, "room7", ""), ("v2", f2, "room7", "")])
    a, b = table(ml, "a", [("x1", f1, "", "")]), table(ml, "b", [("x2", f2, "", "")])
    assert kinds(audit(ml, train=[a], check=[b])) == {G.SAME_GROUP}


def test_recompressed_copy_found_by_frames(ml):
    a = table(ml, "a", [("v1", img(ml, "1.jpg", 1, 95), "A", "")])
    b = table(ml, "b", [("v2", img(ml, "2.jpg", 1, 85), "B", "")])
    assert kinds(audit(ml, train=[a], check=[b])) == {G.SIMILAR}
    (ml / "data/splits/leak_reviewed.csv").write_text("a,b,note\nv2,v1,смотрели: разные места\n", encoding="utf-8")
    assert audit(ml, train=[a], check=[b]).ok


def test_leak_through_grandparent(ml):
    """Как у K: сама модель чистая, но её основа училась на записи из проверки. Чистим проверку: основу не переучить."""
    f = img(ml, "1.png", 1)
    old, new = table(ml, "old", [("v1", f, "A", "")]), table(ml, "new", [("v3", img(ml, "3.png", 3), "C", "")])
    dev = table(ml, "dev", [("v1", f, "A", ""), ("v2", img(ml, "2.png", 2), "B", "")])
    book(ml, base={"saw": [old]}, mid={"parents": ["base"]})
    rep = audit(ml, train=[new], select=[dev], parents=["mid"])
    assert not rep.ok and rep.drop["select"] == {"v1"} and not rep.drop["train"]


def test_threshold_chosen_on_check(ml):
    a, b = table(ml, "a", [("v1", img(ml, "1.png", 1), "A", "")]), table(ml, "b", [("v2", img(ml, "2.png", 2), "B", "")])
    assert not audit(ml, train=[a], select=[b], check=[b]).ok
    book(ml, m={"saw": [a], "chose": [b]})
    assert not audit(ml, parents=["m"], check=[b]).ok


def test_unknown_model_typo_and_missing_file_block(ml):
    b = table(ml, "b", [("v2", img(ml, "2.png", 2), "B", "")])
    with pytest.raises(G.LeakError, match="lineage"):
        audit(ml, parents=["нет такой"], check=[b])
    with pytest.raises(G.LeakError, match="не нашлось"):
        audit(ml, train=["data/splits/b.csv[role=trian]"], check=[b])
    gone = table(ml, "gone", [("v9", "data/raw/set/deleted.mp4", "Z", "")])
    assert not audit(ml, train=[gone], check=[b]).ok
    rep = audit(ml, train=[gone], check=[b], accept_lost="ролики удалены 15.12")
    assert rep.ok and any("удалены" in u for u in rep.unknown)


def test_test_set_is_spent_once(ml):
    a, b = table(ml, "a", [("v1", img(ml, "1.png", 1), "A", "")]), table(ml, "b", [("v2", img(ml, "2.png", 2), "B", "")])
    assert audit(ml, train=[a], check=[b], kind="test").ok
    G.spend("test_b", b, "m1")
    assert not audit(ml, train=[a], check=[b], kind="test").ok
    dev = audit(ml, train=[a], check=[b], kind="dev")
    assert dev.ok and any("потраченный" in n for n in dev.notes)


def test_run_blocks_leak_and_spends_test_before_start(ml, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("leak_guard_cli", REAL / "scripts/leak_guard.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(G, "Prints", lambda P=G.Prints: P(ml / "p.sqlite", fake_embedder))
    started = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, cwd: started.append([r["name"] for r in G.spent()]) or 0)
    a, b = table(ml, "a", [("v1", img(ml, "1.png", 1), "A", "")]), table(ml, "b", [("v2", img(ml, "2.png", 2), "B", "")])
    (ml / "plan.yaml").write_text(yaml.safe_dump({"name": "x", "kind": "test", "train": a, "check": b}), encoding="utf-8")
    run = lambda: cli.cmd_run(cli.argparse.Namespace(plan=ml / "plan.yaml", command=["--", "train"]))  # noqa: E731
    assert run() == 0 and started == [["x"]]                  # записан потраченным ещё до старта команды
    with pytest.raises(G.LeakError, match="потраченный"):
        run()
    assert len(started) == 1


def test_guard_raises_and_writes_what_to_drop(ml):
    a = table(ml, "a", [("v1", img(ml, "1.png", 1), "A", "")])
    with pytest.raises(G.LeakError, match="НЕЛЬЗЯ"):
        G.guard("bad", train=[a], check=[a], prints=G.Prints(ml / "p.sqlite", fake_embedder))
    assert (ml / "reports/leaks/guard/bad/drop_train.txt").read_text(encoding="utf-8").split() == ["v1"]


def test_split_keeps_chain_together(ml):
    """v1~v2 по комнате, v2~v3 по кадрам: все трое в одной части, и сторож с таким делением согласен."""
    rows = [("v1", img(ml, "1.jpg", 1), "A", ""), ("v2", img(ml, "2.jpg", 2, 95), "A", ""), ("v3", img(ml, "3.jpg", 2, 85), "B", "")]
    rows += [(f"w{i}", img(ml, f"w{i}.jpg", 10 + i), f"W{i}", "") for i in range(5)]
    clips = G.resolve(table(ml, "all", rows))
    part, chunks = G.split(clips, 2, G.Prints(ml / "p.sqlite", fake_embedder), log=lambda m: None)
    assert part["v1"] == part["v2"] == part["v3"] and set(chunks[0]) == {"v1", "v2", "v3"}
    assert set(part.values()) == {0, 1}
    half = [[c for c in clips if part[c.id] == k] for k in (0, 1)]
    assert audit(ml, train=half[0], check=half[1]).ok


# ---------- чтобы про сторожа нельзя было забыть ----------

OLD = {"fall/train_model.py", "fall/train_v5.py", "fall/video_v5.py", "fall/train_safer.py", "fall/train_v8.py", "fight/train_clean.py",
       "fight/train_j2.py", "fight/train_k2.py", "fight/train_head.py", "fight/train_j.py", "fight/train_skeleton.py",
       "fight/train_temporal.py", "fight/train_video.py", "fight/vjepa_pilot.py", "fire/train.py", "fire/v8/train_cls.py", "fire/v9/train.py", "objects/train.py",
       "strike/train.py", "theft/train.py"}         # написаны до сторожа (25.12.2026); переучивать — через leak_guard.py run. Список не пополнять


def test_new_training_scripts_call_guard():
    bad = []
    for p in (REAL / "training").rglob("*.py"):
        src, name = p.read_text(encoding="utf-8"), p.relative_to(REAL / "training").as_posix()
        learns = p.name.startswith("train") or re.search(r"optimizer|\.fit\(|\.train\([^)]", src)     # или берёт чужую функцию обучения
        if name not in OLD and learns and "leakguard" not in src:
            bad.append(name)
    assert not bad, f"обучение без сторожа утечек (vision.eval.leakguard.guard): {bad}"


def test_weights_in_config_have_lineage():
    book_ = yaml.safe_load((REAL / "data/splits/lineage.yaml").read_text(encoding="utf-8"))
    known = {f for m in book_.values() for f in m.get("files") or []}
    text = "".join((REAL / f"configs/{f}.yaml").read_text(encoding="utf-8") for f in ("app", "cameras"))
    used = set(re.findall(r"weights/[\w./-]+\.pt", text))
    assert used and not used - known, f"весов нет в data/splits/lineage.yaml: {used - known}"
    assert all(p in book_ for m in book_.values() for p in m.get("parents") or [])
