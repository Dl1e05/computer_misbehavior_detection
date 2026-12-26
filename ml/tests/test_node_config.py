"""Узел в составе системы (scripts/run_node.py, корневой compose): конфиг и переключатель устройства."""
import importlib.util
from pathlib import Path

import yaml

from vision.events.schema import is_agreed
from vision.rules import RULES

ROOT = Path(__file__).resolve().parents[1]


def _run_node():
    spec = importlib.util.spec_from_file_location("run_node", ROOT / "scripts" / "run_node.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # под pytest __name__ != "__main__": перезапуска с RTSP-опцией нет
    return mod


def test_backend_rules_send_only_types_be_accepts():
    # Тип, которого нет в BE (например, smoke до миграции enum), ушёл бы в dead letters.
    rules = yaml.safe_load((ROOT / "configs" / "cameras.yaml").read_text(encoding="utf-8"))["backend_rules"]
    assert rules
    for name in rules:
        assert name in RULES, name
        assert is_agreed(RULES[name].incident_type), name


def test_backend_section_has_api_and_media():
    be = yaml.safe_load((ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))["backend"]
    assert be["api_url"].endswith("/api/v1")
    assert be["media_url"].startswith("rtsp://")
    assert be["token_env"] == "ML_SERVICE_TOKEN"


def test_ml_device_cpu_turns_off_half():
    app = {"detector": {"device": 0, "half": True}, "pose": {"device": 0, "half": True},
           "fire": {"device": 0, "half": True}, "face": {"device": 0}}
    _run_node().apply_device(app, "cpu")
    assert all(app[s]["device"] == "cpu" for s in app)
    assert not any(app[s].get("half") for s in app)


def test_ml_device_empty_keeps_config():
    app = {"detector": {"device": 0, "half": True}}
    _run_node().apply_device(app, "")
    assert app == {"detector": {"device": 0, "half": True}}


def test_ml_device_gpu_index():
    app = {"detector": {"device": 0, "half": True}}
    _run_node().apply_device(app, "1")
    assert app["detector"] == {"device": 1, "half": True}


def test_backend_rules_versions_in_events():
    from vision.events.builder import ModelVersions
    app = yaml.safe_load((ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
    rules = yaml.safe_load((ROOT / "configs" / "cameras.yaml").read_text(encoding="utf-8"))["backend_rules"]
    _run_node().apply_rule_versions(app)
    v = ModelVersions(app["versions"])
    assert "fall_model" in rules and "fall" not in rules           # два правила падения сразу дали бы двойные события
    assert v.for_incident("fight", {"persons", "poses"}).endswith("/fight-m2m3-1.2.1-exp")
    assert v.for_incident("fall", {"persons", "poses"}).endswith("/fall-gru-v5a-exp")


def test_next_rules_are_only_types_be_does_not_take_yet():
    cams = yaml.safe_load((ROOT / "configs" / "cameras.yaml").read_text(encoding="utf-8"))
    nxt = cams["backend_rules_next"]
    assert nxt and all(not is_agreed(RULES[n].incident_type) for n in nxt)
    mod = _run_node()
    assert mod.backend_rules(cams, False) == cams["backend_rules"]
    assert set(mod.backend_rules(cams, True)) == set(cams["backend_rules"]) | set(nxt)
    app = yaml.safe_load((ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
    assert app["backend"]["next_rules"] is False and app["mqtt"]["send_proposed"] is False


def test_next_events_go_to_their_own_log(tmp_path):
    from datetime import datetime, timezone

    from vision.events.builder import event_from_detection
    from vision.rules.base import Detection

    def event(kind):
        return event_from_detection(Detection(kind, "detection", "cam-01", datetime.now(timezone.utc), 0.8,
                                              bbox=(0.1, 0.1, 0.2, 0.2)), "ml-node-1-20261219T000000Z-ab12", "ml-test")

    log = tmp_path / "data" / "next.jsonl"
    on_event = _run_node().event_logger(log)
    on_event(event("fire"))
    assert not log.exists()
    on_event(event("smoke"))
    assert log.read_text(encoding="utf-8").count("smoke") == 1


# ---------- зоны из BE ----------

A, B = "7b0f9a52-5a7c-4b0e-9c53-0d6f2f9f0a01", "7b0f9a52-5a7c-4b0e-9c53-0d6f2f9f0a02"
SQUARE = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]


def answer(*zones, cameras=("cam-01", "cam-02")):
    return {"cameras": [{"camera_id": c, "name": c} for c in cameras],
            "zones": [{"zone_id": i, "camera_id": c, "polygon": p, "version": v, "active": True, "name": "Склад"}
                      for i, c, p, v in zones]}


def test_zones_from_backend_and_a_bad_one_does_not_drop_the_rest():
    from vision.sources.registry import parse_snapshot
    bow = [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]]                 # самопересечение
    s = parse_snapshot(answer((A, "cam-01", SQUARE, 3), (B, "cam-02", bow, 1), ("zone-1", "cam-01", SQUARE, 1)))
    assert s.cameras == ("cam-01", "cam-02") and list(s.zones) == [A]
    assert s.zones[A].version == 3 and s.zones[A].contains(0.5, 0.5)
    assert s == parse_snapshot(answer((A, "cam-01", SQUARE, 3)))           # ничего не изменилось — снимки равны
    assert s != parse_snapshot(answer((A, "cam-01", SQUARE, 4)))


def test_new_zones_reach_rules_without_rebuilding():
    from types import SimpleNamespace

    from vision.rules import build_rules
    from vision.runtime.pipeline import Pipeline
    from vision.sources.registry import parse_snapshot
    cfg = {"zone_intrusion": {}, "loitering": {}, "crowding": {"zones": []}}
    rules = build_rules("cam-01", cfg, {})
    pipe = SimpleNamespace(cams=[{"id": "cam-01", "rules": cfg}], rules={"cam-01": rules})
    pipe._rule_cfg = lambda cid, r: Pipeline._rule_cfg(pipe, cid, r)
    Pipeline.set_zones(pipe, parse_snapshot(answer((A, "cam-01", SQUARE, 1), (B, "cam-02", SQUARE, 1))).zones)
    assert [list(r.zones) for r in rules] == [[A], [A], []]                # чужая камера и явный список — не трогаем
    Pipeline.set_zones(pipe, {})
    assert not rules[0].zones


# ---------- детектор предметов (OBJECTS_V1.md) ----------

def test_ml_device_cpu_covers_object_detector():
    app = yaml.safe_load((ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
    _run_node().apply_device(app, "cpu")
    assert app["objects"]["device"] == "cpu" and app["objects"]["half"] is False


def test_object_rules_use_classes_the_detector_gives():
    """Класс, которого детектор не отдаёт (backpack вместо bag), молча выключил бы правило для этих вещей."""
    from vision.inference.objects import ObjectDetector
    cfg = yaml.safe_load((ROOT / "configs" / "cameras.yaml").read_text(encoding="utf-8"))
    known = set(ObjectDetector.names.values())
    blocks = [c.get("rules") or {} for c in cfg["cameras"]] + [cfg["backend_rules"], cfg["backend_rules_next"]]
    used = [r[n] for r in blocks for n in ("abandoned_object", "object_taken", "property_taken") if n in r]
    assert used and all(p.get("classes") and set(p["classes"]) <= known for p in used)
    assert not {"abandoned_object", "object_taken", "property_taken", "camera_tampering"} & set(cfg["backend_rules"])


def test_metrics_do_not_grow_forever():
    from vision.runtime import pipeline as pl
    m = pl.Metrics()
    for x in (m.batch_size, m.det_ms, m.pose_ms, m.fire_ms, m.object_ms, m.analytics_ms, m.latency_ms):
        assert x.maxlen == pl.METRICS_KEEP


def _face_pipeline(shared=None):
    from types import SimpleNamespace

    from vision.runtime.pipeline import Pipeline
    p = object.__new__(Pipeline)
    p.app, p.root = {"face": {}, "tracker": {}}, ROOT
    p.rules = {"cam-01": [SimpleNamespace(incident_type="fight")]}
    p.status = SimpleNamespace(set_rule=lambda *a: None)
    p.sources, p.trackers = ["src"], {"cam-01": "tracker"}
    p._init_faces(True, shared)
    return p


def test_camera_change_keeps_face_model_and_forgets_people(monkeypatch):
    # сменили камеры в интерфейсе: модель лиц та же, кропы людей из прежнего конвейера в памяти не остаются
    from types import SimpleNamespace

    from vision.face.face_service import FaceService
    made = []
    monkeypatch.setattr(FaceService, "from_config",
                        classmethod(lambda cls, cfg: made.append(1) or SimpleNamespace(model_version="v")))
    old = _face_pipeline()
    assert old.collectors
    old.release()
    assert not (old.collectors or old.rules or old.trackers or old.sources)
    new = _face_pipeline(old)
    assert new.face_service is old.face_service and new.collectors and len(made) == 1


def test_floor_rule_only_on_corridor_cameras():
    from vision.events.builder import ModelVersions
    from vision.sources.registry import Snapshot, cameras_from
    cfg = yaml.safe_load((ROOT / "configs" / "cameras.yaml").read_text(encoding="utf-8"))
    mod = _run_node()
    extra = mod.corridor_rules(cfg)
    assert all("fall_model" not in extra.get(c, {}) for c in ("cam-fall", "cam-fight", "cam-hall"))     # классы (cam-fight — с 26.12) и холл с диванами
    cams = {c["id"]: c["rules"] for c in cameras_from(Snapshot(("cam-corridor", "cam-fall", "cam-fight", "cam-new", "cam-zone")),
                                                      cfg["backend_rules"], "rtsp://x", extra=extra)}
    assert cams["cam-fall"] == cams["cam-new"] == cfg["backend_rules"]
    assert cams["cam-fight"]["fall_model"] == cfg["backend_rules"]["fall_model"]
    for c in ("cam-corridor", "cam-zone"):
        assert cams[c]["fall_model"]["floor"]["after_s"] == 5
        assert {**cams[c]["fall_model"], "floor": None} == {**cfg["backend_rules"]["fall_model"], "floor": None}
        assert {k: v for k, v in cams[c].items() if k != "fall_model"} == {k: v for k, v in cfg["backend_rules"].items() if k != "fall_model"}
    app = yaml.safe_load((ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
    mod.apply_rule_versions(app)
    assert ModelVersions(app["versions"]).for_incident("fall_floor", {"persons", "poses"}).endswith("/fall-floor-0.1.0-exp")


def test_theft_rule_only_on_demo_camera():
    from vision.sources.registry import Snapshot, cameras_from
    cfg = yaml.safe_load((ROOT / "configs" / "cameras.yaml").read_text(encoding="utf-8"))
    own = cfg["backend_camera_rules"]
    assert set(own) == {"cam-theft"} and own["cam-theft"] == {"object_taken": {**cfg["backend_rules_next"]["object_taken"], "repeat_s": 40}}
    app = yaml.safe_load((ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
    assert app["mqtt"]["send_types"] == ["object_taken"]                       # остальные новые типы BE не принимает
    cams = {c["id"]: c["rules"] for c in cameras_from(Snapshot(("cam-hall", "cam-theft")), cfg["backend_rules"], "rtsp://x", own=own)}
    assert cams["cam-hall"] == cfg["backend_rules"]
    assert cams["cam-theft"] == {**cfg["backend_rules"], **own["cam-theft"]}
    both = cameras_from(Snapshot(("cam-theft",)), {"object_taken": {"known_s": 1}}, "rtsp://x", own=own)
    assert both[0]["rules"]["object_taken"] == {"known_s": 1}                  # общее правило важнее, второго не будет


def test_backend_camera_params_change_only_that_camera():
    """Демо-камера драки: своя пауза между тревогами, остальные параметры и камеры — как в backend_rules."""
    from vision.sources.registry import Snapshot, cameras_from
    cfg = yaml.safe_load((ROOT / "configs" / "cameras.yaml").read_text(encoding="utf-8"))
    extra = _run_node().corridor_rules(cfg)
    snap = Snapshot(("cam-fight", "cam-hall", "cam-zone"), {})
    cams = {c["id"]: c["rules"] for c in cameras_from(snap, cfg["backend_rules"], "rtsp://x", extra=extra)}
    assert cams["cam-fight"]["fight"] == {**cfg["backend_rules"]["fight"], "repeat_s": 40}
    assert cams["cam-hall"] == cfg["backend_rules"] and cams["cam-hall"]["fight"]["repeat_s"] == 300
    assert "floor" in cams["cam-zone"]["fall_model"]                        # коридоры работают как раньше


def test_backend_camera_params_on_top_of_corridor():
    cfg = {"backend_corridors": ["a"], "backend_corridor_rules": {"fall_model": {"floor": 1}},
           "backend_camera_params": {"a": {"fall_model": {"repeat_s": 5}, "fight": {"repeat_s": 6}}, "b": {"fight": {"repeat_s": 7}}}}
    assert _run_node().corridor_rules(cfg) == {"a": {"fall_model": {"floor": 1, "repeat_s": 5}, "fight": {"repeat_s": 6}},
                                               "b": {"fight": {"repeat_s": 7}}}
    assert cfg["backend_corridor_rules"] == {"fall_model": {"floor": 1}}
