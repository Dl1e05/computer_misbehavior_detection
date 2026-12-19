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
