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
