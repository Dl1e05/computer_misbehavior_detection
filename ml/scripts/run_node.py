"""Узел ML в составе системы: камеры из BE -> видео с MediaMTX -> огонь, драка, падение, вход в зону -> MQTT -> BE -> фронт.

    python scripts/run_node.py                 # всё из app.yaml (backend, mqtt) и ml/.env
    docker compose --profile ml up -d          # то же в контейнере (корневой compose.yaml, нужна NVIDIA)
    python scripts/run_node.py --no-faces      # без лиц участников

Нужно: запущенные BE (API, обработчик событий), брокер MQTT и MediaMTX (корневой compose.yaml); в интерфейсе
(Камеры) — камера с кодом, под которым MediaMTX отдаёт поток (cam-01 -> rtsp://.../cam-01).
Секреты — в ml/.env (шаблон ml/.env.example). Отдельное окно с видео не открывается:
видео и инциденты смотрим во фронте.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

# RTSP по TCP: по UDP RTP-пакеты не проходят через проброс портов Docker и NAT и теряются на Wi-Fi.
# OpenCV (FFmpeg) на Windows видит эту переменную, только если она была при старте процесса, —
# поэтому без неё узел один раз перезапускает себя с ней. Своё значение — задать до запуска.
RTSP_OPTIONS = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
if __name__ == "__main__" and RTSP_OPTIONS not in os.environ:
    child = subprocess.Popen([sys.executable, *sys.argv], env={**os.environ, RTSP_OPTIONS: "rtsp_transport;tcp"})
    while True:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:          # Ctrl+C получает и дочерний процесс: ждём, пока он закроется
            continue

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.events.schema import is_agreed  # noqa: E402
from vision.runtime.node import Node  # noqa: E402
from vision.sources.registry import BackendRegistry, RegistryError  # noqa: E402


def load_env(path: Path) -> None:
    """KEY=VALUE из ml/.env; переменные, уже заданные в окружении, не трогаем."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8")) or {}


def apply_device(app: dict, device: str) -> None:
    """ML_DEVICE=cpu (машина без NVIDIA) или номер GPU — для всех моделей сразу; пусто — как в app.yaml."""
    device = device.strip()
    if not device:
        return
    value: int | str = "cpu" if device.lower() == "cpu" else int(device)
    for section in ("detector", "pose", "fire", "face", "objects"):
        cfg = app.get(section)
        if isinstance(cfg, dict):
            cfg["device"] = value
            if value == "cpu" and "half" in cfg:
                cfg["half"] = False             # FP16 — только на GPU
    logging.info("устройство моделей: %s (ML_DEVICE)", value)


def log_event(e) -> None:
    logging.warning("EVENT %s", e.to_bytes().decode("utf-8"))


def backend_rules(cams_cfg: dict, next_rules: bool) -> dict:
    """Правила камер BE: согласованные типы и, если включено, будущие (они не уходят в MQTT)."""
    rules = dict(cams_cfg.get("backend_rules") or {})
    if next_rules:
        rules.update(cams_cfg.get("backend_rules_next") or {})
    return rules


def corridor_rules(cams_cfg: dict) -> dict[str, dict]:
    """{код камеры: добавка к её правилам} — коридоры (backend_corridors, backend_corridor_rules) и свои параметры
    отдельных камер (backend_camera_params), они важнее."""
    out = {str(c): dict(cams_cfg.get("backend_corridor_rules") or {}) for c in cams_cfg.get("backend_corridors") or []}
    for c, rules in (cams_cfg.get("backend_camera_params") or {}).items():
        cam = out.setdefault(str(c), {})
        for name, params in (rules or {}).items():
            cam[name] = {**(cam.get(name) or {}), **(params or {})}
    return out


def apply_rule_versions(app: dict) -> None:
    """Версии правил backend_rules -> model_version событий (у камер cameras.yaml правила могут быть старее)."""
    rules = app.setdefault("versions", {}).setdefault("rules", {})
    rules.update((app.get("backend") or {}).get("rule_versions") or {})


def event_logger(next_log: Path):
    """Все события — в лог; типы, которых BE ещё не принимает, — ещё и в свой журнал."""
    def on_event(e) -> None:
        log_event(e)
        if not is_agreed(e.incident_type):
            next_log.parent.mkdir(parents=True, exist_ok=True)
            with next_log.open("ab") as f:
                f.write(e.to_bytes() + b"\n")
    return on_event


def load_names(cfg: dict):
    """Имена в эфире — демонстрация вне узла (scripts/live_names.py), только при live.names.enabled."""
    if not cfg.get("enabled"):
        return None, "Имена в эфире выключены: нужно согласие руководителя"
    try:
        from live_names import LiveNames
        return LiveNames.load(ROOT, cfg), ""
    except ImportError:
        return None, "Имена работают только у узла, запущенного без Docker"
    except (OSError, ValueError, KeyError) as e:
        logging.warning("имена в эфире недоступны: %s", e)
        return None, "Нет базы лиц или согласий"


def start_live(cfg: dict, api_url: str):
    """Эфир для интерфейса: (hub, server). Порт занят — узел работает без него."""
    if not cfg.get("enabled", True):
        return None, None
    from vision.live.hub import LiveHub
    from vision.live.server import BackendAuth, LiveServer
    from vision.live.switches import ModelSwitches

    names, reason = load_names(cfg.get("names") or {})
    folder = ROOT / cfg.get("storage", "data/live")
    hub = LiveHub(ModelSwitches(folder / "switches.json", folder / "journal.jsonl"), names, reason)
    host = os.getenv("ML_LIVE_HOST") or cfg.get("host", "127.0.0.1")
    port = int(os.getenv("ML_LIVE_PORT") or cfg.get("port", 8090))
    try:
        return hub, LiveServer(hub, BackendAuth(api_url), host, port).start()
    except OSError as e:
        logging.error("эфир для интерфейса не запущен (%s:%d): %s", host, port, e)
        return hub, None


def start_feedback(cfg: dict, api_url: str, token: str):
    """Обучение на решениях оператора (docs/FEEDBACK.md). Не запустилось — узел работает без него."""
    if not cfg.get("enabled", False):
        return None
    from vision.feedback.labels import BackendDecisions
    from vision.feedback.service import Feedback

    source = BackendDecisions(api_url, token, os.getenv("ML_FEEDBACK_LOGIN", ""), os.getenv("ML_FEEDBACK_PASSWORD", ""))
    try:
        return Feedback(cfg, ROOT, source).start()
    except Exception:
        logging.exception("обучение на решениях оператора не запущено")
        return None


def log_participant(p, reason: str | None = None) -> None:
    msg = json.loads(p.to_bytes())
    if msg.get("embedding"):
        msg["embedding"] = f"[{len(msg['embedding'])} чисел]"
    logging.info("PARTICIPANT %s%s", json.dumps(msg, ensure_ascii=False), f" ({reason})" if reason else "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-faces", action="store_true", help="не считать лица участников")
    p.add_argument("--no-mqtt", action="store_true", help="не отправлять в MQTT, только лог")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_env(ROOT / ".env")

    app = load_yaml("app.yaml")
    apply_device(app, os.getenv("ML_DEVICE", ""))
    apply_rule_versions(app)
    be = app.get("backend", {})
    import torch
    torch.set_num_threads(int(be.get("torch_threads", 4)))
    api_url = os.getenv("BACKEND_API_URL") or be.get("api_url", "http://localhost:8000/api/v1")
    media_url = os.getenv("MEDIA_RTSP_URL") or be.get("media_url", "rtsp://127.0.0.1:8554")
    mqtt = app.setdefault("mqtt", {})
    mqtt["host"] = os.getenv("MQTT_HOST") or mqtt.get("host", "localhost")
    mqtt["port"] = int(os.getenv("MQTT_PORT") or mqtt.get("port", 1883))
    next_rules = os.getenv("ML_NEXT_RULES", "").strip().lower() in ("1", "true", "yes") or bool(be.get("next_rules"))
    cams_cfg = load_yaml("cameras.yaml")
    rules = backend_rules(cams_cfg, next_rules)
    if not rules:
        p.error("нет backend_rules в configs/cameras.yaml")

    try:
        registry = BackendRegistry(api_url, os.getenv(be.get("token_env", "ML_SERVICE_TOKEN"), ""))
    except RegistryError as e:
        p.error(str(e))
    logging.info("BE %s, видео %s/<camera_id>, MQTT %s:%s", api_url, media_url, mqtt["host"], mqtt["port"])

    live, server = start_live(app.get("live") or {}, api_url)
    feedback = start_feedback(app.get("feedback") or {}, api_url, os.getenv(be.get("token_env", "ML_SERVICE_TOKEN"), ""))
    node = Node(app, ROOT, registry, rules, media_url=media_url, process_fps=be.get("process_fps", 8),
                poll_s=float(be.get("poll_s", 30)), faces=not args.no_faces, mqtt=not args.no_mqtt,
                on_event=event_logger(ROOT / be.get("next_log", "data/next_events.jsonl")), on_participant=log_participant,
                live=live, feedback=feedback, extra_rules=corridor_rules(cams_cfg),
                own_rules=cams_cfg.get("backend_camera_rules"))
    stop = threading.Event()
    try:
        node.run(stop)
    except KeyboardInterrupt:
        logging.info("остановка")
        stop.set()
    finally:
        if server is not None:
            server.stop()
        if feedback is not None:
            feedback.stop()


if __name__ == "__main__":
    main()
