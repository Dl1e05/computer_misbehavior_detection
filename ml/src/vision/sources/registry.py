"""Камеры из BE: GET /api/v1/ml/cameras-zones (токен ML_SERVICE_TOKEN).

Так узел работает вместе с BE и фронтом:
- какие камеры обрабатывать — решает администратор в интерфейсе (камера включена в BE);
- видео узел берёт у медиасервера по коду камеры (rtsp://<mediamtx>:8554/<camera_id>) —
  тот же поток, что показывает фронт;
- правила одинаковые для всех камер — backend_rules в cameras.yaml (огонь, драка, падение, вход в зону);
  тип места BE не сообщает, поэтому коридоры перечислены там же (backend_corridors) и получают добавку к параметрам;
- зоны рисует администратор в интерфейсе: активные зоны приходят вместе с камерами, с версиями.
  Поправили только зоны — узел обновляет их на ходу, конвейер не пересобирается.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from vision.analytics.zones import Zone, is_uuid
from vision.sources.video_source import is_live

log = logging.getLogger("registry")

ENDPOINT = "/ml/cameras-zones"
_ID = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")      # как Id в контракте событий


class RegistryError(Exception):
    """BE недоступен или отказал; узел повторит позже."""


@dataclass(frozen=True)
class Snapshot:
    cameras: tuple[str, ...]                        # коды включённых камер, по порядку
    zones: dict[str, Zone] = field(default_factory=dict)   # {zone_id: зона} этих камер


def parse_snapshot(data: dict) -> Snapshot:
    """Ответ BE -> коды камер и зоны. Что не пройдёт в событие, пропускается с предупреждением:
    одна кривая зона не должна оставить без охраны остальные."""
    codes = []
    for cam in data.get("cameras", []):
        cid = str(cam.get("camera_id", ""))
        if _ID.match(cid):
            codes.append(cid)
        else:
            log.warning("камера '%s' пропущена: код не подходит для camera_id события", cid)
    zones: dict[str, Zone] = {}
    for z in data.get("zones", []):
        try:
            if not is_uuid(z["zone_id"]):
                raise ValueError("zone_id — не UUID")
            zone = Zone(str(z["zone_id"]), str(z["camera_id"]), z["polygon"], version=int(z["version"]),
                        active=bool(z.get("active", True)), schedule=z.get("schedule"), tz=z.get("timezone"),
                        name=z.get("name"))
        except (KeyError, TypeError, ValueError) as e:
            log.warning("зона '%s' (%s) пропущена: %s", z.get("name"), z.get("zone_id"), e)
            continue
        if zone.active and zone.camera_id in codes:
            zones[zone.zone_id] = zone
    return Snapshot(tuple(sorted(set(codes))), zones)


class BackendRegistry:
    def __init__(self, api_url: str, token: str, timeout_s: float = 5.0):
        if not token:
            raise RegistryError("нет ML_SERVICE_TOKEN: без него BE не отдаст список камер")
        self.url = api_url.rstrip("/") + ENDPOINT
        self.token = token
        self.timeout_s = timeout_s

    def fetch(self) -> Snapshot:
        req = urllib.request.Request(self.url, headers={"Authorization": f"Bearer {self.token}",
                                                        "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            hint = " (ML_SERVICE_TOKEN должен совпадать с BE)" if e.code in (401, 403) else ""
            raise RegistryError(f"{self.url}: HTTP {e.code}{hint}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RegistryError(f"{self.url}: нет связи ({getattr(e, 'reason', e)})") from e
        except json.JSONDecodeError as e:
            raise RegistryError(f"{self.url}: ответ не JSON") from e
        return parse_snapshot(data)


def cameras_from(snap: Snapshot, rules: dict, media_url: str, process_fps: float = 8,
                 extra: dict[str, dict] | None = None, own: dict[str, dict] | None = None) -> list[dict]:
    """Коды камер BE -> камеры для Pipeline: поток медиасервера по коду, одни правила на всех.

    extra: {код: {правило: {параметр: значение}}} — добавка к правилам этой камеры (коридоры).
    own: {код: {правило: параметры}} — правила, которые есть только у этой камеры (демо-камера кражи).
    """
    out = []
    for cid in snap.cameras:
        source = f"{media_url.rstrip('/')}/{cid}"
        # media_url — папка с роликами по кодам камер (демо без RTSP): файл идёт по кругу
        out.append({"id": cid, "source": source, "process_fps": process_fps, "loop": not is_live(source),
                    "rules": copy.deepcopy(rules)})
        for name, params in ((extra or {}).get(cid) or {}).items():
            if name in rules:                       # только уточнить включённое правило, не включить новое
                out[-1]["rules"][name] = {**(out[-1]["rules"][name] or {}), **copy.deepcopy(params)}
        for name, params in ((own or {}).get(cid) or {}).items():
            out[-1]["rules"].setdefault(name, copy.deepcopy(params) or {})
    return out
