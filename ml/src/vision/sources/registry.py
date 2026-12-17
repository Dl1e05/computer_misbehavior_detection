"""Камеры из BE: GET /api/v1/ml/cameras-zones (токен ML_SERVICE_TOKEN).

Так узел работает вместе с BE и фронтом:
- какие камеры обрабатывать — решает администратор в интерфейсе (камера включена в BE);
- видео узел берёт у медиасервера по коду камеры (rtsp://<mediamtx>:8554/<camera_id>) —
  тот же поток, что показывает фронт;
- правила одинаковые для всех камер — backend_rules в cameras.yaml (огонь, дым, драка, падение).

Зоны из ответа BE узел пока не читает: вход в зону не включён.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from vision.sources.video_source import is_live

log = logging.getLogger("registry")

ENDPOINT = "/ml/cameras-zones"
_ID = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")      # как Id в контракте событий


class RegistryError(Exception):
    """BE недоступен или отказал; узел повторит позже."""


@dataclass(frozen=True)
class Snapshot:
    cameras: tuple[str, ...]                        # коды включённых камер, по порядку


def parse_snapshot(data: dict) -> Snapshot:
    """Ответ BE -> коды камер. Код, который не пройдёт в событие, пропускается с предупреждением."""
    codes = []
    for cam in data.get("cameras", []):
        cid = str(cam.get("camera_id", ""))
        if _ID.match(cid):
            codes.append(cid)
        else:
            log.warning("камера '%s' пропущена: код не подходит для camera_id события", cid)
    return Snapshot(tuple(sorted(set(codes))))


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


def cameras_from(snap: Snapshot, rules: dict, media_url: str, process_fps: float = 8) -> list[dict]:
    """Коды камер BE -> камеры для Pipeline: поток медиасервера по коду, одни правила на всех."""
    out = []
    for cid in snap.cameras:
        source = f"{media_url.rstrip('/')}/{cid}"
        # media_url — папка с роликами по кодам камер (демо без RTSP): файл идёт по кругу
        out.append({"id": cid, "source": source, "process_fps": process_fps, "loop": not is_live(source),
                    "rules": copy.deepcopy(rules)})
    return out
