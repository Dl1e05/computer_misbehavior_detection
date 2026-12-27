"""HTTP эфира (шлюз стенда, frontend/nginx, отдаёт его как /live/). Только стандартная библиотека.

    GET /live/cameras/<код>                    модели камеры, доступны ли имена, что можно этому пользователю
    PUT /live/cameras/<код>/models/<модель>    {"on": true|false} — право cameras.manage (администратор)
    GET /live/cameras/<код>/stream?names=1     поток JSON-строк: state, frame, ping

Вход и права проверяет BE: токен пользователя узел предъявляет в GET /auth/me и помнит ответ AUTH_TTL_S.
Открытый эфир перепроверяется так же: вышел из системы — эфир закрылся.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from vision.live.hub import LiveHub

log = logging.getLogger("live")
AUTH_TTL_S, PING_S, MAX_STREAMS, MAX_BODY = 30.0, 2.0, 32, 1024
VIEW, MANAGE, NAMES = "cameras.view", "cameras.manage", "identification.candidate.view"
_PATH = re.compile(r"^/live/cameras/([A-Za-z0-9_.\-]{1,64})(?:/(stream)|/models/([a-z0-9_]{1,64}))?$")


class HttpError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass(frozen=True)
class User:
    login: str
    permissions: frozenset


class BackendAuth:
    """Токен -> пользователь. В памяти держим только хэш токена."""

    def __init__(self, api_url: str, timeout_s: float = 5.0, ttl_s: float = AUTH_TTL_S):
        self.url, self.timeout_s, self.ttl_s = api_url.rstrip("/") + "/auth/me", timeout_s, ttl_s
        self._known: dict[str, tuple[float, User]] = {}
        self._lock = threading.Lock()

    def user(self, token: str) -> User:
        key, now = hashlib.sha256(token.encode()).hexdigest(), time.monotonic()
        with self._lock:
            at, user = self._known.get(key, (0.0, None))
            if user is not None and now - at < self.ttl_s:
                return user
        user = self._ask(token)
        with self._lock:
            self._known = {k: v for k, v in self._known.items() if now - v[0] < self.ttl_s}
            self._known[key] = (now, user)
        return user

    def _ask(self, token: str) -> User:
        req = urllib.request.Request(self.url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read())
            return User(str(data["login"]), frozenset(data["permissions"]))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise HttpError(401, "UNAUTHORIZED", "Нужен вход") from e
            raise HttpError(503, "AUTH_UNAVAILABLE", "Сервер входа не отвечает") from e
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise HttpError(503, "AUTH_UNAVAILABLE", "Сервер входа не отвечает") from e


class LiveServer:
    def __init__(self, hub: LiveHub, auth, host: str = "127.0.0.1", port: int = 8090):
        self.hub, self.auth = hub, auth
        self.slots = threading.BoundedSemaphore(MAX_STREAMS)
        outer = self

        class Handler(_Handler):
            live = outer

        self.http = ThreadingHTTPServer((host, port), Handler)
        self.http.daemon_threads = True
        self.port = self.http.server_address[1]
        self._thread = threading.Thread(target=self.http.serve_forever, name="live", daemon=True)

    def start(self) -> "LiveServer":
        self._thread.start()
        log.info("эфир для интерфейса: %s:%d", *self.http.server_address[:2])
        return self

    def stop(self) -> None:
        self.hub.close()
        self.http.shutdown()
        self.http.server_close()


class _Handler(BaseHTTPRequestHandler):
    live: LiveServer
    timeout = 10                                    # завис или пропал зритель — не держим поток
    server_version, sys_version = "live", ""

    def log_message(self, *args) -> None:           # адреса запросов в лог узла не пишем
        pass

    def do_GET(self) -> None:
        self._handle(self._get)

    def do_PUT(self) -> None:
        self._handle(self._put)

    def _handle(self, work) -> None:
        self.started = False
        try:
            url = urlsplit(self.path)
            m = _PATH.match(url.path)
            user = self._user()                     # сначала вход: чужому не говорим, какие камеры есть
            if VIEW not in user.permissions:
                raise HttpError(403, "FORBIDDEN", "Нет доступа к камерам")
            if m is None or m[1] not in self.live.hub.cameras():
                raise HttpError(404, "NOT_FOUND", "Узел не обрабатывает эту камеру")
            work(user, m[1], m[2], m[3], parse_qs(url.query))
        except HttpError as e:
            if not self.started:
                self._json(e.status, {"error": {"code": e.code, "message": e.message}})
        except OSError:                             # зритель закрыл страницу
            self.close_connection = True

    def _user(self) -> User:
        kind, _, token = self.headers.get("Authorization", "").partition(" ")
        if kind.lower() != "bearer" or not token.strip():
            raise HttpError(401, "UNAUTHORIZED", "Нужен вход")
        return self.live.auth.user(token.strip())

    def _state(self, user: User, cid: str) -> dict:
        hub = self.live.hub
        names = hub.names_state(cid)
        if names["available"] and NAMES not in user.permissions:
            names = {"available": False, "reason": "Имена видят оператор и начальник охраны"}
        return {"t": "state", "camera": cid, "models": hub.models(cid), "names": names,
                "can_manage": MANAGE in user.permissions}

    def _get(self, user, cid, stream, model, query) -> None:
        if model:
            raise HttpError(405, "METHOD_NOT_ALLOWED", "Только PUT")
        if not stream:
            return self._json(200, self._state(user, cid))
        names = query.get("names") == ["1"]
        if names and not self._state(user, cid)["names"]["available"]:
            raise HttpError(403, "NAMES_UNAVAILABLE", self._state(user, cid)["names"]["reason"])
        if not self.live.slots.acquire(blocking=False):
            raise HttpError(503, "TOO_MANY_STREAMS", "Слишком много открытых эфиров")
        try:
            self._stream(user, cid, names)
        finally:
            self.live.slots.release()

    def _stream(self, user: User, cid: str, names: bool) -> None:
        hub = self.live.hub
        if names:
            hub.switches.note(user.login, cid, names=True)
        self.started = True
        self.send_response(200)
        self._headers("application/x-ndjson")
        with hub.watch(cid, names) as viewer:
            checked = time.monotonic()
            while not hub.closed:
                msg = viewer.next(PING_S) or {"t": "ping"}
                if cid not in hub.cameras():        # камеру убрали, пока ждали
                    return
                if msg["t"] == "state":
                    msg = self._state(user, cid)
                if time.monotonic() - checked >= AUTH_TTL_S:
                    user, checked = self._user(), time.monotonic()
                    if VIEW not in user.permissions or (names and not self._state(user, cid)["names"]["available"]):
                        return
                self.wfile.write(json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")

    def _put(self, user, cid, stream, model, query) -> None:
        if not model:
            raise HttpError(405, "METHOD_NOT_ALLOWED", "Только GET")
        if MANAGE not in user.permissions:
            raise HttpError(403, "FORBIDDEN", "Модели переключает администратор")
        try:
            size = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(size)) if 0 < size <= MAX_BODY else None
            on = body["on"]
        except (ValueError, KeyError, TypeError):
            on = None
        if not isinstance(on, bool):
            raise HttpError(422, "BAD_BODY", 'Нужно {"on": true} или {"on": false}')
        row = next((x for x in self.live.hub.models(cid) if x["id"] == model), None)
        if row is None:
            raise HttpError(404, "NOT_FOUND", "У камеры нет такой модели")
        if not row["available"]:
            raise HttpError(409, "MODEL_UNAVAILABLE", row["reason"] or "Модель недоступна")
        try:
            self.live.hub.switch(cid, model, on, user.login)
        except OSError as e:
            log.error("переключатель не сохранён: %s", e)
            raise HttpError(500, "NOT_SAVED", "Не удалось сохранить") from e
        self._json(200, self._state(user, cid))

    def _headers(self, content_type: str) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self._headers("application/json; charset=utf-8")
        self.wfile.write(data)
