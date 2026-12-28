"""Откуда берутся решения оператора.

1. GET /ml/decisions?since=<UTC> — метод BE (docs/FEEDBACK.md): токен ML, решения сразу по event_id, по страницам (next_cursor).
2. Если BE его не знает (404, старый BE) — лента GET /incidents под учётной записью оператора (ML_FEEDBACK_LOGIN / ML_FEEDBACK_PASSWORD в .env):
   event_id там нет, поэтому ищем по камере, типу и времени. Только чтение.
«Не подтверждено» (таймер) — не решение человека, не берём.
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlencode

log = logging.getLogger("feedback")
REAL = {"CONFIRMED": True, "CLOSED": True, "FALSE_ALARM": False}         # CLOSED бывает только после CONFIRMED
PAGES = 50


class SourceError(Exception):
    """BE недоступен или отказал; попробуем в следующий раз."""


@dataclass(frozen=True)
class Decision:
    real: bool
    event_id: str | None = None
    camera_id: str = ""
    incident_type: str = ""
    occurred_at: float = 0.0
    source: str = "be"


def _ts(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


class BackendDecisions:
    def __init__(self, api_url: str, token: str, login: str = "", password: str = "", timeout_s: float = 5.0):
        self.api, self.token, self.login, self.password, self.timeout_s = api_url.rstrip("/"), token, login, password, timeout_s
        self._endpoint, self._session, self._told = True, None, False
        self._resume: str | None = None        # где остановились, если страниц было больше PAGES

    def fetch(self, since: float) -> list[Decision]:
        """Решения, принятые не раньше since (/ml/decisions); в ленте старого BE — инциденты не раньше since."""
        start = datetime.fromtimestamp(since, timezone.utc).isoformat()
        if self._endpoint and self.token:
            try:
                return self._decisions(start)
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise SourceError(f"/ml/decisions: HTTP {e.code}") from e
                self._endpoint = False
        if self.login and self.password:
            return self._feed(start)
        if not self._told:
            log.warning("решений оператора нет: BE не отдаёт /ml/decisions, а ML_FEEDBACK_LOGIN не задан — только копим тревоги")
            self._told = True
        return []

    def _decisions(self, start: str) -> list[Decision]:
        """Страницы /ml/decisions (BE отдаёт не больше limit за раз), не больше PAGES за опрос.

        Не дочитали — следующий опрос продолжит с того же места, а не начнёт сначала: BE отдаёт решения по времени,
        новые всегда в конце, так что иначе при большом списке до них не дойти никогда."""
        out, cursor = [], self._resume
        self._resume = None                    # ошибка ниже — следующий опрос начнёт сначала
        for _ in range(PAGES):
            query = {"since": start, "limit": "200"} | ({"cursor": cursor} if cursor else {})
            data = self._get("/ml/decisions?" + urlencode(query), self.token)
            out += [Decision(REAL[i["status"]], str(i["event_id"]))
                    for i in data["items"] if i["status"] in REAL]
            cursor = data.get("next_cursor")
            if not cursor:
                return out
        self._resume = cursor
        log.warning("решений оператора больше %d страниц: дочитаем в следующий опрос", PAGES)
        return out

    def _feed(self, start: str) -> list[Decision]:
        out, cursor = [], None
        query = [("status", s) for s in REAL] + [("from", start), ("limit", "100")]
        for _ in range(PAGES):
            page = self._as_operator("/incidents?" + urlencode(query + ([("cursor", cursor)] if cursor else [])))
            out += [Decision(REAL[i["status"]], None, i["camera"]["code"], i["incident_type"], _ts(i["occurred_at"]), source="лента")
                    for i in page["items"] if i["status"] in REAL]
            cursor = page.get("next_cursor")
            if not cursor:
                break
        return out

    def _as_operator(self, path: str) -> dict:
        for fresh in (False, True):
            if self._session is None:
                body = json.dumps({"login": self.login, "password": self.password}).encode()
                try:
                    self._session = self._get("/auth/login", None, body)["token"]
                except urllib.error.HTTPError as e:
                    self.login = "" if e.code == 401 else self.login        # не тот пароль: не долбим, иначе BE запрёт запись
                    raise SourceError(f"вход ML_FEEDBACK_LOGIN: HTTP {e.code}") from e
            try:
                return self._get(path, self._session)
            except urllib.error.HTTPError as e:
                self._session = None
                if e.code != 401 or fresh:
                    raise SourceError(f"/incidents: HTTP {e.code}") from e
        raise SourceError("/incidents: нет входа")

    def _get(self, path: str, token: str | None, body: bytes | None = None) -> dict:
        headers = {"Accept": "application/json", **({"Authorization": f"Bearer {token}"} if token else {}),
                   **({"Content-Type": "application/json"} if body else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(self.api + path, body, headers), timeout=self.timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError:
            raise
        except (OSError, ValueError) as e:
            raise SourceError(f"BE: {e}") from e
