"""Отправка Базы лиц в BE через его обычный API администратора (/consents, /face-db/persons).

Порядок задаёт BE: сначала согласие, потом человек с этим согласием, потом векторы. Фото в BE не
уходят — только вектор, версия модели и данные согласия. Что уже отправлено, помнит файл состояния
(data/faces/be_state.json, без векторов), поэтому повторный запуск добавляет только новое.
Запускает администратор: scripts/enroll_faces.py --push. Узел этим модулем не пользуется.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit

from vision.face.consents import SCOPE, Consent


class FaceDbError(Exception):
    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status, self.code = status, code


class FaceDbClient:
    def __init__(self, api_url: str, timeout_s: float = 15.0):
        url = urlsplit(api_url)
        if url.scheme != "https" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise FaceDbError(f"{api_url}: биометрию без HTTPS отправляем только на этот же компьютер")
        self.base = api_url.rstrip("/")
        self.timeout_s = timeout_s
        self._token: str | None = None

    def _call(self, method: str, path: str, body: dict | None = None, query: dict | None = None):
        url = self.base + path + (f"?{urlencode(query)}" if query else "")
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        req = urllib.request.Request(url, method=method, headers=headers,
                                     data=None if body is None else json.dumps(body).encode("utf-8"))
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read())["error"]
                code, text = err.get("code"), err.get("message")
            except (ValueError, KeyError, TypeError, AttributeError):
                code, text = None, e.reason
            raise FaceDbError(f"{method} {path}: HTTP {e.code} {code or ''} {text}", e.code, code) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise FaceDbError(f"{self.base}: нет связи ({getattr(e, 'reason', e)})") from e
        try:
            return json.loads(raw) if raw else None
        except ValueError as e:
            raise FaceDbError(f"{method} {path}: ответ не JSON (проверь адрес API)") from e

    def login(self, login: str, password: str) -> None:
        data = self._call("POST", "/auth/login", {"login": login, "password": password})
        self._token = data["token"]
        need = {"face_db.view", "face_db.edit", "consents.manage"}
        if not need <= set(data["user"]["permissions"]):
            self.logout()
            raise FaceDbError(f"у {login} нет прав на Базу лиц: нужна роль ADMINISTRATOR")

    def logout(self) -> None:
        if self._token:
            try:
                self._call("POST", "/auth/logout")
            except FaceDbError:
                pass                                     # сессия и так истечёт
            self._token = None

    def persons(self) -> dict[str, dict]:
        out, cursor = {}, None
        while True:
            page = self._call("GET", "/face-db/persons",
                              query={"limit": 200, **({"cursor": cursor} if cursor else {})})
            out.update({p["id"]: p for p in page["items"]})
            cursor = page.get("next_cursor")
            if not cursor:
                return out

    def create_consent(self, c: Consent, be_person_id: str | None = None) -> str:
        body = {"basis": c.basis, "granted_at": c.granted_at.isoformat(), "scope": [SCOPE],
                "expires_at": c.expires_at.isoformat(), "confirmation_ref": c.confirmation_ref}
        if be_person_id:
            body["person_id"] = be_person_id
        return self._call("POST", "/consents", body)["id"]

    def create_person(self, label: str, consent_id: str) -> dict:
        return self._call("POST", "/face-db/persons", {"display_label": label, "consent_id": consent_id})

    def rename_person(self, person: dict, label: str) -> dict:
        return self._call("PATCH", f"/face-db/persons/{quote(person['id'])}",
                          {"expected_version": person["version"], "display_label": label})

    def add_embedding(self, be_person_id: str, vector: list[float], model_version: str) -> str:
        return self._call("POST", f"/face-db/persons/{quote(be_person_id)}/embeddings",
                          {"vector": [float(v) for v in vector], "model_version": model_version})["id"]

    def remove_person(self, person: dict) -> None:
        self._call("DELETE", f"/face-db/persons/{quote(person['id'])}",
                   query={"expected_version": person["version"]})


class State:
    """person_id -> {consent_id, consent_key, be_person_id, photos: {"<версия>:<sha256>": id вектора}}."""

    def __init__(self, path: str | Path, api_url: str):
        self.path = Path(path)
        self.all = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.people: dict[str, dict] = self.all.setdefault(api_url.rstrip("/"), {})   # у каждого BE — своё

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.all, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)


@dataclass
class PushResult:
    created: list[str] = field(default_factory=list)
    vectors: int = 0
    already: int = 0
    skipped: dict[str, str] = field(default_factory=dict)     # person_id -> почему


def push(client: FaceDbClient, state: State, consents: dict[str, Consent], records: list[dict]) -> PushResult:
    """Отправить пригодные фото людей с действующим согласием. Состояние сохраняется после каждого шага."""
    res = PushResult()
    by_person: dict[str, list[dict]] = {}
    for r in records:
        if r["status"] == "ok":
            by_person.setdefault(r["person_id"], []).append(r)
    existing = client.persons()
    for pid, recs in sorted(by_person.items()):
        consent = consents.get(pid)
        problem = "нет строки в consents.csv" if consent is None else consent.problem()
        if problem:
            res.skipped[pid] = problem
            continue
        st = state.people.setdefault(pid, {})
        person = existing.get(st.get("be_person_id", ""))
        if person is not None and person["status"] == "removed":
            # Удаление — решение человека или администратора: сами назад не возвращаем.
            res.skipped[pid] = "удалён в BE; чтобы добавить снова — новое согласие и новый person_id"
            continue
        if st.get("be_person_id") and person is None:         # база BE создана заново
            st.clear()
        key = [consent.confirmation_ref, consent.granted_at.isoformat(), consent.expires_at.isoformat()]
        if person is None:
            if st.get("consent_key") != key:
                st.update(consent_id=client.create_consent(consent), consent_key=key)
                state.save()
            person = client.create_person(consent.display_label, st["consent_id"])
            st.update(be_person_id=person["id"], photos={})
            state.save()
            res.created.append(pid)
        else:
            if st.get("consent_key") != key:                  # согласие продлили
                st.update(consent_id=client.create_consent(consent, person["id"]), consent_key=key)
                state.save()
                person = client.persons()[person["id"]]
            if person["display_label"] != consent.display_label:
                person = client.rename_person(person, consent.display_label)
        if not person["search_enabled"]:
            res.skipped[pid] = "согласие в BE отозвано или истекло; нужно новое (другой confirmation_ref или срок)"
            continue
        if person["embedding_count"] == 0:                    # после отзыва BE стёр векторы
            st["photos"] = {}
        for r in recs:
            photo = f"{r['embedding_model_version']}:{r['sha256']}"
            if photo in st["photos"]:
                res.already += 1
                continue
            st["photos"][photo] = client.add_embedding(person["id"], r["embedding"], r["embedding_model_version"])
            state.save()
            res.vectors += 1
    return res


def forget(client: FaceDbClient, state: State, person_id: str) -> bool:
    """Удалить человека в BE (векторы и имя стираются, согласие отзывается). False — в BE его нет."""
    st = state.people.get(person_id) or {}
    person = client.persons().get(st.get("be_person_id", ""))
    found = person is not None and person["status"] != "removed"
    if found:
        client.remove_person(person)
    state.people.pop(person_id, None)
    state.save()
    return found
