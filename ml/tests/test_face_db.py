"""Согласия, локальная База лиц (правила BE) и отправка в BE — на заглушке API, без моделей."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from vision.face.consents import COLUMNS, Consent, load_consents, write_template
from vision.face.face_db_client import FaceDbClient, FaceDbError, State, forget, push
from vision.face.gallery import AMBIGUOUS, CANDIDATE, NO_MATCH, Gallery, decide

NOW = datetime.now(timezone.utc)
SRC = Path(__file__).resolve().parents[1] / "src"
V = "insightface-buffalo_l-1.0"


def unit(seed):
    v = np.random.default_rng(seed).normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


def consent(pid="ivanov", days=30, ref="папка-1", **kw):
    return Consent(pid, kw.get("label", pid.title()), NOW - timedelta(days=1), NOW + timedelta(days=days), ref, "письменное")


def record(pid, n, status="ok"):
    r = {"person_id": pid, "file": f"{pid}/{n}.jpg", "sha256": f"{pid}-{n}", "status": status,
         "embedding_model_version": V}
    if status == "ok":
        r["embedding"] = unit(hash((pid, n)) % 10_000).tolist()
    return r


# ---------- consents.csv ----------

def csv(tmp_path, *rows, sep=",", encoding="utf-8-sig"):
    p = tmp_path / "consents.csv"
    p.write_text("\n".join([sep.join(COLUMNS), *rows]) + "\n", encoding=encoding)
    return p


def test_consents_dates_are_local_days_and_end_is_inclusive(tmp_path):
    c = load_consents(csv(tmp_path, "ivanov;Иванов И.;2026-12-19;2027-06-30;папка-1;письменное", sep=";"))["ivanov"]
    assert c.display_label == "Иванов И." and c.granted_at.tzinfo is not None
    last_evening = datetime(2027, 6, 30, 23, 0).astimezone()
    assert c.problem(last_evening) is None
    assert "истёк" in c.problem(last_evening + timedelta(hours=2))


@pytest.mark.parametrize("row,what", [
    ("ivanov,Иванов,2026-12-19,2027-06-30,,письменное", "пусто"),
    ("../x,Иванов,2026-12-19,2027-06-30,п-1,письменное", "person_id"),
    ("ivanov,Иванов,19.12.2026,2027-06-30,п-1,письменное", "ГГГГ-ММ-ДД"),
])
def test_consents_bad_row_is_an_error_with_line_number(tmp_path, row, what):
    with pytest.raises(ValueError, match="строка 2") as e:
        load_consents(csv(tmp_path, row))
    assert what in str(e.value)


def test_consents_template_never_overwrites(tmp_path):
    p = tmp_path / "consents.csv"
    assert write_template(p) and load_consents(p) == {}
    p.write_text("мои данные", encoding="utf-8")
    assert not write_template(p) and p.read_text(encoding="utf-8") == "мои данные"


# ---------- правила решения — как в BE ----------

@pytest.mark.parametrize("scores,status,who", [
    ([0.49, 0.1], NO_MATCH, None),
    ([0.7, 0.2], CANDIDATE, "a"),
    ([0.2, 0.7], CANDIDATE, "b"),
    ([0.7, 0.55], AMBIGUOUS, None),          # дотянули двое
    ([0.52, 0.48], AMBIGUOUS, None),         # второй ближе margin
    ([], NO_MATCH, None),
])
def test_decide_rules(scores, status, who):
    m = decide(["a", "b"][:len(scores)], scores, threshold=0.5, margin=0.05)
    assert (m.status, m.person_id) == (status, who)


def test_gallery_several_photos_are_one_person_and_versions_do_not_mix(tmp_path):
    a, b = unit(1), unit(2)
    out = tmp_path / "enrolled.json"
    recs = [{"person_id": "a", "status": "ok", "embedding": a.tolist()}] * 3 + [
        {"person_id": "b", "status": "ok", "embedding": b.tolist()},
        {"person_id": "b", "status": "rejected", "reason": "no_face"}]
    out.write_text(json.dumps({"embedding_model_version": V, "records": recs}), encoding="utf-8")
    g = Gallery.load(out)
    assert g.people == ["a", "b"]
    assert g.search(a, V).person_id == "a"
    with pytest.raises(ValueError, match="верси"):
        g.search(a, "другая-модель")


def test_node_never_compares_faces():
    """ТЗ 9.1: сравнивает BE. Узел не импортирует локальную базу, согласия и клиент Базы лиц."""
    offline = {"gallery.py", "consents.py", "face_db_client.py", "calibration.py"}
    for p in SRC.rglob("*.py"):
        if p.name not in offline:
            text = p.read_text(encoding="utf-8")
            assert not any(f"face.{n[:-3]}" in text for n in offline), p


# ---------- отправка в BE ----------

class FakeBe:
    """Поведение /auth, /consents, /face-db/persons, нужное клиенту."""

    def __init__(self):
        self.consents, self.persons, self.vectors, self.calls = {}, {}, [], []
        self.role_permissions = ["face_db.view", "face_db.edit", "face_db.delete", "consents.manage"]
        self.fail_vector_after = None

    def handle(self, method, path, query, body, token):
        self.calls.append((method, path))
        if path == "/api/v1/auth/login":
            if body["password"] != "secret":
                return 401, {"error": {"code": "INVALID_CREDENTIALS", "message": "Wrong login or password."}}
            return 200, {"token": "t", "user": {"permissions": self.role_permissions}}
        if token != "Bearer t":
            return 401, {"error": {"code": "UNAUTHENTICATED", "message": "Login required."}}
        if path == "/api/v1/auth/logout":
            return 204, None
        if path == "/api/v1/consents":
            cid = str(uuid.uuid4())
            self.consents[cid] = body
            if "person_id" in body:
                self.persons[body["person_id"]]["search_enabled"] = True
            return 201, {"id": cid}
        if path == "/api/v1/face-db/persons" and method == "GET":
            items = list(self.persons.values())
            i = int(query.get("cursor", ["0"])[0])
            nxt = str(i + 1) if i + 1 < len(items) else None          # по одному: проверяем страницы
            return 200, {"items": items[i:i + 1], "next_cursor": nxt}
        if path == "/api/v1/face-db/persons":
            pid = str(uuid.uuid4())
            self.persons[pid] = {"id": pid, "display_label": body["display_label"], "status": "active",
                                 "search_enabled": True, "embedding_count": 0, "version": 1}
            return 201, self.persons[pid]
        person = self.persons[path.split("/")[5]]
        if path.endswith("/embeddings"):
            if self.fail_vector_after is not None and len(self.vectors) >= self.fail_vector_after:
                return 409, {"error": {"code": "MODEL_VERSION_MISMATCH", "message": "Other model."}}
            self.vectors.append((person["id"], body))
            person["embedding_count"] += 1
            return 201, {"id": str(uuid.uuid4())}
        if method == "PATCH":
            person.update(display_label=body["display_label"], version=person["version"] + 1)
            return 200, person
        assert method == "DELETE" and query["expected_version"] == [str(person["version"])]
        person.update(status="removed", search_enabled=False, embedding_count=0, display_label=None)
        return 204, None


@pytest.fixture
def be():
    fake = FakeBe()

    class Handler(BaseHTTPRequestHandler):
        def _do(self):
            url = urlsplit(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n)) if n else None
            status, data = fake.handle(self.command, url.path, parse_qs(url.query), body,
                                       self.headers.get("Authorization"))
            raw = b"" if data is None else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_GET = do_POST = do_PATCH = do_DELETE = _do

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_port}/api/v1"
    yield fake
    server.shutdown()
    server.server_close()


@pytest.fixture
def client(be):
    c = FaceDbClient(be.url)
    c.login("admin", "secret")
    return c


def test_push_sends_consent_person_vectors_and_repeat_adds_only_new(be, client, tmp_path):
    state = State(tmp_path / "state.json", be.url)
    recs = [record("ivanov", 1), record("ivanov", 2), record("ivanov", 3, "rejected"), record("petrov", 1)]
    cons = {"ivanov": consent(), "petrov": consent("petrov", ref="папка-2")}
    r = push(client, state, cons, recs)
    assert r.created == ["ivanov", "petrov"] and r.vectors == 3 and not r.skipped
    sent = next(iter(be.consents.values()))
    assert sent["scope"] == ["identification"] and sent["confirmation_ref"] == "папка-1"
    assert len(be.vectors[0][1]["vector"]) == 512

    again = push(client, State(tmp_path / "state.json", be.url), cons, recs + [record("ivanov", 9)])
    assert (again.created, again.vectors, again.already) == ([], 1, 3)
    assert len(be.persons) == 2 and len(be.consents) == 2


def test_state_file_has_no_vectors(be, client, tmp_path):
    push(client, State(tmp_path / "s.json", be.url), {"ivanov": consent()}, [record("ivanov", 1)])
    saved = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))[be.url]["ivanov"]
    assert set(saved) == {"consent_id", "consent_key", "be_person_id", "photos"}


def test_push_without_valid_consent_sends_nothing(be, client, tmp_path):
    r = push(client, State(tmp_path / "s.json", be.url), {"ivanov": consent(days=-0.5)},
             [record("ivanov", 1), record("sidorov", 1)])
    assert set(r.skipped) == {"ivanov", "sidorov"}
    assert not be.consents and not be.persons and not be.vectors


def test_interrupted_push_continues_without_duplicates(be, client, tmp_path):
    be.fail_vector_after = 1
    recs = [record("ivanov", 1), record("ivanov", 2)]
    with pytest.raises(FaceDbError, match="MODEL_VERSION_MISMATCH"):
        push(client, State(tmp_path / "s.json", be.url), {"ivanov": consent()}, recs)
    be.fail_vector_after = None
    r = push(client, State(tmp_path / "s.json", be.url), {"ivanov": consent()}, recs)
    assert (r.vectors, r.already) == (1, 1) and len(be.persons) == 1 and len(be.consents) == 1


def test_revoked_person_needs_new_consent_and_gets_all_vectors_again(be, client, tmp_path):
    path = tmp_path / "s.json"
    push(client, State(path, be.url), {"ivanov": consent()}, [record("ivanov", 1)])
    person = next(iter(be.persons.values()))
    person.update(search_enabled=False, embedding_count=0)                # отозвали в BE
    r = push(client, State(path, be.url), {"ivanov": consent()}, [record("ivanov", 1)])
    assert "отозвано" in r.skipped["ivanov"] and r.vectors == 0
    r = push(client, State(path, be.url), {"ivanov": consent(ref="папка-7")}, [record("ivanov", 1)])
    assert r.vectors == 1 and not r.skipped and len(be.persons) == 1


def test_removed_person_is_not_brought_back(be, client, tmp_path):
    path = tmp_path / "s.json"
    push(client, State(path, be.url), {"ivanov": consent()}, [record("ivanov", 1)])
    next(iter(be.persons.values())).update(status="removed", search_enabled=False, embedding_count=0)
    r = push(client, State(path, be.url), {"ivanov": consent(ref="другое")}, [record("ivanov", 1)])
    assert "удалён" in r.skipped["ivanov"] and len(be.persons) == 1 and len(be.vectors) == 1


def test_fresh_backend_database_gets_everything(be, client, tmp_path):
    path = tmp_path / "s.json"
    push(client, State(path, be.url), {"ivanov": consent()}, [record("ivanov", 1)])
    be.persons.clear()
    r = push(client, State(path, be.url), {"ivanov": consent()}, [record("ivanov", 1)])
    assert r.created == ["ivanov"] and r.vectors == 1


def test_forget_removes_person_and_state(be, client, tmp_path):
    state = State(tmp_path / "s.json", be.url)
    push(client, state, {"ivanov": consent()}, [record("ivanov", 1)])
    assert forget(client, state, "ivanov")
    assert next(iter(be.persons.values()))["status"] == "removed" and "ivanov" not in state.people
    assert not forget(client, state, "ivanov")


def test_login_errors_and_role(be):
    with pytest.raises(FaceDbError, match="INVALID_CREDENTIALS"):
        FaceDbClient(be.url).login("admin", "нет")
    be.role_permissions = ["cameras.view"]
    with pytest.raises(FaceDbError, match="ADMINISTRATOR"):
        FaceDbClient(be.url).login("operator", "secret")


def test_biometrics_never_go_over_plain_http_to_another_host():
    with pytest.raises(FaceDbError, match="HTTPS"):
        FaceDbClient("http://192.168.1.10:8080/api/v1")
    FaceDbClient("https://campus.example/api/v1")


# ---------- подбор порога ----------

def test_threshold_is_lowest_without_false_names():
    from vision.face.calibration import pick, sweep
    people = ["a", "b"]
    own = np.array([[0.60, 0.05], [0.45, 0.10], [0.02, 0.55]])
    strangers = np.array([[0.31, 0.05]] + [[0.10, 0.05]] * 99)
    rows = sweep(people, ["a", "a", "b"], own, strangers)
    best = pick(rows, max_false=0.001)
    assert best.threshold == pytest.approx(0.32) and best.correct == 1.0 and best.false_candidate == 0
    assert pick(rows, max_false=0.02).threshold < best.threshold          # допуск 2% — порог ниже


def test_threshold_rejects_a_wrong_name_for_own_people():
    from vision.face.calibration import pick, sweep
    own = np.array([[0.10, 0.48], [0.70, 0.0]])                            # «a» похож на «b» сильнее, чем на себя
    best = pick(sweep(["a", "b"], ["a", "a"], own, np.zeros((10, 2))), 0.001)
    assert best.threshold == pytest.approx(0.49) and best.wrong == 0 and best.correct == 0.5


def test_leave_one_out_never_matches_a_photo_with_itself():
    from vision.face.calibration import leave_one_out
    g = Gallery({"a": np.stack([unit(1), unit(2)]), "b": unit(3)}, V)
    who, s = leave_one_out(g)
    assert who == ["a", "a"] and s.shape == (2, 2) and s.max() < 0.5


def test_upper_bound_small_samples_are_honest():
    from vision.face.calibration import upper_bound
    assert upper_bound(0, 10) == pytest.approx(0.3) and upper_bound(0, 0) == 1.0
    assert 0.1 < upper_bound(1, 10) < 0.5
