"""Эфир для интерфейса: выключатели моделей, кадры зрителям, права, имена (демо). Без видео, GPU и BE."""
import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from test_pipeline_batch import frame, make
from vision.analytics.tracker import Track
from vision.face.consents import Consent
from vision.face.gallery import Gallery
from vision.live.hub import LiveHub
from vision.live.server import MANAGE, NAMES, VIEW, BackendAuth, HttpError, LiveServer, User
from vision.live.switches import ModelSwitches
from vision.live.view import FrameView
from vision.rules import RULES, RuleContext
from vision.runtime.node import Node
from vision.runtime.pipeline import FrameOut
from vision.runtime.status import NodeStatus

ROOT = Path(__file__).resolve().parents[1]


class Rule:
    def __init__(self, incident, requires=("persons",), phase=None):
        self.incident_type, self.requires, self.phase = incident, set(requires), phase
        self.updates = self.resets = 0

    def prepare(self, ctx, stage):
        pass

    def update(self, ctx):
        self.updates += 1
        return []

    def reset(self):
        self.resets += 1

    def phase_of(self, track_id):
        return self.phase


def pipeline(rules):
    p = make([], cams=tuple(rules), rules=rules)
    p.status = NodeStatus()
    for cid, rs in rules.items():
        p.status.set_camera(cid, "online")
        for r in rs:
            p.status.set_rule(cid, r.incident_type, "on")
    return p


def switches(tmp_path):
    return ModelSwitches(tmp_path / "live/switches.json", tmp_path / "live/journal.jsonl")


# ---------- выключатели ----------

def test_switch_survives_restart_and_is_journaled(tmp_path):
    s = switches(tmp_path)
    assert s.set("cam-1", "fight", False, "admin") and not s.set("cam-1", "fight", False, "admin")
    again = switches(tmp_path)
    assert again.off() == {"cam-1": {"fight"}}
    assert again.set("cam-1", "fight", True, "admin") and again.off() == {}
    rows = [json.loads(x) for x in (tmp_path / "live/journal.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["who"], r["camera"], r["model"], r["on"]) for r in rows] == [
        ("admin", "cam-1", "fight", False), ("admin", "cam-1", "fight", True)]


@pytest.mark.parametrize("text", ["", "{", "[]", '{"off": 3}', '{"off": {"a": 1}}'])
def test_broken_file_means_everything_on(tmp_path, text):
    (tmp_path / "s.json").write_text(text, encoding="utf-8")
    assert ModelSwitches(tmp_path / "s.json").off() == {}


def test_pipeline_switches_one_model_on_one_camera():
    fight, fall, other = Rule("fight", ["poses"]), Rule("fall", ["poses"]), Rule("fight", ["poses"])
    p = pipeline({"a": [fight, fall], "b": [other]})
    p.set_off({"a": {"fight"}})
    outs = p.process([frame("a"), frame("b")])
    assert (fight.updates, fall.updates, other.updates) == (0, 1, 1)
    assert (fight.resets, fall.resets) == (1, 0)
    assert outs[0].rules == [fall]
    assert p.status.snapshot()["cameras"][0]["rules"] == {"fight": "off: выключено в интерфейсе", "fall": "on"}
    p.set_off({})
    p.process([frame("a", 1)])
    assert fight.updates == 1 and fight.resets == 2
    assert p.status.snapshot()["cameras"][0]["rules"]["fight"] == "on"


def test_heavy_model_does_not_run_when_nobody_needs_it():
    p = pipeline({"a": [Rule("fight", ["poses"]), Rule("fire", ["fire"])], "b": [Rule("fall", ["poses"])]})
    calls = []
    p.pose_cams, p.fire_cams, p.fire_period, p._last_fire = {"a", "b"}, {"a"}, 0.0, {}
    p.pose_model = lambda images: calls.append(("pose", len(images))) or [[] for _ in images]
    p.fire_model = lambda images: calls.append(("fire", len(images))) or [np.zeros((0, 6))] * len(images)
    p.fire_model.names, p.match_iou = {}, 0.5
    batch = [frame("a"), frame("b")]
    p.process(batch)
    p.set_off({"a": {"fight", "fire"}})
    p.process(batch)
    p.set_off({"a": {"fight", "fire"}, "b": {"fall"}})
    p.process(batch)
    assert calls == [("pose", 2), ("fire", 1), ("pose", 1)]


def test_model_without_weights_is_listed_with_reason():
    p = pipeline({"a": [Rule("fight")]})
    p.status.set_rule("a", "fire", "off: нет весов")
    p.status.set_rule("a", "faces", "on (x)")
    assert p.models() == {"a": [("fight", None), ("fire", "нет весов")]}


def test_node_applies_switches_between_frames(tmp_path):
    hub, p = LiveHub(switches(tmp_path)), pipeline({"a": [Rule("fight")]})
    node = Node({}, tmp_path, None, {}, media_url="", live=hub)
    seen = node._apply_switches(p, None)
    hub.switch("a", "fight", False, "admin")
    seen = node._apply_switches(p, seen)
    assert p._active("a") == [] and node._apply_switches(p, seen) == seen


# ---------- кадр ----------

def out(cid="a", rules=(), fire=None, tid=7, session=1, poses=None):
    f = frame(cid, session=session)
    f.t_read = time.monotonic()
    return FrameOut(f, [Track(tid, (6.0, 4.0, 30.0, 44.0), 0.876, 0)], poses, [], list(rules), [], fire,
                    {0: "smoke", 1: "fire"})


def test_frame_message():
    kpts = np.tile([30.0, 20.0, 0.9], (17, 1))
    m = FrameView().build(out(rules=[Rule("fight", phase="confirmation"), Rule("fall", phase="upright"),
                                     Rule("new_model", phase="x")], poses={7: kpts}))
    p = m["people"][0]
    assert p["box"] == [0.1, 0.1, 0.5, 1.0] and p["id"] == 7 and p["conf"] == 0.88
    assert p["states"] == [{"model": "fight", "text": "Драка", "level": "alarm"},
                           {"model": "new_model", "text": "new_model", "level": "warn"}]
    assert p["pose"][0] == [0.5, 0.5, 0.9] and len(p["pose"]) == 17
    json.dumps(m)


def test_fire_box_only_what_the_rule_counts():
    rule = Rule("fire", ["fire"])
    rule.classes, rule.min_conf = {"fire"}, 0.25
    boxes = np.array([[0, 0, 30, 20, 0.9, 1], [0, 0, 30, 20, 0.9, 0], [0, 0, 30, 20, 0.1, 1]], np.float32)
    view = FrameView()
    assert [f["box"] for f in view.build(out(rules=[rule], fire=boxes))["fires"]] == [[0, 0, 0.5, 0.5]]
    assert len(view.build(out(rules=[rule]))["fires"]) == 1            # между поисками рамка держится
    assert view.build(out(rules=[]))["fires"] == []                    # модель выключили — рамки нет


def fire_out(at, boxes, rule, session=1):
    o = out(rules=[rule], fire=None if boxes is None else np.array(boxes, np.float32).reshape(-1, 6), session=session)
    o.frame.ts = datetime(2026, 12, 23, tzinfo=timezone.utc) + timedelta(seconds=at)
    return o


def test_confirmed_fire_does_not_blink_and_unconfirmed_goes_away():
    rule = Rule("fire", ["fire"])
    rule.classes, rule.min_conf, rule.confirmed = {"fire"}, 0.25, lambda box: True
    view, seen = FrameView(), [[0, 0, 30, 20, 0.9, 1]]
    show = lambda *a, **k: view.build(fire_out(*a, rule, **k))["fires"]  # noqa: E731
    assert show(0, seen)[0]["seen_ms"] == 0
    assert show(3, [])[0]["seen_ms"] == 3000                           # модель огонь на 3 с потеряла — рамка стоит
    assert [f["box"][3] for f in show(4, [[0, 0, 30, 36, 0.8, 1]])] == [0.9]    # пламя выросло: рамка одна, новая
    assert show(9.5, []) == []                                         # правда потух
    assert show(10, seen) and show(10.2, None, session=2) == []        # переподключение камеры
    rule.confirmed = lambda box: False
    assert show(20, seen) and show(20.5, []) and show(21, []) == []    # не подтверждён — только до следующего поиска


def test_fire_on_person_is_not_shown_when_rule_skips_it():
    face = np.array([[8, 6, 28, 30, 0.6, 1]], np.float32)               # внутри рамки человека (6, 4, 30, 44)
    params = dict(classes=["fire"], min_conf=0.25)
    shown = lambda **p: FrameView().build(out(rules=[RULES["fire"]("a", {**params, **p})], fire=face))["fires"]  # noqa: E731
    assert [f["text"] for f in shown()] == ["Похоже на огонь"] and shown(person_mask=True) == []


def test_fire_rule_confirmed_only_after_event():
    rule = RULES["fire"]("a", dict(window_runs=5, min_hits=4, clear_s=10, classes=["fire"], min_conf=0.25, per_place=True))
    box, got = [6, 4, 9, 8, 0.9, 1], []
    for i in range(5):
        ts = datetime(2026, 12, 23, tzinfo=timezone.utc) + timedelta(seconds=i / 3)
        rule.update(RuleContext("a", ts, 60, 40, [], fire=np.array([box], np.float32), fire_names={1: "fire"}))
        got.append(rule.confirmed([0.1, 0.1, 0.15, 0.2]))
    assert got == [False, False, False, True, True]
    assert not rule.confirmed([0.8, 0.8, 0.9, 0.9])


def test_person_found_by_fall_search_is_shown_once():
    lying, pose = Track(3, (0.0, 30.0, 40.0, 40.0), 0.7, 0), np.tile([30.0, 20.0, 0.9], (17, 1))
    rule = Rule("fall", phase="lying")
    rule.found_people = lambda: [(lying, pose), (Track(7, (0.0, 0.0, 9.0, 9.0), 0.5, 0), None)]
    got = FrameView().build(out(rules=[rule]))["people"]
    assert [p["id"] for p in got] == [7, 3]                            # 7 уже есть у обычного детектора
    assert got[1]["states"] == [{"model": "fall", "text": "Лежит", "level": "warn"}] and len(got[1]["pose"]) == 17


def test_nothing_is_built_without_viewers_and_errors_do_not_escape(tmp_path):
    hub = LiveHub(switches(tmp_path))
    hub.set_cameras({"a": [("fight", None)]})
    hub.on_frame(out())
    assert hub._frames == {}
    with hub.watch("a", False) as v:
        assert v.next(1)["t"] == "state"
        hub.on_frame(out())
        assert v.next(1)["people"][0]["id"] == 7
        assert v.next(0.01) is None
        hub.on_frame(SimpleNamespace(frame=frame("a")))                  # битый кадр
        hub.switch("a", "fight", False, "admin")
        assert v.next(1)["t"] == "state" and hub.models("a")[0]["on"] is False


# ---------- HTTP ----------

class Auth:
    people = {"adm": User("admin", frozenset({VIEW, MANAGE})), "op": User("operator", frozenset({VIEW, NAMES})),
              "none": User("x", frozenset())}

    def user(self, token):
        if token not in self.people:
            raise HttpError(401, "UNAUTHORIZED", "Нужен вход")
        return self.people[token]


@pytest.fixture
def live(tmp_path):
    hub = LiveHub(switches(tmp_path))
    hub.set_cameras({"cam-1": [("fight", None), ("fire", "нет весов")]})
    srv = LiveServer(hub, Auth(), port=0).start()
    yield srv
    srv.stop()


def call(srv, path, token="op", method="GET", body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{srv.port}/live/{path}", method=method,
                                 data=None if body is None else body.encode(),
                                 headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_rights(live):
    assert call(live, "cameras/cam-1", None)[0] == 401
    assert call(live, "cameras/cam-1", "bad")[0] == 401
    assert call(live, "cameras/cam-1", "none")[0] == 403
    assert call(live, "cameras/cam-9")[0] == 404
    assert call(live, "cameras/../x")[0] == 404
    status, state = call(live, "cameras/cam-1")
    assert status == 200 and state["can_manage"] is False and state["names"]["available"] is False
    assert [(m["id"], m["title"], m["on"], m["available"]) for m in state["models"]] == [
        ("fight", "Драка", True, True), ("fire", "Пожар", True, False)]
    assert call(live, "cameras/cam-1/stream?names=1")[0] == 403


def test_http_switch(live):
    url, off = "cameras/cam-1/models/fight", '{"on": false}'
    assert call(live, url, "op", "PUT", off)[0] == 403
    for bad in ("", "[]", '{"on": 1}', "{", '{"on": false, "x": "' + "y" * 2000 + '"}'):
        assert call(live, url, "adm", "PUT", bad)[0] == 422
    assert live.hub.switches.off() == {}
    status, state = call(live, url, "adm", "PUT", off)
    assert status == 200 and state["models"][0]["on"] is False
    assert live.hub.switches.off() == {"cam-1": {"fight"}}
    assert call(live, "cameras/cam-1/models/fire", "adm", "PUT", off)[0] == 409
    assert call(live, "cameras/cam-1/models/nope", "adm", "PUT", off)[0] == 404


def test_http_stream(live):
    req = urllib.request.Request(f"http://127.0.0.1:{live.port}/live/cameras/cam-1/stream",
                                 headers={"Authorization": "Bearer op"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.headers["Content-Type"] == "application/x-ndjson"
        assert json.loads(r.readline())["t"] == "state"
        live.hub.on_frame(out("cam-1"))
        assert json.loads(r.readline())["people"][0]["id"] == 7
        live.hub.switch("cam-1", "fight", False, "admin")
        assert json.loads(r.readline())["models"][0]["on"] is False
        live.hub.set_cameras({})                                        # камеру убрали — эфир закрывается
        assert r.readline() == b""
    deadline = time.monotonic() + 3
    while live.hub._viewers["cam-1"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert live.hub._viewers["cam-1"] == 0


def test_auth_asks_backend_once_and_keeps_no_token(monkeypatch):
    auth, asked = BackendAuth("http://x/api/v1"), []
    monkeypatch.setattr(auth, "_ask", lambda t: asked.append(t) or User("a", frozenset({VIEW})))
    assert auth.user("secret") is auth.user("secret") and asked == ["secret"]
    assert "secret" not in repr(auth._known)


def test_auth_when_backend_is_down():
    with pytest.raises(HttpError) as e:
        BackendAuth("http://127.0.0.1:9/api/v1", timeout_s=0.5).user("t")
    assert e.value.status == 503


# ---------- имена (демо) ----------

def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unit(i):
    v = np.zeros(8, np.float32)
    v[i] = 1
    return v


def consent(pid, days=30):
    now = datetime.now(timezone.utc)
    return Consent(pid, f"Имя {pid}", now - timedelta(days=60), now + timedelta(days=days), "лист", "основание")


@pytest.fixture
def names(tmp_path):
    n = _script("live_names").LiveNames(Gallery({"a": [unit(0)], "b": [unit(1)], "c": [unit(2)]}, "v1"),
                                        {"a": consent("a"), "b": consent("b", days=-1)}, ["cam-laptop"])
    n.face_service = SimpleNamespace(model_version="v1", calls=0, emb=unit(0))

    def best_face(crops):
        n.face_service.calls += 1
        return SimpleNamespace(embedding=n.face_service.emb)
    n.face_service.best_face = best_face
    return n


def look(n, times, tid=7, session=1):
    for _ in range(times):
        n._asked = 0.0
        for row in n._tracks.values():
            row["checked"] = -100.0
        n.on_frame(out("cam-laptop", tid=tid, session=session))
        n._job.result(5)


def test_names_are_off_in_the_shipped_config():
    cfg = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))["live"]
    assert cfg["names"]["enabled"] is False and cfg["host"] == "127.0.0.1"
    names, reason = _script("run_node").load_names(cfg["names"])
    assert names is None and reason


def test_names_only_with_valid_consent_and_on_listed_cameras(names):
    assert names.gallery.people == ["a"]                                # b — срок истёк, c — без согласия
    assert names.problem("cam-laptop") is None and names.problem("cam-hall")
    names.on_frame(out("cam-hall"))
    assert names.face_service.calls == 0


def test_name_needs_two_equal_answers(names):
    look(names, 1)
    assert names.found("cam-laptop") == {7: {"status": "searching"}}
    look(names, 1)
    assert names.found("cam-laptop")[7] == {"status": "known", "label": "Имя a", "score": 1.0}
    names.face_service.emb = unit(1)
    look(names, 2)
    assert names.found("cam-laptop")[7] == {"status": "unknown"}


def test_names_run_only_while_somebody_watches_and_are_forgotten(names, tmp_path):
    hub = LiveHub(switches(tmp_path), names)
    hub.set_cameras({"cam-laptop": [("fight", None)]}, names.face_service)
    with hub.watch("cam-laptop", False) as plain:
        hub.on_frame(out("cam-laptop"))
        assert names.face_service.calls == 0 and names._tracks == {}
        plain.next(1)
        with hub.watch("cam-laptop", True) as v:
            v.next(1)
            look(names, 2)
            hub.on_frame(out("cam-laptop"))
            assert v.next(1)["people"][0]["name"]["label"] == "Имя a"
            assert "name" not in plain.next(1)["people"][0]              # остальным имена не уходят
        assert names._tracks == {}
        calls = names.face_service.calls
        hub.on_frame(out("cam-laptop"))
        assert names.face_service.calls == calls and names._tracks == {}


def test_late_answer_after_forget_is_dropped(names):
    gate = threading.Event()
    names.face_service.best_face = lambda crops: gate.wait(5) and SimpleNamespace(embedding=unit(0))
    names.on_frame(out("cam-laptop"))
    names.forget("cam-laptop")
    names._tracks[("cam-laptop", 7)] = {"checked": 0.0, "votes": ["a"], "show": None, "seen": time.monotonic()}
    gate.set()
    names._job.result(5)
    assert names._tracks[("cam-laptop", 7)]["votes"] == ["a"]
