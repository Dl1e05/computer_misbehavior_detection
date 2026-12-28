"""Обучение на решениях оператора: слой, база, источник решений, узел. Без видео, GPU и настоящего BE."""
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
import yaml

from test_fall_model import FALLING, GROUND, OTHER, Scripted, run
from test_fight_rule import fighting, scene
from test_pipeline_batch import FakeRule, frame, make
from vision.feedback import __main__ as cli
from vision.feedback.labels import BackendDecisions, Decision, SourceError
from vision.feedback.learner import checks, train
from vision.feedback.service import Feedback, Verdict, shadow_stats
from vision.feedback.store import Store
from vision.feedback.versions import Versions
from vision.rules.base import Detection, Learn

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 12, 23, 9, tzinfo=timezone.utc)
DIM = 12
NO_SHADOW = {"n": 0, "false": 0, "false_held": 0, "real_held": 0}


def cloud(n, real, seed=0):
    """Признаки: настоящие и ложные тревоги хорошо различимы."""
    return np.random.default_rng(seed + real).normal(3.0 if real else -3.0, 1.0, (n, DIM)).astype(np.float32)


def alarm(x=None, kind="fall", t=0.0, episode=None, event="detection", force=False, cam="cam-1", space="m1"):
    return Detection(kind, event, cam, T0 + timedelta(seconds=t), 0.9, episode_id=episode, force=force,
                     learn=None if x is None else Learn(space, np.asarray(x, np.float32)))


def service(tmp_path, source=None, **cfg):
    return Feedback({"min_new": 10, "keep_days": 36500, "learn": ["fall", "fight"], **cfg}, tmp_path, source)


def trained(fb, slot="on", kind="fall"):
    x = np.concatenate([cloud(40, False), cloud(40, True)])
    head, _ = train(x, np.arange(80) >= 40, np.array(["g"] * 80), None, "m1")
    v = fb.versions.add(kind, head)
    fb.versions.set(kind, "тест", **({"on": v, "shadow": None} if slot == "on" else {}))
    return v


BAD, GOOD = np.full(DIM, -3.0), np.full(DIM, 3.0)


# ---------- слой ----------

def test_layer_learns_and_passes_checks():
    x = np.concatenate([cloud(30, False), cloud(35, True)])
    head, rep = train(x, np.arange(65) >= 30, np.array(["a"] * 65), cloud(50, True, 5), "m1")
    assert head.p(BAD)[0] < head.thr <= head.p(GOOD)[0]
    assert (rep["false"], rep["real"], rep["ref"]) == (30, 35, 50) and rep["removed"] > 0.9 and rep["lost"] <= 0.05
    assert all(ok for ok, _ in checks(rep, {**NO_SHADOW, "n": 10}))


def test_only_false_answers_never_pass():
    """Своих подтверждённых нет: на вид слой прекрасен, но он выучил «эта камера», а не «ложная»."""
    head, rep = train(cloud(60, False), np.zeros(60, bool), np.array(["a"] * 60), cloud(200, True), "m1")
    assert head is not None and rep["removed"] > 0.9 and rep["lost"] is None
    assert [ok for ok, _ in checks(rep, {**NO_SHADOW, "n": 50})] == [True, False, True, False, True, True]


def test_real_alarm_held_in_shadow_blocks():
    rep = {"false": 99, "real": 99, "removed": 0.9, "lost": 0.0}
    assert not all(ok for ok, _ in checks(rep, {"n": 99, "real_held": 1}))


def test_too_few_answers_no_layer():
    head, rep = train(cloud(3, False), np.zeros(3, bool), np.array(["a"] * 3), cloud(50, True), "m1")
    assert head is None and "мало" in rep["why"]


# ---------- база ----------

def add(store, i, t=0.0, sent=1, x=None, kind="fall", times=None, **kw):
    ts = T0.timestamp() + t
    store.add({"id": i, "incident_type": kind, "camera_id": "cam-1", "occurred_at": ts, "times": times or [ts], "sent": sent,
               "space": None if x is None else "m1", "x": x, **kw})


def test_label_by_event_id_once_and_never_for_held(tmp_path):
    s = Store(tmp_path / "f.sqlite")
    add(s, "e1")
    add(s, "held:1", sent=0)
    assert s.label([Decision(True, "e1"), Decision(True, "held:1"), Decision(True, "unknown")], 5.0) == 1
    assert s.label([Decision(False, "e1")], 6.0) == 0
    assert {r["id"]: r["real"] for r in s.rows()} == {"e1": 1, "held:1": None}


def test_label_by_camera_type_and_time(tmp_path):
    s, t = Store(tmp_path / "f.sqlite"), T0.timestamp()
    add(s, "near", t=100)
    add(s, "fight", t=130, kind="fight", times=[t + 120, t + 130])          # инцидент драки начат подозрением
    at = lambda kind, sec, cam="cam-1": Decision(False, None, cam, kind, t + sec)      # noqa: E731
    assert s.label([at("fall", 103), at("fire", 100), at("fall", 100, "cam-2")], 1.0) == 0
    assert s.label([at("fall", 100.4), at("fight", 120)], 1.0) == 2


def test_training_takes_only_current_model(tmp_path):
    s = Store(tmp_path / "f.sqlite")
    add(s, "old", 0, x=BAD)
    s.add({"id": "new", "incident_type": "fall", "camera_id": "c", "occurred_at": T0.timestamp() + 9, "times": [0], "sent": 1,
           "space": "m2", "x": GOOD, "raw": np.ones((2, 3))})
    s.label([Decision(False, "old"), Decision(True, "new")], 1.0)
    space, x, real, _ = s.training("fall")
    assert space == "m2" and x.shape == (1, DIM) and real.tolist() == [True] and np.allclose(x[0], GOOD)


# ---------- решения из BE ----------

@pytest.fixture
def backend():
    """BE: routes[путь] = функция(запрос, параметры) -> (код, ответ)."""
    routes, calls = {}, []

    class H(BaseHTTPRequestHandler):
        def _do(self):
            u = urlsplit(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append((u.path, self.headers.get("Authorization")))
            code, data = routes.get(u.path, lambda *a: (404, {}))(body, parse_qs(u.query))
            raw = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        do_GET = do_POST = _do

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{srv.server_address[1]}", routes=routes, calls=calls)
    srv.shutdown()
    srv.server_close()


def test_decisions_endpoint_with_ml_token(backend):
    backend.routes["/ml/decisions"] = lambda b, q: (200, {"items": [
        {"event_id": "e1", "status": "CLOSED"}, {"event_id": "e2", "status": "FALSE_ALARM"}, {"event_id": "e3", "status": "NOT_CONFIRMED"}]})
    got = BackendDecisions(backend.url, "ml-token").fetch(0)
    assert [(d.event_id, d.real) for d in got] == [("e1", True), ("e2", False)]
    assert backend.calls == [("/ml/decisions", "Bearer ml-token")]


def test_decisions_endpoint_pages(backend):
    pages = {None: ({"event_id": "e1", "status": "CONFIRMED"}, "c1"), "c1": ({"event_id": "e2", "status": "FALSE_ALARM"}, None)}

    def answer(b, q):
        item, nxt = pages[q.get("cursor", [None])[0]]
        assert q["limit"] == ["200"] and q["since"]
        return 200, {"items": [item], "next_cursor": nxt}
    backend.routes["/ml/decisions"] = answer
    got = BackendDecisions(backend.url, "ml-token").fetch(0)
    assert [(d.event_id, d.real) for d in got] == [("e1", True), ("e2", False)]
    assert [c[0] for c in backend.calls] == ["/ml/decisions", "/ml/decisions"]


def test_decisions_carry_on_next_poll_after_the_page_cap(backend, monkeypatch, caplog):
    import vision.feedback.labels as labels
    monkeypatch.setattr(labels, "PAGES", 2)
    nxt = {None: "c1", "c1": "c2", "c2": "c3", "c3": None}

    def answer(b, q):
        cursor = q.get("cursor", [None])[0]
        return 200, {"items": [{"event_id": f"after-{cursor}", "status": "CONFIRMED"}], "next_cursor": nxt[cursor]}
    backend.routes["/ml/decisions"] = answer
    src = BackendDecisions(backend.url, "ml-token")
    assert [d.event_id for d in src.fetch(0)] == ["after-None", "after-c1"]
    assert "дочитаем" in caplog.text
    # Продолжает с c2, а не с начала; дочитал — снова с начала.
    assert [d.event_id for d in src.fetch(0)] == ["after-c2", "after-c3"]
    assert [d.event_id for d in src.fetch(0)] == ["after-None", "after-c1"]


def test_feed_until_be_has_the_endpoint(backend):
    row = lambda s: {"status": s, "camera": {"code": "cam-1"}, "incident_type": "fall", "occurred_at": "2026-12-23T09:00:00Z"}  # noqa: E731
    backend.routes["/auth/login"] = lambda b, q: (200, {"token": "t"}) if json.loads(b)["password"] == "p" else (401, {})
    backend.routes["/incidents"] = lambda b, q: (200, {"items": [row("FALSE_ALARM")], "next_cursor": None} if "cursor" in q else
                                                 {"items": [row("CONFIRMED")], "next_cursor": "c"})
    src = BackendDecisions(backend.url, "ml", "op", "p")
    for _ in range(2):
        assert [(d.real, d.camera_id, d.occurred_at) for d in src.fetch(0)] == [(True, "cam-1", T0.timestamp()), (False, "cam-1", T0.timestamp())]
    paths = [c[0] for c in backend.calls]
    assert paths.count("/ml/decisions") == 1 and paths.count("/auth/login") == 1


def test_wrong_password_is_tried_once(backend):
    backend.routes["/auth/login"] = lambda b, q: (401, {})
    src = BackendDecisions(backend.url, "ml", "op", "bad")
    with pytest.raises(SourceError):
        src.fetch(0)
    assert src.fetch(0) == [] and [c[0] for c in backend.calls].count("/auth/login") == 1


def test_be_down_is_source_error():
    with pytest.raises(SourceError):
        BackendDecisions("http://127.0.0.1:9", "ml").fetch(0)


# ---------- узел ----------

def test_shadow_only_writes_down_its_opinion(tmp_path):
    fb = service(tmp_path)
    v = trained(fb, "shadow")
    assert fb.check(alarm(BAD)) == Verdict(True, None, None, v, True)
    assert fb.check(alarm(GOOD)).shadow_hold is False


def test_layer_on_holds_false_and_sends_every_fifth(tmp_path):
    fb = service(tmp_path, control_every=5)
    trained(fb)
    assert [fb.check(alarm(BAD)).send for _ in range(10)] == [False] * 4 + [True] + [False] * 4 + [True]
    assert fb.check(alarm(GOOD)).send and fb.check(alarm(BAD, force=True)).send
    assert fb.check(alarm(BAD, space="m2")).send and fb.check(alarm()).send          # другая модель; нет признаков
    assert fb.check(alarm(np.ones(3))).send                                          # ошибка слоя — тревога уходит


def test_fight_episode_is_one_control_decision(tmp_path):
    fb = service(tmp_path, control_every=2)
    trained(fb, kind="fight")
    ask = lambda ep: [fb.check(alarm(BAD, "fight", i, ep, "confirmation")).send for i in range(6)]          # noqa: E731
    assert ask("a") == [False] * 6 and ask("b") == [True] * 6 and ask("c") == [False] * 6
    assert fb.check(alarm(None, "fight", 0, "a", "suspicion")).send


def test_types_outside_learn_are_only_counted(tmp_path):
    fb = service(tmp_path, learn=["fall"])
    trained(fb, kind="fight")
    d = alarm(BAD, "fight", episode="a", event="confirmation")
    assert fb.check(d) == Verdict()
    fb.record(d, "e1", Verdict())
    fb.record(alarm(kind="fire"), "e2", Verdict())
    fb.drain()
    assert {r["incident_type"]: r["space"] for r in fb.store.rows()} == {"fight": "m1", "fire": None}


class Answers:
    """Оператор: ответы по event_id."""

    def __init__(self):
        self.items = []

    def fetch(self, since):
        return self.items


def feed(fb, src, n, real, start=0):
    for i in range(start, start + n):
        d = alarm(cloud(1, real, 10 + 2 * i)[0], t=i * 400)
        v = fb.check(d)
        fb.record(d, f"e{i}", v)
        src.items.append(Decision(real, f"e{i}"))
    fb.drain()
    fb.poll()


def test_node_trains_itself_and_enabling_is_up_to_human(tmp_path, capsys):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/app.yaml").write_text(yaml.safe_dump({"feedback": {
        "storage": "data/feedback", "reference": "weights/feedback", "learn": ["fall"], "poll_s": 60}}), encoding="utf-8")
    src = Answers()
    fb = service(tmp_path, src)
    feed(fb, src, 9, False)
    assert fb.versions.name("fall", "shadow") is None                    # меньше min_new
    feed(fb, src, 31, False, 9)
    feed(fb, src, 35, True, 40)
    assert fb.versions.name("fall", "on") is None and fb.versions.name("fall", "shadow")
    assert cli.main(["approve", "fall"], tmp_path) == 1 and "включать рано" in capsys.readouterr().out     # тени ещё мало
    feed(fb, src, 9, False, 75)
    fb.min_new = 1000
    feed(fb, src, 9, False, 84)
    assert cli.main(["approve", "fall"], tmp_path) == 0
    fb.versions.refresh()
    assert fb.versions.name("fall", "on") and not fb.check(alarm(BAD)).send
    assert cli.main(["status"], tmp_path) == 0 and "Падение" in capsys.readouterr().out
    assert cli.main(["off", "fall"], tmp_path) == 0
    fb.versions.refresh()
    assert fb.check(alarm(BAD)).send


def test_auto_enable(tmp_path):
    src = Answers()
    fb = service(tmp_path, src, auto_enable=True, limits={"min_false": 5, "min_real": 5, "min_shadow": 4})
    feed(fb, src, 6, False)
    feed(fb, src, 6, True, 6)
    assert fb.versions.name("fall", "shadow") and not fb.versions.name("fall", "on")
    feed(fb, src, 5, False, 12)
    assert fb.versions.name("fall", "on")


def test_confirmed_alarm_that_layer_called_false_turns_it_off(tmp_path):
    src = Answers()
    fb = service(tmp_path, src, control_every=1)
    v = trained(fb)
    d = alarm(BAD)
    fb.record(d, "e1", fb.check(d))
    src.items = [Decision(True, "e1")]
    fb.drain()
    fb.poll()
    assert fb.versions.name("fall", "on") is None and fb.check(alarm(BAD)).on_version is None
    assert v in (tmp_path / "data/feedback/journal.jsonl").read_text(encoding="utf-8")


def test_thread_survives_be_errors(tmp_path):
    class Down:
        n = 0

        def fetch(self, since):
            self.n += 1
            raise SourceError("нет связи")
    src = Down()
    fb = service(tmp_path, src, poll_s=0.05).start()
    fb.record(alarm(BAD), "e1", Verdict())
    end = time.monotonic() + 15
    while src.n < 2 and time.monotonic() < end:
        time.sleep(0.02)
    fb.stop()
    assert src.n >= 2 and len(fb.store.rows()) == 1


def test_shadow_stats_only_of_this_version():
    rows = [dict(real=r, shadow_version=v, shadow_hold=h) for r, v, h in
            [(0, "u2", 1), (0, "u2", 0), (1, "u2", 1), (None, "u2", 1), (1, "u1", 1), (0, "u2", None)]]
    assert shadow_stats(rows, "u2") == {"n": 3, "false": 2, "false_held": 1, "real_held": 1}


# ---------- конвейер и правила ----------

class HoldRule(FakeRule):
    held = None

    def on_held(self, dets, quiet):
        self.held = (len(dets), quiet)


@pytest.mark.parametrize("send", [True, False])
def test_pipeline_held_alarm_goes_nowhere(send):
    log, saved = [], []
    p = make(log, cams=("a",), rules={"a": [HoldRule(log, "a")]}, faces=True)
    p._emit_event = lambda rule, d: SimpleNamespace(event_id="e", incident_type="fall", model_version="m")
    p.feedback = SimpleNamespace(clips=None, check=lambda d: Verdict(send), record=lambda d, i, v, m="": saved.append(i))
    out = p.process([frame("a")])[0]
    assert len(out.events) == send and (("on_event", "a") in log) == send and saved == (["e"] if send else [None])
    assert p.rules["a"][0].held == (None if send else (1, True)) and p.metrics.held["a"] == (not send)


def play_held(script, held_max_s=5.0, **params):
    """Каждую тревогу, кроме force, придерживает слой."""
    r, out = Scripted(script, fall_thr=0.9, still_s=2.0, held_max_s=held_max_s, **params), []
    update = r.update

    def step(ctx):
        got = update(ctx)
        held = [d for d in got if not d.force]
        if held:
            r.on_held(held, quiet=len(held) == len(got))
        out.extend(got)
        return got
    r.update = step
    run(r, len(script))
    return [((d.occurred_at - out[0].occurred_at).total_seconds(), d.force) for d in out]


def test_held_fall_still_lying_is_sent_anyway():
    fall = [OTHER] * 8 + [FALLING] * 3
    assert play_held(fall + [GROUND] * 120) == [(0.0, False), (5.0, True)]
    assert play_held(fall + [GROUND] * 30 + [OTHER] * 90) == [(0.0, False)]          # встал — ложная и есть


def test_held_fall_does_not_silence_camera():
    one = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 24 + [OTHER] * 20
    assert len(play_held(one + one, repeat_s=300)) == 2
    assert len(run(Scripted(one + one, fall_thr=0.9, still_s=2.0, repeat_s=300), len(one) * 2)) == 1


def test_fall_event_carries_features_and_be_does_not_get_them():
    from vision.events.builder import event_from_detection
    script = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 30
    r = Scripted(script, fall_thr=0.9, still_s=2.0)
    r.scorer = SimpleNamespace(learn=lambda fell, now: Learn("m", np.r_[fell.sum(), now.sum()], np.stack([fell, now])))
    d = run(r, len(script))[0]
    assert d.learn.raw.shape[0] == 2 and not np.array_equal(*d.learn.raw)
    assert b"learn" not in event_from_detection(d, "run", "v").to_bytes()


def test_hidden_features_are_those_before_last_layer():
    import torch

    from vision.rules.fall_model import FEAT, STEPS, _Ensemble, make_net
    nets = [make_net(8).eval() for _ in range(3)]
    x = np.random.default_rng(0).normal(size=(4, STEPS, FEAT)).astype(np.float32)
    got = _Ensemble([n.state_dict() for n in nets])(x, hidden=True)
    with torch.inference_mode():
        want = np.concatenate([n.gru(n.inp(torch.from_numpy(x)))[0].mean(1).numpy() for n in nets], 1)
    assert got.shape == (4, 3 * 16) and np.allclose(got, want, atol=1e-5)


def test_held_fight_is_checked_again():
    class Stage2:
        needs_images, space, last_features = False, "j2", np.ones(3)

        def score(self, *a):
            return 0.9
    params = dict(suspect_thr=0.5, confirm_thr=0.85, confirm_every_s=1.0, repeat_s=300)

    def play(hold):
        from vision.rules import RULES
        rule, out = RULES["fight"], []

        class Held(rule):
            def __init__(self, cid, p):
                super().__init__(cid, p)
                self.confirm_scorer = Stage2()

            def update(self, ctx):
                got = super().update(ctx)
                c = [d for d in got if d.event_type == "confirmation"]
                if c and hold:
                    self.on_held(c, quiet=True)
                out.extend(c)
                return got
        RULES["fight"] = Held
        try:
            scene(fighting(6), **params)
        finally:
            RULES["fight"] = rule
        return out
    assert len(play(False)) == 1
    again = play(True)
    assert len(again) >= 3 and len({d.episode_id for d in again}) == 1 and again[0].learn.space == "j2"


def test_config_is_safe_by_default():
    cfg = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))["feedback"]
    assert cfg["auto_enable"] is False and cfg["learn"] == ["fall"] and cfg["limits"]["min_real"] >= 30
    assert cfg["clips"]["enabled"] is False and cfg["clips"]["cameras"] == []              # видео людей — только явно
