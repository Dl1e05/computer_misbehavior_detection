"""Parsing ML heartbeats (ML's heartbeat.schema.json)."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from app.mqtt.heartbeat import (
    MAX_CAMERAS,
    MAX_RULE_NAME,
    MAX_RULE_STATE,
    MAX_RULES,
    InvalidHeartbeat,
    ReportedStatus,
    node_of,
    parse_heartbeat,
)

SECRET = "secret-value-9f3a"


def heartbeat(**changes: Any) -> bytes:
    return json.dumps(
        {
            "schema_version": "1.0",
            "node_id": "ml-node-1",
            "run_id": "ml-node-1-20261121T050112Z-7f3a",
            "status": "online",
            "sent_at": "2026-11-21T05:15:32.480Z",
            "model_version": "fight-temporal-1.3.0",
            "cameras": [
                {"camera_id": "cam-01", "status": "online", "rules": {"fight": "on"}},
                {
                    "camera_id": "cam-03",
                    "status": "offline",
                    "rules": {"fire": "off: no weights"},
                },
            ],
            "dropped_stale": 0,
        }
        | changes
    ).encode()


def camera(**changes: Any) -> dict[str, Any]:
    return {"camera_id": "cam-01", "status": "online"} | changes


def test_full_heartbeat() -> None:
    parsed = parse_heartbeat(heartbeat())

    assert parsed.node_id == "ml-node-1"
    assert parsed.run_id == "ml-node-1-20261121T050112Z-7f3a"
    assert parsed.status is ReportedStatus.ONLINE
    assert parsed.sent_at == datetime(2026, 11, 21, 5, 15, 32, 480000, tzinfo=UTC)
    assert parsed.model_version == "fight-temporal-1.3.0"
    assert [(c.camera_id, c.status) for c in parsed.cameras] == [
        ("cam-01", ReportedStatus.ONLINE),
        ("cam-03", ReportedStatus.OFFLINE),
    ]
    assert parsed.cameras[1].rules == {"fire": "off: no weights"}
    assert parsed.dropped_stale == 0


def test_last_will_has_only_the_required_fields() -> None:
    raw = json.dumps(
        {
            "schema_version": "1.0",
            "node_id": "ml-node-1",
            "run_id": "run-1",
            "status": "offline",
        }
    ).encode()

    parsed = parse_heartbeat(raw)

    assert parsed.status is ReportedStatus.OFFLINE
    assert parsed.sent_at is None
    assert parsed.model_version is None
    assert parsed.cameras == []
    assert parsed.dropped_stale is None


def test_a_camera_without_rules_has_none() -> None:
    parsed = parse_heartbeat(heartbeat(cameras=[camera()]))
    assert parsed.cameras[0].rules == {}


def test_newer_minor_version_and_new_fields_are_accepted() -> None:
    parsed = parse_heartbeat(heartbeat(schema_version="1.4", gpu_load=0.3))
    assert parsed.node_id == "ml-node-1"


def test_a_huge_dropped_count_is_capped_not_refused() -> None:
    # Refusing it would drop every heartbeat from then on.
    parsed = parse_heartbeat(heartbeat(dropped_stale=2**40))
    assert parsed.dropped_stale == 2**31 - 1


def test_the_last_will_needs_no_time_but_a_given_one_is_checked() -> None:
    will = {"schema_version": "1.0", "node_id": "n", "run_id": "r", "status": "offline"}
    assert parse_heartbeat(json.dumps(will).encode()).sent_at is None
    with pytest.raises(InvalidHeartbeat, match="sent_at"):
        parse_heartbeat(json.dumps(will | {"sent_at": "2026-11-21T05:15:32"}).encode())


def test_largest_storable_time_is_accepted() -> None:
    parsed = parse_heartbeat(heartbeat(sent_at="9999-12-31T23:59:59.999998Z"))
    assert parsed.sent_at is not None


def test_long_rules_are_cut_not_refused() -> None:
    # Rules are diagnostics; refusing them would show a working node as lost.
    # ML's fire rule state holds a weights file path of any length.
    rules = {
        "fire": "off: no weights " + "/very/long/path" * 40,
        "n" * (MAX_RULE_NAME + 10): "on",
        "with\x00nul": "a\x00b",
        "": "dropped: no name",
        "\x00": "dropped too",
    }
    parsed = parse_heartbeat(heartbeat(cameras=[camera(rules=rules)]))

    assert parsed.cameras[0].rules == {
        "fire": ("off: no weights " + "/very/long/path" * 40)[:MAX_RULE_STATE],
        "n" * MAX_RULE_NAME: "on",
        "withnul": "ab",
    }


def test_only_the_first_rules_are_kept() -> None:
    rules = {f"r{i:02}": "on" for i in range(MAX_RULES + 5)}

    parsed = parse_heartbeat(heartbeat(cameras=[camera(rules=rules)]))

    assert list(parsed.cameras[0].rules) == [f"r{i:02}" for i in range(MAX_RULES)]


def test_limits_themselves_are_accepted() -> None:
    rules = {f"r{i}": "x" * MAX_RULE_STATE for i in range(MAX_RULES - 1)}
    rules["n" * MAX_RULE_NAME] = "on"
    cameras = [camera(camera_id=f"cam-{i}") for i in range(MAX_CAMERAS - 1)]
    cameras.append(camera(camera_id="cam-x", rules=rules))

    parsed = parse_heartbeat(heartbeat(cameras=cameras, model_version="m" * 128))

    assert len(parsed.cameras) == MAX_CAMERAS
    assert parsed.cameras[-1].rules == rules


@pytest.mark.parametrize(
    "raw, field",
    [
        pytest.param(b"not json", "message", id="not-json"),
        pytest.param(b"[]", "message", id="not-an-object"),
        pytest.param(heartbeat(schema_version="2.0"), "message", id="schema-2"),
        pytest.param(heartbeat(schema_version="1"), "message", id="schema-no-minor"),
        pytest.param(heartbeat(node_id=None), "node_id", id="node-null"),
        pytest.param(heartbeat(node_id=""), "node_id", id="node-empty"),
        pytest.param(heartbeat(node_id="ml node"), "node_id", id="node-space"),
        pytest.param(heartbeat(node_id="x" * 129), "node_id", id="node-long"),
        pytest.param(heartbeat(node_id="ml-1\n"), "node_id", id="node-newline"),
        pytest.param(heartbeat(run_id="run/1"), "run_id", id="run-slash"),
        pytest.param(heartbeat(status="lost"), "status", id="status-unknown"),
        pytest.param(heartbeat(sent_at="2026-11-21T05:15:32"), "sent_at", id="naive"),
        pytest.param(
            heartbeat(sent_at="0001-01-01T00:00:00Z"), "sent_at", id="min-time"
        ),
        pytest.param(
            heartbeat(sent_at="9999-12-31T23:59:59.999999Z"), "sent_at", id="max-time"
        ),
        # Not UTC: ML's contract says Z. Near year 1 such an offset would
        # also overflow the database driver.
        pytest.param(
            heartbeat(sent_at="2026-11-21T10:15:32.480+05:00"), "sent_at", id="offset"
        ),
        pytest.param(
            heartbeat(sent_at="0001-01-01T00:30:00+01:00"), "sent_at", id="offset-min"
        ),
        # ML's contract: invalid/heartbeat_online_without_time.json
        pytest.param(heartbeat(sent_at=None), "message", id="online-no-time"),
        pytest.param(heartbeat(model_version="m" * 129), "model_version", id="mv"),
        pytest.param(heartbeat(model_version="a\x00b"), "model_version", id="nul"),
        pytest.param(heartbeat(dropped_stale=-1), "dropped_stale", id="negative"),
        pytest.param(heartbeat(dropped_stale="5"), "dropped_stale", id="text-count"),
        pytest.param(heartbeat(cameras={}), "cameras", id="cameras-object"),
        pytest.param(
            heartbeat(
                cameras=[camera(camera_id=f"c{i}") for i in range(MAX_CAMERAS + 1)]
            ),
            "cameras",
            id="too-many-cameras",
        ),
        pytest.param(
            heartbeat(cameras=[camera(), camera(status="offline")]),
            "message",
            id="camera-twice",
        ),
        pytest.param(
            heartbeat(cameras=[camera(camera_id="cam 1")]),
            "cameras.0.camera_id",
            id="camera-id",
        ),
        pytest.param(
            heartbeat(cameras=[camera(status="error")]),
            "cameras.0.status",
            id="camera-status",
        ),
        pytest.param(
            heartbeat(cameras=[camera(rules={"fight": True})]),
            "cameras.0.rules",
            id="rule-not-text",
        ),
    ],
)
def test_invalid_heartbeats_are_refused(raw: bytes, field: str) -> None:
    with pytest.raises(InvalidHeartbeat) as refused:
        parse_heartbeat(raw)
    assert field in str(refused.value)


@pytest.mark.parametrize(
    "raw",
    [
        heartbeat(model_version="m" * 120 + SECRET),
        # Pydantic puts a dict key in the error path.
        heartbeat(cameras=[camera(rules={SECRET: True})]),
        heartbeat(sent_at=None, model_version=SECRET),
        heartbeat(node_id=SECRET + " "),
    ],
)
def test_the_reason_never_holds_input(raw: bytes) -> None:
    # It goes to the log.
    with pytest.raises(InvalidHeartbeat) as refused:
        parse_heartbeat(raw)
    assert SECRET not in str(refused.value)


@pytest.mark.parametrize(
    "topic, node",
    [
        ("videoanalytics/v1/ml/ml-node-1/heartbeat", "ml-node-1"),
        ("videoanalytics/v1/ml//heartbeat", None),
        ("videoanalytics/v1/ml/a/b/heartbeat", None),
        ("videoanalytics/v1/cameras/cam-01/events", None),
        ("videoanalytics/v1/ml/ml-node-1/status", None),
    ],
)
def test_node_of_a_topic(topic: str, node: str | None) -> None:
    assert node_of(topic) == node
