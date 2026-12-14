"""The ML face message (ML contract; SRS V15)."""

import json
import math
import uuid
from typing import Any

import pytest

from app.domain.event import FailureCode
from app.domain.face import EMBEDDING_DIM
from app.domain.identification import SnapshotQuality
from app.mqtt.events import Rejection
from app.mqtt.faces import FaceMessage, parse_face_message

# A value that must never appear in a rejection detail; 512 of them are
# not a unit vector.
SECRET = 0.0123456789


def unit() -> list[float]:
    """A unit vector: every value 1/sqrt(512)."""
    return [1 / math.sqrt(EMBEDDING_DIM)] * EMBEDDING_DIM


def message(**changes: Any) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "event_id": str(uuid.uuid4()),
        "camera_id": "cam-01",
        "track_id": 17,
        "snapshot_ref": "snapshots/cam-01/17.jpg",
        "snapshot_quality": "ok",
        "quality_score": 0.82,
        "embedding": unit(),
        "embedding_model_version": "insightface-buffalo_l-1.0",
    } | changes


def parse(payload: dict[str, Any]) -> FaceMessage | Rejection:
    return parse_face_message(json.dumps(payload).encode())


def rejected(payload: dict[str, Any]) -> FailureCode:
    result = parse(payload)
    assert isinstance(result, Rejection), result
    return result.code


def test_usable_face_is_parsed() -> None:
    result = parse(message())

    assert isinstance(result, FaceMessage)
    assert result.snapshot_quality is SnapshotQuality.OK
    assert result.vector() == (unit(), "insightface-buffalo_l-1.0")


def test_no_usable_face_needs_no_vector() -> None:
    result = parse(
        message(
            snapshot_quality="no_usable_face",
            embedding=None,
            embedding_model_version=None,
            snapshot_ref=None,
            quality_score=None,
        )
    )

    assert isinstance(result, FaceMessage)
    assert result.vector() is None


def test_a_vector_sent_with_no_usable_face_is_never_used() -> None:
    # Not checked and not kept: ML said the face is not usable.
    result = parse(message(snapshot_quality="no_usable_face", embedding=[1.0]))

    assert isinstance(result, FaceMessage)
    assert result.vector() is None


def test_whole_numbers_in_the_vector_are_accepted() -> None:
    vector: list[Any] = [1] + [0] * (EMBEDDING_DIM - 1)

    result = parse(message(embedding=vector))

    assert isinstance(result, FaceMessage)


def test_unknown_fields_are_ignored() -> None:
    # Schema 1.x may add fields (V3).
    assert isinstance(parse(message(schema_version="1.3", new_field=1)), FaceMessage)


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        pytest.param({"schema_version": "2.0"}, FailureCode.UNSUPPORTED_SCHEMA),
        pytest.param({"schema_version": None}, FailureCode.MISSING_FIELD),
        pytest.param(
            {"event_id": str(uuid.uuid1())}, FailureCode.INVALID_EVENT_ID, id="uuid1"
        ),
        pytest.param({"event_id": "x"}, FailureCode.INVALID_EVENT_ID),
        pytest.param({"camera_id": ""}, FailureCode.UNKNOWN_CAMERA),
        pytest.param({"camera_id": "cam\x00"}, FailureCode.UNKNOWN_CAMERA, id="nul"),
        pytest.param({"track_id": -1}, FailureCode.INVALID_PARTICIPANTS),
        pytest.param({"track_id": "17"}, FailureCode.INVALID_PARTICIPANTS),
        pytest.param({"track_id": 2**63}, FailureCode.INVALID_PARTICIPANTS),
        pytest.param({"snapshot_quality": "good"}, FailureCode.INVALID_EMBEDDING),
        pytest.param({"quality_score": 1.5}, FailureCode.INVALID_EMBEDDING),
        pytest.param({"embedding": None}, FailureCode.INVALID_EMBEDDING, id="no-vec"),
        pytest.param(
            {"embedding_model_version": None},
            FailureCode.INVALID_EMBEDDING,
            id="no-version",
        ),
        pytest.param(
            {"embedding_model_version": "  "},
            FailureCode.INVALID_EMBEDDING,
            id="blank-version",
        ),
        pytest.param({"embedding": unit()[:-1]}, FailureCode.INVALID_EMBEDDING),
        pytest.param(
            {"embedding": [0.5] + [0.0] * (EMBEDDING_DIM - 1)},
            FailureCode.INVALID_EMBEDDING,
            id="not-unit",
        ),
        pytest.param(
            {"embedding": ["x"] * EMBEDDING_DIM},
            FailureCode.INVALID_EMBEDDING,
            id="text",
        ),
        pytest.param({"snapshot_ref": ""}, FailureCode.INVALID_FIELD),
        pytest.param({"snapshot_ref": "a" * 513}, FailureCode.INVALID_FIELD),
        pytest.param({"snapshot_ref": "a\x00"}, FailureCode.INVALID_FIELD, id="nul"),
    ],
)
def test_faults(changes: dict[str, Any], code: FailureCode) -> None:
    assert rejected(message(**changes)) is code


@pytest.mark.parametrize(
    "field",
    ["schema_version", "event_id", "camera_id", "track_id", "snapshot_quality"],
)
def test_required_fields(field: str) -> None:
    payload = message()
    del payload[field]

    assert rejected(payload) is FailureCode.MISSING_FIELD


@pytest.mark.parametrize(
    "raw",
    [b"not json", b"[1, 2]", b"\xff", b'"text"'],
)
def test_not_a_json_object(raw: bytes) -> None:
    result = parse_face_message(raw)

    assert isinstance(result, Rejection)
    assert result.code is FailureCode.MALFORMED_JSON


def test_nan_in_the_vector_is_refused() -> None:
    raw = json.dumps(message()).replace(str(unit()[0]), "NaN", 1).encode()

    result = parse_face_message(raw)

    assert isinstance(result, Rejection)
    assert result.code is FailureCode.INVALID_EMBEDDING


def test_earliest_code_wins() -> None:
    # V4 (event id) before V15 (vector).
    assert (
        rejected(message(event_id="x", embedding=[1.0])) is FailureCode.INVALID_EVENT_ID
    )


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"embedding": [SECRET] * 511}, id="short"),
        pytest.param({"embedding": [SECRET] * EMBEDDING_DIM}, id="not-unit"),
        pytest.param({"embedding": [SECRET, "x"]}, id="text"),
        pytest.param({"embedding_model_version": SECRET}, id="version"),
    ],
)
def test_detail_never_holds_face_values(changes: dict[str, Any]) -> None:
    result = parse(message(**changes))

    assert isinstance(result, Rejection)
    assert str(SECRET) not in result.detail
    assert "0.0123" not in result.detail
