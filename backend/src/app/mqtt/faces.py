"""The ML → BE face message, as received over MQTT (ML contract).

One message per (event, participant): the face crop's verdict and, if a
face was usable, its vector. It travels on a topic of its own,
videoanalytics/v1/cameras/{camera_id}/participants, so an event never
carries face data (V14). This module checks what can be checked on the
message alone; which participant it belongs to needs the database
(app.services.identification).

The vector is biometric data: it never goes to logs, errors or dead
letters. Rejection.detail is built from field paths and messages only.
"""

import uuid
from typing import Self

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import ErrorDetails, PydanticCustomError

from app.domain.event import FailureCode
from app.domain.face import vector_problem
from app.domain.identification import SnapshotQuality
from app.mqtt.events import CONTRACT_CONFIG, Rejection, schema_supported
from app.mqtt.limits import INT64_MAX, without_nul

FACE_TOPICS = "videoanalytics/v1/cameras/+/participants"


def _fail(code: FailureCode, message: str) -> PydanticCustomError:
    return PydanticCustomError(code.value, message)


class FaceMessage(BaseModel):
    model_config = CONTRACT_CONFIG

    schema_version: str = Field(min_length=1)
    # The event whose participant this is; not an id of this message.
    event_id: uuid.UUID
    camera_id: str = Field(min_length=1, max_length=128)
    track_id: int = Field(ge=0, le=INT64_MAX)
    snapshot_quality: SnapshotQuality
    # ML's measure of the crop; not an identity score.
    quality_score: float | None = Field(default=None, ge=0, le=1)
    # Storage key of the face crop, not a URL.
    snapshot_ref: str | None = Field(default=None, min_length=1, max_length=512)
    embedding: list[float] | None = None
    embedding_model_version: str | None = Field(
        default=None, min_length=1, max_length=128, pattern=r"\S"
    )

    @field_validator("*")
    @classmethod
    def _no_nul(cls, value: object) -> object:
        return without_nul(value)

    @field_validator("schema_version")
    @classmethod
    def _supported_schema(cls, value: str) -> str:
        if not schema_supported(value):
            raise _fail(FailureCode.UNSUPPORTED_SCHEMA, "unsupported schema version")
        return value

    @field_validator("event_id")
    @classmethod
    def _uuid_v4(cls, value: uuid.UUID) -> uuid.UUID:
        if value.version != 4:
            raise _fail(FailureCode.INVALID_EVENT_ID, "event_id must be a UUID v4")
        return value

    @model_validator(mode="after")
    def _usable_face_has_a_vector(self) -> Self:
        # V15. Only a usable face is compared; with no_usable_face a vector
        # sent anyway is never used (see vector()), so it is not checked.
        if self.snapshot_quality is not SnapshotQuality.OK:
            return self
        if self.embedding is None or self.embedding_model_version is None:
            raise _fail(
                FailureCode.INVALID_EMBEDDING,
                "a usable face needs embedding and embedding_model_version",
            )
        problem = vector_problem(self.embedding)
        if problem is not None:
            # The text names lengths only, never values.
            raise _fail(FailureCode.INVALID_EMBEDDING, problem)
        return self

    def vector(self) -> tuple[list[float], str] | None:
        """The vector and its model version, or None if no face is usable."""
        if (
            self.snapshot_quality is not SnapshotQuality.OK
            or self.embedding is None
            or self.embedding_model_version is None
        ):
            return None
        return self.embedding, self.embedding_model_version


# Codes for field errors that are not rule errors of their own.
_FIELD_CODES: dict[str, FailureCode] = {
    "schema_version": FailureCode.UNSUPPORTED_SCHEMA,
    "event_id": FailureCode.INVALID_EVENT_ID,
    "camera_id": FailureCode.UNKNOWN_CAMERA,
    "track_id": FailureCode.INVALID_PARTICIPANTS,
    "snapshot_quality": FailureCode.INVALID_EMBEDDING,
    "quality_score": FailureCode.INVALID_EMBEDDING,
    "embedding": FailureCode.INVALID_EMBEDDING,
    "embedding_model_version": FailureCode.INVALID_EMBEDDING,
}
_RANK = {code: rank for rank, code in enumerate(FailureCode)}
_FAILURE_CODES = {code.value for code in FailureCode}


def _code_for(error: ErrorDetails) -> FailureCode:
    loc = error["loc"]
    if error["type"] in _FAILURE_CODES:
        return FailureCode(error["type"])
    if error["type"] == "json_invalid" or loc == ():
        return FailureCode.MALFORMED_JSON
    field = FaceMessage.model_fields.get(str(loc[0]))
    if error["type"] == "missing" or (
        len(loc) == 1
        and "input" in error
        and error["input"] is None
        and field is not None
        and field.is_required()
    ):
        return FailureCode.MISSING_FIELD
    return _FIELD_CODES.get(str(loc[0]), FailureCode.INVALID_FIELD)


def parse_face_message(raw: bytes) -> FaceMessage | Rejection:
    """Validate one face message: the message, or the earliest failure code."""
    try:
        return FaceMessage.model_validate_json(raw)
    except ValidationError as error:
        errors = error.errors(include_url=False)
    coded = [(_code_for(item), item) for item in errors]
    code, first = min(coded, key=lambda pair: _RANK[pair[0]])
    # Path and message only: the input may be a vector.
    path = ".".join(str(part) for part in first["loc"]) or "message"
    return Rejection(code=code, detail=f"{path}: {first['msg']}")
