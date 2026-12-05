"""The ML node heartbeat, as received over MQTT (ML's heartbeat.schema.json).

    videoanalytics/v1/ml/{node_id}/heartbeat

Every 5 s at QoS 0, never retained: {"status": "online", ...}. When the
node's connection ends, the broker sends its Last Will at QoS 1:
{"status": "offline"} without sent_at.

A heartbeat that fails these checks is logged and dropped, never kept as a
dead letter: the next one comes 5 s later and says the same.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from app.domain.analytics import node_id_valid
from app.mqtt.events import schema_supported

HEARTBEAT_TOPICS = "videoanalytics/v1/ml/+/heartbeat"
_TOPIC_PREFIX = "videoanalytics/v1/ml/"
_TOPIC_SUFFIX = "/heartbeat"

# Limits that keep one row small. ML has a handful of cameras and rules; a
# list far longer than these is a fault, not a large site.
MAX_CAMERAS = 256
MAX_RULES = 32
MAX_RULE_NAME = 64
MAX_RULE_STATE = 256
_INT32_MAX = 2**31 - 1
# Saved by the database driver as -infinity, which comes back without a
# timezone.
_MIN_TIME = datetime.min.replace(tzinfo=UTC)


def _without_nul(value: str) -> str:
    # Postgres text and jsonb cannot store U+0000.
    if "\x00" in value:
        raise ValueError("text must not contain U+0000")
    return value


def _valid_id(value: str) -> str:
    if not node_id_valid(value):
        raise ValueError("must be 1..128 of A-Z a-z 0-9 . _ : -")
    return value


def _real_time(value: datetime) -> datetime:
    if value == _MIN_TIME:
        raise ValueError("not a real time")
    return value


def _at_most_int32(value: int) -> int:
    # A count since ML started, kept for diagnostics in a 32-bit column. A
    # larger one is capped, not refused: refusing would drop every heartbeat
    # from then on and show analytics as lost.
    return min(value, _INT32_MAX)


Id = Annotated[str, AfterValidator(_valid_id)]
Text = Annotated[str, AfterValidator(_without_nul)]


class ReportedStatus(StrEnum):
    ONLINE = "online"
    OFFLINE = "offline"


# extra="ignore": a field added in schema 1.1 must not drop the heartbeat.
# strict: "5" is not a number; JSON strings still parse into datetime and
# enum fields.
_CONFIG = ConfigDict(extra="ignore", strict=True, frozen=True)


class CameraReport(BaseModel):
    """One camera as the node sees it: is its stream coming in."""

    model_config = _CONFIG

    camera_id: Id
    status: ReportedStatus
    # Each detection rule and its state: {"fight": "on", "fire": "off: ..."}
    rules: dict[
        Annotated[Text, Field(min_length=1, max_length=MAX_RULE_NAME)],
        Annotated[Text, Field(max_length=MAX_RULE_STATE)],
    ] = Field(default_factory=dict, max_length=MAX_RULES)


class Heartbeat(BaseModel):
    model_config = _CONFIG

    schema_version: str
    node_id: Id
    # Changes on every ML start.
    run_id: Id
    status: ReportedStatus
    # ML's clock; None in the Last Will.
    sent_at: Annotated[AwareDatetime, AfterValidator(_real_time)] | None = None
    model_version: Annotated[Text, Field(max_length=128)] | None = None
    cameras: list[CameraReport] = Field(default_factory=list, max_length=MAX_CAMERAS)
    dropped_stale: (
        Annotated[int, Field(ge=0), AfterValidator(_at_most_int32)] | None
    ) = None

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if not schema_supported(self.schema_version):
            raise ValueError("unsupported schema version")
        codes = [camera.camera_id for camera in self.cameras]
        if len(codes) != len(set(codes)):
            # Which of the two would be right is unknown.
            raise ValueError("camera_id repeated")
        return self


class InvalidHeartbeat(Exception):
    """The message is not a heartbeat BE accepts.

    The text holds field paths and rule messages only, never input values:
    it goes to the log.
    """


def parse_heartbeat(raw: bytes) -> Heartbeat:
    """Parses one message; raises InvalidHeartbeat."""
    try:
        return Heartbeat.model_validate_json(raw)
    except ValidationError as error:
        problems = sorted(
            {_path(item["loc"]) for item in error.errors(include_url=False)}
        )
        # Not JSON, or a rule of the whole message, shows as "message".
        raise InvalidHeartbeat(f"invalid fields: {', '.join(problems)}") from None


def _path(loc: tuple[int | str, ...]) -> str:
    parts: list[str] = []
    for part in loc:
        parts.append(str(part))
        if part == "rules":
            break  # what follows is a rule name: ML's input, not a field
    return ".".join(parts) or "message"


def node_of(topic: str) -> str | None:
    """The node_id in a heartbeat topic, or None for another topic."""
    if not (topic.startswith(_TOPIC_PREFIX) and topic.endswith(_TOPIC_SUFFIX)):
        return None
    node = topic[len(_TOPIC_PREFIX) : -len(_TOPIC_SUFFIX)]
    return node if node and "/" not in node else None
