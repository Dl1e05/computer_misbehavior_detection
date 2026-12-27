from enum import StrEnum

from app.domain.incident import IncidentType


class EventType(StrEnum):
    """Stage of an ML event (SRS §7.2; mapping to transitions is OQ-19)."""

    SUSPICION = "suspicion"
    CONFIRMATION = "confirmation"
    DETECTION = "detection"


class FailureCode(StrEnum):
    """Why an event was rejected (SRS §7.4), in check order V1..V17."""

    MALFORMED_JSON = "MALFORMED_JSON"
    MISSING_FIELD = "MISSING_FIELD"
    UNSUPPORTED_SCHEMA = "UNSUPPORTED_SCHEMA"
    INVALID_EVENT_ID = "INVALID_EVENT_ID"
    INVALID_EVENT_TYPE = "INVALID_EVENT_TYPE"
    INVALID_INCIDENT_TYPE = "INVALID_INCIDENT_TYPE"
    INVALID_STAGE_TYPE_PAIR = "INVALID_STAGE_TYPE_PAIR"
    UNKNOWN_CAMERA = "UNKNOWN_CAMERA"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    INVALID_ZONE = "INVALID_ZONE"
    INVALID_PARTICIPANTS = "INVALID_PARTICIPANTS"
    INVALID_CONFIDENCE = "INVALID_CONFIDENCE"
    BIOMETRIC_NOT_ALLOWED = "BIOMETRIC_NOT_ALLOWED"
    INVALID_EMBEDDING = "INVALID_EMBEDDING"
    # Proposed, not in the SRS: an unusable value in a field that has no code
    # of its own (e.g. model_version too long). Ranked after V1..V15, so it
    # never hides a real rule failure.
    INVALID_FIELD = "INVALID_FIELD"
    DUPLICATE_EVENT = "DUPLICATE_EVENT"
    EVENT_ID_CONFLICT = "EVENT_ID_CONFLICT"
    INVALID_TRANSITION = "INVALID_TRANSITION"
    # A face message for a participant whose incident may not be searched
    # (P1/P2, SRS §11.1): a suspicion, or one closed as not an incident.
    IDENTIFICATION_NOT_ALLOWED = "IDENTIFICATION_NOT_ALLOWED"
    # Proposed, not in the SRS: the message failed to save several times for
    # a reason other than a lost connection (a bug or a value Postgres
    # refuses). Only its hash is kept. Never returned by parse_event.
    PROCESSING_ERROR = "PROCESSING_ERROR"


# V7: which incident types each stage may carry (OQ-19 interpretation).
INCIDENT_TYPES_BY_EVENT_TYPE: dict[EventType, frozenset[IncidentType]] = {
    EventType.SUSPICION: frozenset({IncidentType.FIGHT}),
    EventType.CONFIRMATION: frozenset({IncidentType.FIGHT}),
    EventType.DETECTION: frozenset(
        {
            IncidentType.ZONE_INTRUSION,
            IncidentType.FALL,
            IncidentType.FIRE,
            IncidentType.OBJECT_TAKEN,
        }
    ),
}

# Stages that create an Incident in NEW (a suspicion never does).
INCIDENT_CREATING_EVENT_TYPES = frozenset({EventType.DETECTION, EventType.CONFIRMATION})

# V12: fire may be detected without any person in view.
TYPES_WITHOUT_PARTICIPANTS = frozenset({IncidentType.FIRE})

# The event's own box is kept: where the fire is, or where the taken thing
# lay. Other types have boxes on their participants only. A taken thing
# still needs the person who took it (V12): their face is what to check.
TYPES_WITH_EVENT_BBOX = frozenset({IncidentType.FIRE, IncidentType.OBJECT_TAKEN})

# V3: major versions of the event schema this BE understands.
SUPPORTED_SCHEMA_MAJORS = frozenset({1})
