from enum import StrEnum
from typing import Any


class AuditResult(StrEnum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    DENIED = "DENIED"


class AuditObjectType(StrEnum):
    INCIDENT = "incident"
    PARTICIPANT = "participant"
    IDENTIFICATION = "identification"
    PERSON = "person"
    CONSENT = "consent"
    CLIP = "clip"
    CAMERA = "camera"
    ZONE = "zone"
    EVENT = "event"
    USER = "user"
    # An ML node in analytics_nodes; object_id is its node_id.
    ML_NODE = "ml_node"


# Entries about incidents and their data, whoever made them (SRS §10 row
# 22): the Head of Security sees all of them.
INCIDENT_OBJECT_TYPES = frozenset(
    {
        AuditObjectType.INCIDENT,
        AuditObjectType.CLIP,
        AuditObjectType.PARTICIPANT,
        AuditObjectType.EVENT,
    }
)
# Entries about identification (row 23): the Head of Security only, never
# anyone else, not even their own (SRS §8.9).
IDENTIFICATION_OBJECT_TYPES = frozenset({AuditObjectType.IDENTIFICATION})


def audit_context(request_id: str | None, **values: Any) -> dict[str, Any]:
    """An entry's access_context: the request id (SRS §8.11) and more.

    Missing values are left out rather than stored as null, so every entry
    has the same shape whether or not a value was known.
    """
    context = {"request_id": request_id, **values}
    return {key: value for key, value in context.items() if value is not None}
