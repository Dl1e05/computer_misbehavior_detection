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


def audit_context(request_id: str | None, **values: Any) -> dict[str, Any]:
    """An entry's access_context: the request id (SRS §8.11) and more.

    Missing values are left out rather than stored as null, so every entry
    has the same shape whether or not a value was known.
    """
    context = {"request_id": request_id, **values}
    return {key: value for key, value in context.items() if value is not None}
