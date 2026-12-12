"""The Face DB: persons, their consents and face vectors (SRS §11.8, §12.2).

Only the Administrator manages it (rows 17-20). A person may be searched
only while a consent allows it (BE-FR-39, ТЗ §10.3); everything here exists
to keep that true.
"""

import math
from array import array
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum

# Length of a face vector: the InsightFace model's (ML contract, 512). The
# column is built with it, so changing it needs a migration, not a setting.
EMBEDDING_DIM = 512
# The scope a consent must name for identification search (§11.8).
IDENTIFICATION_SCOPE = "identification"
# ML sends unit vectors; this much rounding is allowed (ML contract). The
# face_embeddings table checks the same.
UNIT_LENGTH_TOLERANCE = 0.01


class PersonStatus(StrEnum):
    ACTIVE = "active"
    # Deleted by the Administrator: vectors and label gone, the row kept so
    # audit entries still point to something (§8.8, ТЗ §10.3).
    REMOVED = "removed"


class ConsentStatus(StrEnum):
    VALID = "valid"
    REVOKED = "revoked"
    # Past its expires_at; set by the expiry sweep.
    EXPIRED = "expired"


def allows_search(
    status: ConsentStatus, scope: list[str], expires_at: datetime, now: datetime
) -> bool:
    """Whether this consent lets its person be searched (§11.8)."""
    return (
        status is ConsentStatus.VALID
        and IDENTIFICATION_SCOPE in scope
        and expires_at > now
    )


def vector_problem(vector: Sequence[float]) -> str | None:
    """What is wrong with a face vector, or None if it can be stored.

    The length is worked out on the values rounded to 4-byte floats, as
    pgvector stores and measures them: a vector at the edge of the
    tolerance then passes here only if the table check passes too.
    """
    if len(vector) != EMBEDDING_DIM:
        return f"A face vector has {EMBEDDING_DIM} values, not {len(vector)}."
    stored = array("f", vector)
    if not all(math.isfinite(value) for value in stored):
        return "A face vector holds only finite numbers."
    length = math.sqrt(math.fsum(value * value for value in stored))
    if abs(length - 1) > UNIT_LENGTH_TOLERANCE:
        return "A face vector must have length 1."
    return None
