"""The Face DB: persons, their consents and face vectors (SRS §11.8, §12.2).

Only the Administrator manages it (rows 17-20). A person may be searched
only while a consent allows it (BE-FR-39, ТЗ §10.3); everything here exists
to keep that true.
"""

from datetime import datetime
from enum import StrEnum

# Length of a face vector: the InsightFace model's (ML contract, 512). The
# column is built with it, so changing it needs a migration, not a setting.
EMBEDDING_DIM = 512
# The scope a consent must name for identification search (§11.8).
IDENTIFICATION_SCOPE = "identification"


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
