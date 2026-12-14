"""Identification of incident participants against the Face DB (SRS §11).

The most restricted function of the system: a search runs only for a
participant of a system-confirmed incident, only over persons a consent
lets be searched, and its result is a candidate for the Head of Security
to confirm, never an established identity.
"""

from enum import StrEnum

from app.domain.incident import IncidentStatus

# P1 and P2 (SRS §11.1): the incident was confirmed by the system (a
# detection, or a fight's confirmation), and the operator has not called it
# a false alarm. A suspicion (SUSPECTED, NOT_CONFIRMED) never qualifies.
IDENTIFIABLE_INCIDENT_STATUSES = frozenset(
    {
        IncidentStatus.NEW,
        IncidentStatus.IN_PROGRESS,
        IncidentStatus.CONFIRMED,
        IncidentStatus.CLOSED,
    }
)


class IdentificationStatus(StrEnum):
    """The result states of SRS §11.3."""

    # Not searched yet, or waiting for a retry after database_unavailable.
    PENDING = "pending"
    CANDIDATE_PRESENTED = "candidate_presented"
    NO_MATCH = "no_match"
    # Several close matches: no candidate is stored (BE-FR-41).
    AMBIGUOUS = "ambiguous"
    NO_USABLE_FACE = "no_usable_face"
    MODEL_VERSION_MISMATCH = "model_version_mismatch"
    DATABASE_UNAVAILABLE = "database_unavailable"
    # Decisions of the Head of Security on a presented candidate (§11.5).
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


# The states in which a comparison ran, so the Face DB model version used
# for it is known (§12.2).
COMPARED_STATUSES = frozenset(
    {
        IdentificationStatus.CANDIDATE_PRESENTED,
        IdentificationStatus.NO_MATCH,
        IdentificationStatus.AMBIGUOUS,
        IdentificationStatus.CONFIRMED,
        IdentificationStatus.REJECTED,
    }
)
# The states that name one candidate person with a score. A rejected
# candidate is kept, so the same wrong match can be found in audit (§11.5).
CANDIDATE_STATUSES = frozenset(
    {
        IdentificationStatus.CANDIDATE_PRESENTED,
        IdentificationStatus.CONFIRMED,
        IdentificationStatus.REJECTED,
    }
)
# Decided by the Head of Security: who and when are stored.
DECIDED_STATUSES = frozenset(
    {IdentificationStatus.CONFIRMED, IdentificationStatus.REJECTED}
)
# The states in which the search may still run (first try or a retry).
SEARCHABLE_STATUSES = frozenset(
    {IdentificationStatus.PENDING, IdentificationStatus.DATABASE_UNAVAILABLE}
)


class SnapshotQuality(StrEnum):
    """ML's verdict on the face crop of a participant (ML contract)."""

    OK = "ok"
    # No face good enough to compare: no vector is kept (R4).
    NO_USABLE_FACE = "no_usable_face"
