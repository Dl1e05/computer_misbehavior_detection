"""The incident feed, card, history and escalations (SRS §8.4).

The response models list exactly what may leave the server. Never included:
the camera's source address (it can hold a password, §8.3) or settings, the
clip's storage location (playback only via a signed link, §13.6), snapshot
references (identification, §11) and embeddings (§9.4).
"""

import uuid
from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel

from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
    TimerKind,
)
from app.domain.state_machine import Action

router = APIRouter(prefix="/incidents", tags=["incidents"])


class CameraOut(BaseModel):
    id: uuid.UUID
    code: str
    name: str


class ZoneOut(BaseModel):
    id: uuid.UUID
    name: str


class ParticipantOut(BaseModel):
    id: uuid.UUID
    track_id: int
    confidence: float
    # [x1, y1, x2, y2] as fractions of the frame.
    bbox: list[float] | None


class TimerOut(BaseModel):
    """A pending deadline: the card shows only timers still running."""

    kind: TimerKind
    deadline_at: datetime


class ClipOut(BaseModel):
    state: ClipRecordState
    start_at: datetime
    end_at: datetime


class IncidentSummary(BaseModel):
    """One row of the feed."""

    id: uuid.UUID
    incident_type: IncidentType
    severity: Severity
    status: IncidentStatus
    # SRS §8.4: suspicions are in the feed, but marked (they raise no alarm).
    suspected: bool
    occurred_at: datetime
    camera: CameraOut
    clip_state: ClipState
    # Grows with every change: lets the UI ignore an older copy later.
    version: int


class IncidentCard(IncidentSummary):
    """The card (BE-FR-21): the summary and more."""

    zone: ZoneOut | None
    confidence: float | None
    participants: list[ParticipantOut]
    timers: list[TimerOut]
    clip: ClipOut | None
    measures: str | None
    in_progress_at: datetime | None
    confirmed_at: datetime | None
    rejected_at: datetime | None
    closed_at: datetime | None
    # For this caller's role in this status (BE-FR-22). A hint for the UI:
    # every action is checked again on the server.
    allowed_actions: list[Action]


class FeedPage(BaseModel):
    items: list[IncidentSummary]
    # Pass it back to get the next page; None: this was the last one.
    next_cursor: str | None


class HistoryEntry(BaseModel):
    at: datetime
    # None: the incident was created.
    from_status: IncidentStatus | None
    to_status: IncidentStatus
    # None: the system (an ML event or a timer).
    actor_role: Role | None


class EscalationOut(BaseModel):
    level: int
    raised_at: datetime
    acknowledged_at: datetime | None
