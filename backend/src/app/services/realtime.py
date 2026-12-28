"""Announcing changes for the realtime channel (SRS §9, BE-FR-31..33).

`announce` is called in the transaction of the change it describes. It logs
one notification per role that may see it and sends a Postgres NOTIFY.
Postgres delivers a NOTIFY only when its transaction commits and drops it on
a rollback, so a change that was rolled back is never announced (§9.4). The
API process listens and pushes each message to the connected clients whose
role may see it (13b).

The payload names the change, never its content: no biometric data, no
snapshots, no identities (§9.4). The client reads details over REST.

Camera and analytics status messages are system messages: no incident, and
the Administrator gets them too (§9.4: the only messages ADM gets).

Two fields for the client, with different jobs:
- message_id: new for every message. The key for "seen this already", e.g.
  after a reconnect.
- version: the incident's state. Several messages can carry the same one
  (T3 sends suspicion.resolved and incident.created; an escalation does not
  change the incident). So a client ignores a LOWER version, as an older
  state, never an equal one: dropping equal versions would lose the alarm
  of a confirmed fight, or an escalation.
"""

import json
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.permissions import Permission, has_permission
from app.db.models import Identification, Incident, Notification, Participant
from app.domain.analytics import (
    AnalyticsLossReason,
    AnalyticsStatus,
    NoHeartbeatYet,
)
from app.domain.camera import CameraStatus
from app.domain.incident import Role
from app.domain.notification import NotificationKind

# The Postgres channel the API listens on.
CHANNEL = "realtime"


class MessageType(StrEnum):
    """The messages of SRS §9.3."""

    SUSPICION_CREATED = "suspicion.created"  # T1, no sound
    SUSPICION_RESOLVED = "suspicion.resolved"  # T3 or T4
    INCIDENT_CREATED = "incident.created"  # T2 or T3, with sound
    INCIDENT_UPDATED = "incident.updated"  # T5..T8 and other changes
    ESCALATION_RAISED = "escalation.raised"  # HOS only
    # Proposed: a Head of Security saw it, so the other screens stop showing
    # it as unhandled (BE-FR-31). HOS only, like the escalation.
    ESCALATION_ACKNOWLEDGED = "escalation.acknowledged"
    # A participant's identification changed state. A signal only: the
    # client reads the result over REST, which is audited (BE-FR-47).
    IDENTIFICATION_UPDATED = "identification.updated"
    CAMERA_STATUS_CHANGED = "camera.status_changed"  # stream lost or back
    ANALYTICS_STATUS_CHANGED = "analytics.status_changed"  # ML lost or back


INCIDENT_MESSAGE_TYPES = frozenset(
    {
        MessageType.SUSPICION_CREATED,
        MessageType.SUSPICION_RESOLVED,
        MessageType.INCIDENT_CREATED,
        MessageType.INCIDENT_UPDATED,
        MessageType.ESCALATION_RAISED,
        MessageType.ESCALATION_ACKNOWLEDGED,
    }
)


# Messages the screens ring for (sound: true).
_RINGING = frozenset({MessageType.INCIDENT_CREATED, MessageType.ESCALATION_RAISED})

_KIND = {
    MessageType.SUSPICION_CREATED: NotificationKind.SUSPICION,
    MessageType.SUSPICION_RESOLVED: NotificationKind.SUSPICION,
    MessageType.INCIDENT_CREATED: NotificationKind.ALARM,
    MessageType.INCIDENT_UPDATED: NotificationKind.INCIDENT_UPDATE,
    MessageType.ESCALATION_RAISED: NotificationKind.ESCALATION,
    MessageType.ESCALATION_ACKNOWLEDGED: NotificationKind.ESCALATION,
    MessageType.IDENTIFICATION_UPDATED: NotificationKind.IDENTIFICATION_UPDATE,
    MessageType.CAMERA_STATUS_CHANGED: NotificationKind.CAMERA_STATUS,
    MessageType.ANALYTICS_STATUS_CHANGED: NotificationKind.ANALYTICS_STATUS,
}

# Who may receive it: exactly the roles that may see what it describes
# (§9.4), from the one permission table. The Administrator gets no
# incident message, only camera and analytics status.
_NEEDS = {
    MessageType.SUSPICION_CREATED: Permission.INCIDENTS_VIEW,
    MessageType.SUSPICION_RESOLVED: Permission.INCIDENTS_VIEW,
    MessageType.INCIDENT_CREATED: Permission.INCIDENTS_VIEW,
    MessageType.INCIDENT_UPDATED: Permission.INCIDENTS_VIEW,
    MessageType.ESCALATION_RAISED: Permission.ESCALATIONS_VIEW,
    MessageType.ESCALATION_ACKNOWLEDGED: Permission.ESCALATIONS_VIEW,
    # Never the Administrator (BE-FR-71).
    MessageType.IDENTIFICATION_UPDATED: Permission.CANDIDATE_VIEW,
    MessageType.CAMERA_STATUS_CHANGED: Permission.CAMERAS_VIEW,
    MessageType.ANALYTICS_STATUS_CHANGED: Permission.CAMERAS_VIEW,
}


# Worked out once: the permission table does not change while running.
_AUDIENCE = {
    message_type: sorted(role for role in Role if has_permission(role, needs))
    for message_type, needs in _NEEDS.items()
}


def audience(message_type: MessageType) -> list[Role]:
    """The roles that may receive this message, in a fixed order."""
    return list(_AUDIENCE[message_type])


async def announce(
    session: AsyncSession, message_type: MessageType, incident: Incident
) -> None:
    """Announces a change of this incident once the transaction commits."""
    if message_type not in INCIDENT_MESSAGE_TYPES:
        raise ValueError(f"{message_type} is not about an incident")
    # Flushed first, so version, status and participants are what will be
    # committed.
    await session.flush()
    participants = await session.scalar(
        select(func.count())
        .select_from(Participant)
        .where(Participant.incident_id == incident.id)
    )
    await _send(
        session,
        message_type,
        incident.id,
        {
            "incident_id": str(incident.id),
            "version": incident.version,
            "status": incident.status.value,
            "incident_type": incident.incident_type.value,
            "severity": incident.severity.value,
            "camera_id": str(incident.camera_id),
            # §9.3: the card shows when the clip is ready or unavailable.
            "clip_state": incident.clip_state.value,
            # §9.3: the card shows how many took part (a repeat event can
            # add some). A count only, never who.
            "participant_count": participants or 0,
            # BE-FR-32: a new incident rings, and so does each escalation
            # level (§9.3); a suspicion never does (BE-FR-25).
            "sound": message_type in _RINGING,
        },
    )


async def announce_identification(
    session: AsyncSession, identification: Identification
) -> None:
    """Announces a new identification state once the transaction commits.

    Ids and the state only: never a candidate, a score or a face (§9.4).
    """
    await session.flush()
    await _send(
        session,
        MessageType.IDENTIFICATION_UPDATED,
        identification.incident_id,
        {
            "incident_id": str(identification.incident_id),
            "participant_id": str(identification.participant_id),
            "identification_id": str(identification.id),
            "status": identification.status.value,
        },
    )


async def announce_camera_status(
    session: AsyncSession,
    *,
    camera_id: uuid.UUID,
    status: CameraStatus,
    last_seen_at: datetime | None,
    changed_at: datetime,
) -> None:
    """Announces a camera's new status once the transaction commits."""
    await _send(
        session,
        MessageType.CAMERA_STATUS_CHANGED,
        None,
        {
            "camera_id": str(camera_id),
            "status": status.value,
            "last_seen_at": utc_time(last_seen_at) if last_seen_at else None,
            "changed_at": utc_time(changed_at),
        },
    )


async def announce_analytics_status(
    session: AsyncSession,
    *,
    status: AnalyticsStatus,
    reason: AnalyticsLossReason | NoHeartbeatYet | None,
    changed_at: datetime,
) -> None:
    """Announces that analytics is lost or back once the transaction commits.

    The screens show "analytics lost" from it; incidents stay (§15 F1).
    Lost always says why: no_heartbeat_yet when there is no node at all.
    """
    if (status is AnalyticsStatus.LOST) != (reason is not None):
        raise ValueError("a reason goes with lost, and only with lost")
    await _send(
        session,
        MessageType.ANALYTICS_STATUS_CHANGED,
        None,
        {
            "status": status.value,
            # A StrEnum member is a str too: both are sent as they are.
            "reason": None if reason is None else str(reason),
            "changed_at": utc_time(changed_at),
        },
    )


async def _send(
    session: AsyncSession,
    message_type: MessageType,
    incident_id: uuid.UUID | None,
    fields: dict[str, Any],
) -> None:
    """Logs one row per role that may see it, and NOTIFYs on commit."""
    roles = audience(message_type)
    notifications = [
        Notification(
            incident_id=incident_id,
            kind=_KIND[message_type],
            target_role=role,
            payload_ref=message_type.value,
        )
        for role in roles
    ]
    session.add_all(notifications)
    await session.flush()
    payload = {
        "type": message_type.value,
        "message_id": str(uuid.uuid4()),
        **fields,
        # Which log rows to mark delivered, per role (13b).
        "notifications": {
            notification.target_role.value: str(notification.id)
            for notification in notifications
        },
    }
    await session.execute(
        text("SELECT pg_notify(:channel, :payload)"),
        {"channel": CHANNEL, "payload": json.dumps(payload)},
    )


def utc_time(value: datetime) -> str:
    """Every realtime time, envelope and payload: UTC with Z, as the API."""
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


# Not an incident message: it tells every API process to close the sockets
# of a login that has ended. It carries the stored HMAC of the token, never
# the token itself.
SESSION_REVOKED = "session.revoked"


async def announce_logout(session: AsyncSession, session_hash: str) -> None:
    """Closes that login's realtime sockets at once, once the logout commits.

    A disabled account or a changed role is noticed by the next heartbeat
    (up to 30 s); an endpoint that changes them must announce here too.
    """
    await session.execute(
        text("SELECT pg_notify(:channel, :payload)"),
        {
            "channel": CHANNEL,
            "payload": json.dumps({"type": SESSION_REVOKED, "session": session_hash}),
        },
    )
