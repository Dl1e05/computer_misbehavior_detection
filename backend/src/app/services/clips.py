"""Playing and retrying an incident's clip (SRS §8.6, §13.6, §13.8).

Playing takes two requests. The card asks for a link: only after the role
and object checks, audited as the clip access (BE-FR-55). The video element
then fetches the content with that link; its checks are made again from the
link alone (signature, time, clip of that incident, user still allowed).

Every refused request saves its own audit entry (the caller does), also one
without a valid link at all: an anonymous try is a denial too (T-ARC-04).
"""

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.archive.links import ClipLink, LinkProblem, LinkRefused, sign, verify
from app.auth.permissions import Permission, has_permission
from app.db.models import AuditEntry, Clip, Incident, User
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.incident import ClipRecordState, ClipState
from app.services.changes import Actor, ChangeFailed, not_found, success_entry
from app.services.realtime import MessageType, announce

CONTENT_PATH = "/api/v1/clips/{clip_id}/content"
# A clip that failed can be asked for again (§13.8; unavailable too, as
# decided: the camera may have come back).
RETRYABLE = frozenset({ClipRecordState.ERROR, ClipRecordState.UNAVAILABLE})


@dataclass(frozen=True)
class IssuedLink:
    clip: Clip
    url: str
    expires_at: datetime


class ContentRefused(Exception):
    """A content request refused: what to answer and to audit."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        denied: bool,
        link: ClipLink | None,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.denied = denied
        # Known once the signature was good: who the link was made for.
        self.link = link
        self.details = details


_LINK_ANSWERS = {
    LinkProblem.MISSING: (401, "Login required."),
    LinkProblem.INVALID: (403, "The link is not valid."),
    LinkProblem.EXPIRED: (403, "The link has expired."),
    LinkProblem.USER_NOT_ALLOWED: (403, "Not allowed."),
}


@dataclass(frozen=True)
class Playable:
    """A clip a checked link may play."""

    location: str
    link: ClipLink


def unavailable(clip: Clip) -> ChangeFailed:
    # §8.6: the state, with a 4xx, not a 5xx. A rule, not a denial.
    return ChangeFailed(
        409,
        "CLIP_UNAVAILABLE",
        "The clip is not available.",
        details={"state": clip.state.value, "error_code": clip.error_code},
    )


async def issue_link(
    session: AsyncSession,
    incident_id: uuid.UUID,
    *,
    actor: Actor,
    key: str,
    ttl: timedelta,
    now: datetime,
) -> IssuedLink:
    """A playback link for the incident's clip, made for this user."""
    if await session.get(Incident, incident_id) is None:
        raise not_found("Incident")
    clip = await session.scalar(select(Clip).where(Clip.incident_id == incident_id))
    if clip is None:
        # A suspicion never confirmed has none (BE-FR-49).
        raise not_found("Clip")
    if clip.state is not ClipRecordState.AVAILABLE:
        raise unavailable(clip)
    link = ClipLink(
        clip_id=clip.id,
        incident_id=incident_id,
        user_id=actor.id,
        # Whole seconds, as the link carries it.
        expires_at=(now + ttl).replace(microsecond=0),
    )
    token = sign(link, key)
    session.add(
        success_entry(
            "clip.access",
            AuditObjectType.CLIP,
            clip.id,
            actor,
            incident_id=str(incident_id),
            expires_at=link.expires_at.isoformat(),
        )
    )
    await session.flush()
    return IssuedLink(
        clip=clip,
        url=f"{CONTENT_PATH.format(clip_id=clip.id)}?token={token}",
        expires_at=link.expires_at,
    )


async def check_link(
    session: AsyncSession,
    clip_id: uuid.UUID,
    token: str | None,
    *,
    key: str,
    now: datetime,
) -> Playable:
    """What the link may play, or ContentRefused.

    Not audited when it passes: the link itself was (issue_link), and a
    player asks many times for one link (byte ranges).
    """
    link: ClipLink | None = None
    try:
        if not token:
            raise LinkRefused(LinkProblem.MISSING)
        link = verify(token, key, now=now)
        return await _check(session, clip_id, link)
    except LinkRefused as refused:
        status, message = _LINK_ANSWERS[refused.problem]
        raise ContentRefused(
            status, refused.problem.value, message, denied=True, link=refused.link
        ) from None
    except ChangeFailed as failure:
        raise ContentRefused(
            failure.status,
            failure.code,
            failure.message,
            denied=failure.denied,
            link=link,
            details=failure.details,
        ) from None


async def _check(session: AsyncSession, clip_id: uuid.UUID, link: ClipLink) -> Playable:
    if link.clip_id != clip_id:
        # A good link, for another clip.
        raise LinkRefused(LinkProblem.INVALID, link)
    clip = await session.get(Clip, clip_id)
    if clip is None:
        # Deleted since (§13.10).
        raise not_found("Clip")
    if clip.incident_id != link.incident_id:
        # BE-FR-54: the clip is no longer that incident's.
        raise LinkRefused(LinkProblem.INVALID, link)
    user = await session.get(User, link.user_id)
    if (
        user is None
        or not user.active
        or not has_permission(user.role, Permission.ARCHIVE_VIEW)
    ):
        # Disabled or moved to another role since the link was made.
        raise LinkRefused(LinkProblem.USER_NOT_ALLOWED, link)
    if clip.state is not ClipRecordState.AVAILABLE or not clip.location:
        raise unavailable(clip)
    return Playable(location=clip.location, link=link)


def refused_content_entry(
    *,
    clip_id: uuid.UUID,
    reason: str,
    denied: bool,
    link: ClipLink | None,
    actor: Actor | None,
    request_id: str | None,
) -> AuditEntry:
    """A refused content request. The actor is the user the link was made
    for, once its signature is good; otherwise nobody is known."""
    return AuditEntry(
        actor_id=actor.id if actor else None,
        actor_role=actor.role if actor else None,
        action="clip.content",
        object_type=AuditObjectType.CLIP,
        object_id=str(clip_id),
        result=AuditResult.DENIED if denied else AuditResult.FAILED,
        reason=reason,
        access_context=audit_context(
            request_id,
            incident_id=str(link.incident_id) if link else None,
        ),
    )


async def link_actor(session: AsyncSession, link: ClipLink | None) -> Actor | None:
    """Who a refused link was made for, for its audit entry."""
    if link is None:
        return None
    user = await session.get(User, link.user_id)
    if user is None:
        return None
    return Actor(id=user.id, role=user.role, request_id=None)


async def retry_clip(
    session: AsyncSession,
    incident_id: uuid.UUID,
    *,
    actor: Actor,
    now: datetime,
) -> Clip:
    """Asks the archive worker to copy a failed clip again (§13.8).

    Due at once; tried once with what the media server still has (the
    window is long past). The incident's status is not touched.
    """
    if await session.get(Incident, incident_id) is None:
        raise not_found("Incident")
    # Clip first, then incident: the order the archive worker locks them in.
    clip = await session.scalar(
        select(Clip)
        .where(Clip.incident_id == incident_id)
        .with_for_update()
        # The row as locked, not a copy the session had loaded before.
        .execution_options(populate_existing=True)
    )
    if clip is None:
        raise not_found("Clip")
    if clip.state not in RETRYABLE:
        raise ChangeFailed(
            409,
            "CLIP_NOT_RETRYABLE",
            "Only a failed clip can be retried.",
            details={"state": clip.state.value},
        )
    previous_state, previous_code = clip.state, clip.error_code
    clip.state = ClipRecordState.PENDING
    clip.error_code = None
    # attempts keeps counting: an old attempt can never pass for a new one.
    clip.next_attempt_at = now
    incident = await session.get_one(
        Incident, incident_id, with_for_update=True, populate_existing=True
    )
    incident.clip_state = ClipState.PENDING
    await announce(session, MessageType.INCIDENT_UPDATED, incident)
    session.add(
        success_entry(
            "clip.retry",
            AuditObjectType.CLIP,
            clip.id,
            actor,
            incident_id=str(incident_id),
            previous_state=previous_state.value,
            previous_error_code=previous_code,
        )
    )
    await session.flush()
    return clip
