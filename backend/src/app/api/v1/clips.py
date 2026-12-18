"""The archive and incident clips: search, a playback link, the content, a
retry (SRS §8.6, §13.6, §13.7).

The storage key never leaves the server: the card gets a signed link to
/clips/{id}/content, which streams the clip through BE. That route has no
login header (a video element cannot send one): the link is its check.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import AwareDatetime, BaseModel
from starlette.background import BackgroundTask

from app.api.byte_ranges import Unsatisfiable, byte_range
from app.api.changes import actor_of, refuse
from app.api.deps import ClipStorageDep, SessionDep, SettingsDep, require, save_refusal
from app.api.errors import ApiError, request_id_of, validation_error
from app.api.rate_limits import RateLimitsDep, check, client_address
from app.archive.storage import NoSuchObject, StorageError
from app.auth.permissions import Permission
from app.db.models import Clip, User
from app.domain.audit import AuditObjectType
from app.domain.incident import (
    ClipRecordState,
    IncidentStatus,
    IncidentType,
    Severity,
)
from app.services import archive_queries, clips
from app.services.archive import CONTENT_TYPE
from app.services.archive_queries import ArchiveFilters, ArchiveRow
from app.services.changes import ChangeFailed
from app.services.clips import ContentRefused, Playable
from app.services.paging import DEFAULT_LIMIT, MAX_LIMIT, InvalidCursor

logger = logging.getLogger(__name__)

router = APIRouter(tags=["clips"])

ViewArchive = Annotated[User, Depends(require(Permission.ARCHIVE_VIEW))]
RetryClip = Annotated[User, Depends(require(Permission.CLIP_RETRY))]

# Not kept by browsers or proxies: the content is evidence, and the URL
# holds a link that must not outlive its minute.
_PRIVATE = {"Cache-Control": "private, no-store"}


class ClipLinkOut(BaseModel):
    clip_id: uuid.UUID
    incident_id: uuid.UUID
    state: ClipRecordState
    start_at: datetime
    end_at: datetime
    size_bytes: int
    content_type: str
    # Relative to the API's origin; works until expires_at, for this user
    # only. Ask again for a new one.
    url: str
    expires_at: datetime


class ArchiveCameraOut(BaseModel):
    id: uuid.UUID
    code: str
    name: str


class ArchiveClipCard(BaseModel):
    """One archive result (§13.7): the incident it belongs to and the clip.

    No storage key and no link: playing goes through
    GET /incidents/{incident_id}/clip, which checks and audits.
    """

    clip_id: uuid.UUID
    incident_id: uuid.UUID
    incident_type: IncidentType
    severity: Severity
    status: IncidentStatus
    occurred_at: datetime
    camera: ArchiveCameraOut
    clip_state: ClipRecordState
    start_at: datetime
    end_at: datetime
    # §13.7 (proposed check): the clip's window holds the incident's time,
    # so it shows that incident. False is worth a look, not an error.
    covers_incident: bool


class ArchivePageOut(BaseModel):
    items: list[ArchiveClipCard]
    # Pass it back to get the next page; None: this was the last one.
    next_cursor: str | None


class ClipStateOut(BaseModel):
    clip_id: uuid.UUID
    incident_id: uuid.UUID
    state: ClipRecordState


@router.get("/archive/clips")
async def search_archive(
    request: Request,
    session: SessionDep,
    user: ViewArchive,
    status: Annotated[list[IncidentStatus] | None, Query()] = None,
    incident_type: Annotated[list[IncidentType] | None, Query()] = None,
    clip_state: Annotated[list[ClipRecordState] | None, Query()] = None,
    camera_id: uuid.UUID | None = None,
    # "from" is a Python keyword, so the parameter has another name.
    occurred_from: Annotated[AwareDatetime | None, Query(alias="from")] = None,
    occurred_to: Annotated[AwareDatetime | None, Query(alias="to")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> ArchivePageOut:
    """Clip cards, newest first (BE-FR-52). Audited (§10 row 11)."""
    filters = ArchiveFilters(
        statuses=frozenset(status) if status else None,
        incident_types=frozenset(incident_type) if incident_type else None,
        clip_states=frozenset(clip_state) if clip_state else None,
        camera_id=camera_id,
        occurred_from=occurred_from,
        occurred_to=occurred_to,
    )
    try:
        page = await archive_queries.search(
            session,
            filters,
            actor=actor_of(user, request),
            limit=limit,
            cursor=cursor,
        )
    except InvalidCursor:
        raise validation_error(["query.cursor"]) from None
    answer = ArchivePageOut(
        items=[_card(row) for row in page.rows], next_cursor=page.next_cursor
    )
    await session.commit()
    return answer


def _card(row: ArchiveRow) -> ArchiveClipCard:
    clip, incident = row.clip, row.incident
    return ArchiveClipCard(
        clip_id=clip.id,
        incident_id=incident.id,
        incident_type=incident.incident_type,
        severity=incident.severity,
        status=incident.status,
        occurred_at=incident.occurred_at,
        camera=ArchiveCameraOut(
            id=row.camera.id, code=row.camera.code, name=row.camera.name
        ),
        clip_state=clip.state,
        start_at=clip.start_at,
        end_at=clip.end_at,
        covers_incident=clip.start_at <= incident.occurred_at <= clip.end_at,
    )


@router.get("/incidents/{incident_id}/clip")
async def clip_link(
    incident_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    user: ViewArchive,
) -> ClipLinkOut:
    """The clip's details and a short-lived playback link (§8.6). Audited
    as the clip access (BE-FR-55). A clip not available is 409
    CLIP_UNAVAILABLE with its state, never a 5xx."""
    actor = actor_of(user, request)
    try:
        issued = await clips.issue_link(
            session,
            incident_id,
            actor=actor,
            key=settings.clip_link_signing_key.get_secret_value(),
            ttl=timedelta(seconds=settings.signed_link_ttl_seconds),
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action="clip.access",
            object_type=AuditObjectType.CLIP,
            object_id=None,
            actor=actor,
            incident_id=str(incident_id),
        ) from None
    clip = issued.clip
    answer = ClipLinkOut(
        clip_id=clip.id,
        incident_id=clip.incident_id,
        state=clip.state,
        start_at=clip.start_at,
        end_at=clip.end_at,
        # Set: an available clip has its file (a CHECK holds it).
        size_bytes=clip.size_bytes or 0,
        content_type=CONTENT_TYPE,
        url=issued.url,
        expires_at=issued.expires_at,
    )
    await session.commit()
    return answer


async def checked_link(
    clip_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    limits: RateLimitsDep,
    token: Annotated[str | None, Query()] = None,
) -> Playable:
    """The content route's check: the link (§13.6). A refusal is audited:
    401 without a link, 403 for a bad, old or no longer allowed one.

    Refusals are counted per address (§14.8): past the limit, a refusal
    is answered 429 and not audited. A good link is never limited, even
    from an address with many refusals (a shared office address): the
    link is always read first, and a player asks many times for one.
    """
    try:
        playable = await clips.check_link(
            session,
            clip_id,
            token,
            key=settings.clip_link_signing_key.get_secret_value(),
            now=datetime.now(UTC),
        )
    except ContentRefused as refused:
        # Checked and counted together, with no await between them: of
        # many requests refused at once, only the limit's worth pass.
        refusals = limits.clip_refusals_per_address
        address = client_address(request)
        check(request, "clip content", refusals.wait(address))
        refusals.hit(address)
        await _save_refused(session, request, clip_id, refused)
        raise ApiError(
            refused.status, refused.code, refused.message, refused.details
        ) from None
    # Nothing to save: the read's transaction ends before the streaming, so
    # no database connection is held while the video plays.
    await session.commit()
    return playable


async def _save_refused(
    session: SessionDep,
    request: Request,
    clip_id: uuid.UUID,
    refused: ContentRefused,
) -> None:
    # Who the link was made for, read before save_refusal's rollback.
    actor = await clips.link_actor(session, refused.link)
    request_id = request_id_of(request)
    await save_refusal(
        session,
        lambda: clips.refused_content_entry(
            clip_id=clip_id,
            reason=refused.code,
            denied=refused.denied,
            link=refused.link,
            actor=actor,
            request_id=request_id,
        ),
        what="refused clip.content",
        context=f"clip={clip_id} reason={refused.code}",
    )


@router.get(
    "/clips/{clip_id}/content",
    response_class=StreamingResponse,
    responses={200: {"content": {CONTENT_TYPE: {}}}, 206: {}, 416: {}},
)
async def clip_content(
    clip_id: uuid.UUID,
    storage: ClipStorageDep,
    session: SessionDep,
    playable: Annotated[Playable, Depends(checked_link)],
    range_header: Annotated[str | None, Header(alias="Range")] = None,
) -> Response:
    """The clip itself, streamed from the archive. One byte range may be
    asked for (players seek with it)."""
    try:
        size = await storage.size_of(playable.location)
        if size is None:
            raise NoSuchObject(playable.location)
        try:
            wanted = byte_range(range_header, size)
        except Unsatisfiable:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{size}", **_PRIVATE},
            )
        stream = await storage.open(
            playable.location,
            offset=wanted.start if wanted else 0,
            length=wanted.length if wanted else None,
        )
    except NoSuchObject:
        # Read again: retention may have deleted the clip since the link
        # was checked (§13.10). That is no fault; its state is the answer.
        clip = await session.get(Clip, clip_id, populate_existing=True)
        if clip is not None and clip.state is not ClipRecordState.AVAILABLE:
            logger.info("clip %s went while asked for: %s", clip_id, clip.state)
            failure = clips.unavailable(clip)
            raise ApiError(
                failure.status, failure.code, failure.message, failure.details
            ) from None
        # The record says available, the file is gone: shown as
        # unavailable, never hidden (§18.1 storage check).
        logger.error("clip %s is available but its file is missing", clip_id)
        raise ApiError(
            409,
            "CLIP_UNAVAILABLE",
            "The clip is not available.",
            {"state": ClipRecordState.UNAVAILABLE.value, "error_code": None},
        ) from None
    except StorageError as error:
        logger.warning("clip %s not read: %s", clip_id, error)
        raise ApiError(
            503, "CLIP_STORAGE_UNAVAILABLE", "The clip storage is not reachable."
        ) from None
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(wanted.length if wanted else size),
        "Content-Disposition": "inline",
        **_PRIVATE,
    }
    if wanted is not None:
        headers["Content-Range"] = wanted.content_range(size)
    return StreamingResponse(
        stream.chunks(),
        status_code=206 if wanted else 200,
        media_type=CONTENT_TYPE,
        headers=headers,
        # In case the client left before the first chunk was read.
        background=BackgroundTask(stream.aclose),
    )


@router.post("/incidents/{incident_id}/clip/retry", status_code=202)
async def retry_clip(
    incident_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    user: RetryClip,
) -> ClipStateOut:
    """Copies a failed clip again (§13.8): the Head of Security only. The
    result comes later, as incident.updated. The incident's status stays."""
    actor = actor_of(user, request)
    try:
        clip = await clips.retry_clip(
            session, incident_id, actor=actor, now=datetime.now(UTC)
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action="clip.retry",
            object_type=AuditObjectType.CLIP,
            object_id=None,
            actor=actor,
            incident_id=str(incident_id),
        ) from None
    answer = ClipStateOut(
        clip_id=clip.id, incident_id=clip.incident_id, state=clip.state
    )
    await session.commit()
    return answer
