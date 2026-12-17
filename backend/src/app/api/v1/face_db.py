"""The Face DB and consents (SRS §8.8, §10 rows 17-20): Administrator only.

Never in a response: a face vector (§7, principle 7), and nothing from
identification: no candidates, scores or search history (BE-FR-71).
Reading a list is audited like a change (BE-FR-74).
"""

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
)

from app.api.changes import actor_of, refuse
from app.api.deps import SessionDep, require
from app.api.errors import validation_error
from app.api.validators import StorableStr, trimmed
from app.auth.permissions import Permission
from app.config import get_settings
from app.db.models import Consent, FaceEmbedding, User
from app.domain.audit import AuditObjectType
from app.domain.face import ConsentStatus, PersonStatus
from app.services import face_db, face_db_queries
from app.services.changes import ChangeFailed
from app.services.face_db_queries import PersonRow
from app.services.paging import DEFAULT_LIMIT, MAX_LIMIT, InvalidCursor

router = APIRouter(prefix="/face-db", tags=["face-db"])
consents_router = APIRouter(prefix="/consents", tags=["consents"])

ViewFaceDb = Annotated[User, Depends(require(Permission.FACE_DB_VIEW))]
EditFaceDb = Annotated[User, Depends(require(Permission.FACE_DB_EDIT))]
DeleteFromFaceDb = Annotated[User, Depends(require(Permission.FACE_DB_DELETE))]
ManageConsents = Annotated[User, Depends(require(Permission.CONSENTS_MANAGE))]

Label = Annotated[StorableStr, Field(max_length=200), AfterValidator(trimmed)]
Basis = Annotated[StorableStr, Field(max_length=2000), AfterValidator(trimmed)]
Reference = Annotated[StorableStr, Field(max_length=200), AfterValidator(trimmed)]
ScopeItem = Annotated[StorableStr, Field(max_length=64), AfterValidator(trimmed)]
ModelVersion = Annotated[StorableStr, Field(min_length=1, max_length=128)]
Limit = Annotated[int, Query(ge=1, le=MAX_LIMIT)]
Cursor = Annotated[str | None, Query(max_length=512)]


# Persons


class PersonOut(BaseModel):
    id: uuid.UUID
    # None once removed.
    display_label: str | None
    status: PersonStatus
    # True only while a consent allows identification (§11.8).
    search_enabled: bool
    active_consent_id: uuid.UUID | None
    active_consent_expires_at: datetime | None
    # How many face vectors are stored; never the vectors.
    embedding_count: int
    created_by: uuid.UUID
    created_at: datetime
    removed_at: datetime | None
    # For a later change: sent back as expected_version (409 if stale).
    version: int


class PersonPageOut(BaseModel):
    items: list[PersonOut]
    # Pass it back to get the next page; None: this was the last one.
    next_cursor: str | None


class PersonCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_label: Label
    # A valid consent, not yet given to anyone (BE-FR-64).
    consent_id: uuid.UUID


class PersonUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int
    display_label: Label


class EmbeddingCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Strict: true or "0.5" is not a number here. The count, the length and
    # finiteness are the service's rules, so their refusal is audited; the
    # cap only keeps a huge body out.
    vector: Annotated[list[StrictFloat], Field(max_length=4096)]
    model_version: ModelVersion


class EmbeddingOut(BaseModel):
    """What was stored, without the vector."""

    id: uuid.UUID
    person_id: uuid.UUID
    model_version: str
    created_at: datetime


def person_out(row: PersonRow) -> PersonOut:
    # Field by field: a column added later must not reach a response by
    # itself.
    person = row.person
    return PersonOut(
        id=person.id,
        display_label=person.display_label,
        status=person.status,
        search_enabled=person.search_enabled,
        active_consent_id=person.active_consent_id,
        active_consent_expires_at=row.active_consent_expires_at,
        embedding_count=row.embedding_count,
        created_by=person.created_by,
        created_at=person.created_at,
        removed_at=person.removed_at,
        version=person.version,
    )


@router.get("/persons")
async def list_persons(
    request: Request,
    session: SessionDep,
    user: ViewFaceDb,
    status: PersonStatus | None = None,
    limit: Limit = DEFAULT_LIMIT,
    cursor: Cursor = None,
) -> PersonPageOut:
    """Newest first. Each page read is audited with the ids it showed."""
    actor = actor_of(user, request)
    try:
        page = await face_db_queries.list_persons(
            session, status=status, limit=limit, cursor=cursor, actor=actor
        )
    except InvalidCursor:
        raise validation_error(["query.cursor"]) from None
    out = PersonPageOut(
        items=[person_out(row) for row in page.rows], next_cursor=page.next_cursor
    )
    await session.commit()
    return out


@router.post("/persons", status_code=201)
async def create_person(
    body: PersonCreate, request: Request, session: SessionDep, user: EditFaceDb
) -> PersonOut:
    actor = actor_of(user, request)
    try:
        person = await face_db.create_person(
            session,
            display_label=body.display_label,
            consent_id=body.consent_id,
            actor=actor,
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=face_db.PERSON_CREATE,
            object_type=AuditObjectType.PERSON,
            object_id=None,
            actor=actor,
            consent_id=str(body.consent_id),
        ) from None
    out = person_out(await face_db_queries.person_row(session, person))
    await session.commit()
    return out


@router.patch("/persons/{person_id}")
async def update_person(
    person_id: uuid.UUID,
    body: PersonUpdate,
    request: Request,
    session: SessionDep,
    user: EditFaceDb,
) -> PersonOut:
    actor = actor_of(user, request)
    try:
        person = await face_db.update_person(
            session,
            person_id,
            expected_version=body.expected_version,
            display_label=body.display_label,
            actor=actor,
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=face_db.PERSON_UPDATE,
            object_type=AuditObjectType.PERSON,
            object_id=person_id,
            actor=actor,
        ) from None
    out = person_out(await face_db_queries.person_row(session, person))
    await session.commit()
    return out


@router.delete("/persons/{person_id}", status_code=204)
async def remove_person(
    person_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    user: DeleteFromFaceDb,
    expected_version: Annotated[int, Query()],
) -> Response:
    """The deletion procedure (ТЗ §10.3): vectors and label deleted, valid
    consents revoked; the record stays as a tombstone for the audit."""
    actor = actor_of(user, request)
    try:
        await face_db.remove_person(
            session,
            person_id,
            expected_version=expected_version,
            actor=actor,
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=face_db.PERSON_REMOVE,
            object_type=AuditObjectType.PERSON,
            object_id=person_id,
            actor=actor,
        ) from None
    await session.commit()
    return Response(status_code=204)


@router.post("/persons/{person_id}/embeddings", status_code=201)
async def add_embedding(
    person_id: uuid.UUID,
    body: EmbeddingCreate,
    request: Request,
    session: SessionDep,
    user: EditFaceDb,
) -> EmbeddingOut:
    """Stores a face vector (OQ-01: for the enrollment batch). It is never
    given back, not even here."""
    actor = actor_of(user, request)
    try:
        embedding: FaceEmbedding = await face_db.add_embedding(
            session,
            person_id,
            vector=body.vector,
            model_version=body.model_version,
            active_model_version=get_settings().face_db_model_version,
            actor=actor,
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=face_db.EMBEDDING_ADD,
            object_type=AuditObjectType.PERSON,
            object_id=person_id,
            actor=actor,
        ) from None
    out = EmbeddingOut(
        id=embedding.id,
        person_id=embedding.person_id,
        model_version=embedding.model_version,
        created_at=embedding.created_at,
    )
    await session.commit()
    return out


# Consents


class ConsentOut(BaseModel):
    id: uuid.UUID
    # None until a person is created with it.
    person_id: uuid.UUID | None
    basis: str
    granted_at: datetime
    scope: list[str]
    expires_at: datetime
    status: ConsentStatus
    revoked_at: datetime | None
    confirmation_ref: str
    created_at: datetime
    version: int


class ConsentPageOut(BaseModel):
    items: list[ConsentOut]
    next_cursor: str | None


class ConsentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # For a later consent of an existing person; leave out for a new one.
    person_id: uuid.UUID | None = None
    basis: Basis
    granted_at: AwareDatetime
    # "identification" allows face search (§11.8).
    scope: Annotated[list[ScopeItem], Field(min_length=1, max_length=10)]
    expires_at: AwareDatetime
    # Where the signed consent can be found, e.g. an HR file number.
    confirmation_ref: Reference


class ConsentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int
    # revoked or expired; both are final.
    status: ConsentStatus


def consent_out(consent: Consent) -> ConsentOut:
    return ConsentOut(
        id=consent.id,
        person_id=consent.person_id,
        basis=consent.basis,
        granted_at=consent.granted_at,
        scope=list(consent.scope),
        expires_at=consent.expires_at,
        status=consent.status,
        revoked_at=consent.revoked_at,
        confirmation_ref=consent.confirmation_ref,
        created_at=consent.created_at,
        version=consent.version,
    )


@consents_router.get("")
async def list_consents(
    request: Request,
    session: SessionDep,
    user: ManageConsents,
    person_id: uuid.UUID | None = None,
    status: ConsentStatus | None = None,
    limit: Limit = DEFAULT_LIMIT,
    cursor: Cursor = None,
) -> ConsentPageOut:
    """Newest first. Each page read is audited with the ids it showed."""
    actor = actor_of(user, request)
    try:
        page = await face_db_queries.list_consents(
            session,
            person_id=person_id,
            status=status,
            limit=limit,
            cursor=cursor,
            actor=actor,
        )
    except InvalidCursor:
        raise validation_error(["query.cursor"]) from None
    out = ConsentPageOut(
        items=[consent_out(consent) for consent in page.rows],
        next_cursor=page.next_cursor,
    )
    await session.commit()
    return out


@consents_router.post("", status_code=201)
async def create_consent(
    body: ConsentCreate, request: Request, session: SessionDep, user: ManageConsents
) -> ConsentOut:
    actor = actor_of(user, request)
    new = face_db.NewConsent(
        basis=body.basis,
        granted_at=body.granted_at,
        scope=body.scope,
        expires_at=body.expires_at,
        confirmation_ref=body.confirmation_ref,
    )
    try:
        consent = await face_db.create_consent(
            session,
            new,
            person_id=body.person_id,
            actor=actor,
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=face_db.CONSENT_CREATE,
            object_type=AuditObjectType.CONSENT,
            object_id=None,
            actor=actor,
            person_id=str(body.person_id) if body.person_id is not None else None,
        ) from None
    out = consent_out(consent)
    await session.commit()
    return out


@consents_router.patch("/{consent_id}")
async def update_consent(
    consent_id: uuid.UUID,
    body: ConsentUpdate,
    request: Request,
    session: SessionDep,
    user: ManageConsents,
) -> ConsentOut:
    """Revoking or expiring stops search at once and deletes the person's
    vectors, unless another consent still allows it (BE-FR-65)."""
    actor = actor_of(user, request)
    try:
        consent = await face_db.set_consent_status(
            session,
            consent_id,
            expected_version=body.expected_version,
            status=body.status,
            actor=actor,
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=face_db.CONSENT_STATUS,
            object_type=AuditObjectType.CONSENT,
            object_id=consent_id,
            actor=actor,
            status=body.status.value,
        ) from None
    out = consent_out(consent)
    await session.commit()
    return out
