"""Reading the Face DB lists (SRS §8.8, rows 17 and 20).

Every page read is personal data seen, so it is audited (BE-FR-74): one
entry per page, with the ids it showed. Never a vector, and never anything
from identification (BE-FR-71). The caller commits, so the entry is saved.
"""

import base64
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Select, func, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.db.models import AuditEntry, Consent, FaceEmbedding, Person
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.face import ConsentStatus, PersonStatus
from app.services.changes import Actor
from app.services.paging import InvalidCursor

PERSON_LIST = "person.list"
CONSENT_LIST = "consent.list"


@dataclass(frozen=True)
class PersonRow:
    person: Person
    # The consent search runs on now, if any (§11.8).
    active_consent_expires_at: datetime | None
    embedding_count: int


@dataclass(frozen=True)
class PersonPage:
    rows: list[PersonRow]
    next_cursor: str | None


@dataclass(frozen=True)
class ConsentPage:
    rows: list[Consent]
    next_cursor: str | None


async def list_persons(
    session: AsyncSession,
    *,
    status: PersonStatus | None,
    limit: int,
    cursor: str | None,
    actor: Actor,
) -> PersonPage:
    """Newest first. Raises InvalidCursor for a cursor not ours."""
    active = aliased(Consent)
    count = (
        select(func.count())
        .where(FaceEmbedding.person_id == Person.id)
        .correlate(Person)
        .scalar_subquery()
    )
    statement = select(Person, active.expires_at, count).outerjoin(
        active, active.id == Person.active_consent_id
    )
    if status is not None:
        statement = statement.where(Person.status == status)
    statement = _page(statement, Person.created_at, Person.id, limit, cursor)
    found = (await session.execute(statement)).all()
    rows = [
        PersonRow(person=person, active_consent_expires_at=expires, embedding_count=n)
        for person, expires, n in found[:limit]
    ]
    session.add(
        _view_entry(
            PERSON_LIST,
            AuditObjectType.PERSON,
            actor,
            person_ids=[str(row.person.id) for row in rows],
            status=status.value if status is not None else None,
        )
    )
    await session.flush()
    last = rows[-1].person if len(found) > limit else None
    return PersonPage(
        rows=rows,
        next_cursor=_encode(last.created_at, last.id) if last is not None else None,
    )


async def person_row(session: AsyncSession, person: Person) -> PersonRow:
    """The list's view of one person just changed by the caller: not a
    view to audit, the change already is."""
    expires = None
    if person.active_consent_id is not None:
        expires = await session.scalar(
            select(Consent.expires_at).where(Consent.id == person.active_consent_id)
        )
    count = await session.scalar(
        select(func.count()).where(FaceEmbedding.person_id == person.id)
    )
    return PersonRow(
        person=person, active_consent_expires_at=expires, embedding_count=count or 0
    )


async def list_consents(
    session: AsyncSession,
    *,
    person_id: uuid.UUID | None,
    status: ConsentStatus | None,
    limit: int,
    cursor: str | None,
    actor: Actor,
) -> ConsentPage:
    """Newest first. Raises InvalidCursor for a cursor not ours."""
    statement = select(Consent)
    if person_id is not None:
        statement = statement.where(Consent.person_id == person_id)
    if status is not None:
        statement = statement.where(Consent.status == status)
    statement = _page(statement, Consent.created_at, Consent.id, limit, cursor)
    found = list(await session.scalars(statement))
    rows = found[:limit]
    session.add(
        _view_entry(
            CONSENT_LIST,
            AuditObjectType.CONSENT,
            actor,
            consent_ids=[str(consent.id) for consent in rows],
            person_id=str(person_id) if person_id is not None else None,
            status=status.value if status is not None else None,
        )
    )
    await session.flush()
    last = rows[-1] if len(found) > limit else None
    return ConsentPage(
        rows=rows,
        next_cursor=_encode(last.created_at, last.id) if last is not None else None,
    )


def _page[T](
    statement: Select[T],
    created_at: Any,
    id_column: Any,
    limit: int,
    cursor: str | None,
) -> Select[T]:
    if cursor is not None:
        after_time, after_id = _decode(cursor)
        statement = statement.where(
            tuple_(created_at, id_column) < tuple_(after_time, after_id)
        )
    # One more than asked: tells whether there is a next page.
    return statement.order_by(created_at.desc(), id_column.desc()).limit(limit + 1)


def _view_entry(
    action: str, object_type: AuditObjectType, actor: Actor, **context: Any
) -> AuditEntry:
    return AuditEntry(
        actor_id=actor.id,
        actor_role=actor.role,
        action=action,
        object_type=object_type,
        object_id=None,
        result=AuditResult.SUCCESS,
        access_context=audit_context(actor.request_id, **context),
    )


def _encode(created_at: datetime, row_id: uuid.UUID) -> str:
    raw = json.dumps({"t": created_at.isoformat(), "id": str(row_id)})
    return base64.urlsafe_b64encode(raw.encode()).decode()


def _decode(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        loaded: Any = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        created_at = datetime.fromisoformat(loaded["t"])
        row_id = uuid.UUID(loaded["id"])
    except (ValueError, TypeError, KeyError) as error:
        raise InvalidCursor("cursor is not valid") from error
    if created_at.tzinfo is None:
        raise InvalidCursor("cursor is not valid")
    return created_at, row_id
