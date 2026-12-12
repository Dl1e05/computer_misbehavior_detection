"""A revocation and a new face vector at the same moment (BE-FR-65, ТЗ §10.3).

Real, committed rows on two connections (removed after). The vectors here
are inserted straight into the table, not through the service: the trigger's
lock on the person must hold on its own, whoever writes.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.models import Consent, FaceEmbedding, Person, User
from app.db.session import build_engine, create_session_factory
from app.domain.face import EMBEDDING_DIM, ConsentStatus
from app.domain.incident import Role
from app.services.changes import Actor
from app.services.face_db import (
    NewConsent,
    create_consent,
    create_person,
    expire_consents,
    set_consent_status,
    update_person,
)

NOW = datetime.now(UTC)
Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
async def sessions(migrated_db: Settings) -> AsyncIterator[Sessions]:
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        # As the owner: the app may not delete persons, consents or audit
        # entries.
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text("TRUNCATE users, persons, consents, audit_entries CASCADE")
                )
        finally:
            await owner.dispose()


@pytest.fixture
async def setup(sessions: Sessions) -> tuple[Actor, Person, Consent]:
    """An Administrator and one searchable person, committed."""
    async with sessions() as session:
        user = User(login="adm-race", password_hash="x", role=Role.ADMINISTRATOR)
        session.add(user)
        await session.flush()
        actor = Actor(id=user.id, role=user.role, request_id=None)
        consent = await create_consent(
            session,
            NewConsent(
                basis="Written consent",
                granted_at=NOW - timedelta(days=1),
                scope=["identification"],
                expires_at=NOW + timedelta(days=30),
                confirmation_ref="HR-1",
            ),
            person_id=None,
            actor=actor,
            now=NOW,
        )
        person = await create_person(
            session, display_label="P", consent_id=consent.id, actor=actor, now=NOW
        )
        await session.commit()
        return actor, person, consent


async def blocked_on_a_lock(sessions: Sessions) -> None:
    """Waits until another connection waits for a lock: no guessing with
    sleeps, which a slow machine could outrun or fall behind."""
    query = text(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE wait_event_type = 'Lock' AND datname = current_database()"
    )
    async with asyncio.timeout(10):
        while True:
            async with sessions() as session:
                if await session.scalar(query):
                    return
            await asyncio.sleep(0.02)


async def insert_vector(session: AsyncSession, person_id: uuid.UUID) -> None:
    session.add(
        FaceEmbedding(
            person_id=person_id,
            vector=[1.0] + [0.0] * (EMBEDDING_DIM - 1),
            model_version="insightface-buffalo_l-1.0",
        )
    )
    await session.flush()


async def revoke(session: AsyncSession, actor: Actor, consent: Consent) -> None:
    await set_consent_status(
        session,
        consent.id,
        expected_version=consent.version,
        status=ConsentStatus.REVOKED,
        actor=actor,
        now=NOW,
    )
    await session.commit()


async def vectors_left(sessions: Sessions, person_id: uuid.UUID) -> int:
    async with sessions() as session:
        statement = select(func.count()).where(FaceEmbedding.person_id == person_id)
        return await session.scalar(statement) or 0


async def test_revocation_waits_for_an_insert_then_deletes_it(
    sessions: Sessions, setup: tuple[Actor, Person, Consent]
) -> None:
    actor, person, consent = setup
    async with sessions() as inserting, sessions() as revoking:
        await insert_vector(inserting, person.id)  # holds the person row
        racing = asyncio.create_task(revoke(revoking, actor, consent))
        await blocked_on_a_lock(sessions)
        await inserting.commit()
        await racing

    assert await vectors_left(sessions, person.id) == 0


async def test_insert_waits_for_a_revocation_then_fails(
    sessions: Sessions, setup: tuple[Actor, Person, Consent]
) -> None:
    actor, person, consent = setup
    async with sessions() as revoking, sessions() as inserting:
        await set_consent_status(
            revoking,
            consent.id,
            expected_version=consent.version,
            status=ConsentStatus.REVOKED,
            actor=actor,
            now=NOW,
        )  # not committed yet: the person row is held
        racing = asyncio.create_task(insert_vector(inserting, person.id))
        await blocked_on_a_lock(sessions)
        await revoking.commit()
        with pytest.raises(IntegrityError, match="valid consent"):
            await racing

    assert await vectors_left(sessions, person.id) == 0


async def test_sweep_skips_a_person_being_changed(
    sessions: Sessions, setup: tuple[Actor, Person, Consent]
) -> None:
    # The timer worker must not stall behind an Administrator saving.
    actor, person, consent = setup
    later = consent.expires_at + timedelta(seconds=1)
    async with sessions() as editing, sessions() as sweeping:
        await update_person(
            editing,
            person.id,
            expected_version=person.version,
            display_label="Q",
            actor=actor,
        )  # holds the person row
        async with asyncio.timeout(5):
            assert (await expire_consents(sweeping, now=later)).expired == 0
        await sweeping.rollback()
        await editing.commit()

    async with sessions() as sweeping:
        assert (await expire_consents(sweeping, now=later)).expired == 1
        await sweeping.commit()
