"""The Face DB tables (SRS §11.8, §12.2, §12.4; ТЗ §10.3)."""

import math
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Consent, FaceEmbedding, Person, User
from app.domain.face import (
    EMBEDDING_DIM,
    ConsentStatus,
    PersonStatus,
    allows_search,
)
from app.domain.incident import Role

GRANTED = datetime(2026, 12, 1, tzinfo=UTC)
EXPIRES = datetime(2027, 12, 1, tzinfo=UTC)
NOW = datetime(2026, 12, 12, tzinfo=UTC)


def unit(first: float = 1.0) -> list[float]:
    """A vector of length 1, pointing mostly along the first axis."""
    rest = math.sqrt(max(0.0, 1 - first * first) / (EMBEDDING_DIM - 1))
    return [first] + [rest] * (EMBEDDING_DIM - 1)


@pytest.fixture
async def admin(db_session: AsyncSession) -> User:
    user = User(login="adm-face", password_hash="x", role=Role.ADMINISTRATOR)
    db_session.add(user)
    await db_session.flush()
    return user


MakePerson = Callable[..., Awaitable[Person]]


@pytest.fixture
def make_person(db_session: AsyncSession, admin: User) -> MakePerson:
    async def make(*, searchable: bool = True) -> Person:
        person = Person(display_label="Ivan P.", created_by=admin.id)
        db_session.add(person)
        await db_session.flush()
        consent = Consent(
            person_id=person.id,
            basis="Written consent, employment contract annex 3",
            granted_at=GRANTED,
            scope=["identification"],
            expires_at=EXPIRES,
            confirmation_ref="HR-2026-0042",
        )
        db_session.add(consent)
        await db_session.flush()
        if searchable:
            person.active_consent_id = consent.id
            person.search_enabled = True
            await db_session.flush()
        return person

    return make


async def check_fails(session: AsyncSession, statement: str, name: str) -> None:
    # The savepoint rolls back the failed statement; the test goes on.
    with pytest.raises(IntegrityError, match=name):
        async with session.begin_nested():
            await session.execute(text(statement))


# Persons


async def test_person_defaults(db_session: AsyncSession, admin: User) -> None:
    person = Person(display_label="Ivan P.", created_by=admin.id)
    db_session.add(person)
    await db_session.flush()
    await db_session.refresh(person)

    assert (person.status, person.search_enabled) == (PersonStatus.ACTIVE, False)
    assert (person.active_consent_id, person.removed_at, person.version) == (
        None,
        None,
        1,
    )


# One person per test, so no WHERE is needed.
@pytest.mark.parametrize(
    ("statement", "constraint"),
    [
        (
            "UPDATE persons SET search_enabled = true, active_consent_id = NULL",
            "search_needs_consent",
        ),
        ("UPDATE persons SET display_label = '   '", "active_has_label"),
        ("UPDATE persons SET display_label = NULL", "active_has_label"),
        (
            "UPDATE persons SET status = 'removed', removed_at = now()",
            "removed_is_empty",
        ),
        (
            "UPDATE persons SET status = 'removed', display_label = NULL",
            "removed_at_with_status",
        ),
        ("UPDATE persons SET removed_at = now()", "removed_at_with_status"),
    ],
)
async def test_person_rules(
    db_session: AsyncSession,
    make_person: MakePerson,
    statement: str,
    constraint: str,
) -> None:
    await make_person(searchable=False)

    await check_fails(db_session, statement, constraint)


async def test_removed_person_is_a_tombstone(
    db_session: AsyncSession, make_person: MakePerson
) -> None:
    await make_person(searchable=False)

    await db_session.execute(
        text(
            "UPDATE persons SET status = 'removed', display_label = NULL, "
            "removed_at = now()"
        )
    )


# Consents


@pytest.mark.parametrize(
    ("statement", "constraint"),
    [
        ("UPDATE consents SET basis = ' '", "basis_not_blank"),
        ("UPDATE consents SET confirmation_ref = ''", "confirmation_not_blank"),
        ("UPDATE consents SET scope = '{}'", "scope_not_empty"),
        ("UPDATE consents SET expires_at = granted_at", "expires_after_granted"),
        ("UPDATE consents SET status = 'revoked'", "revoked_at_with_status"),
        ("UPDATE consents SET revoked_at = now()", "revoked_at_with_status"),
        ("UPDATE consents SET status = 'maybe'", "consentstatus"),
    ],
)
async def test_consent_rules(
    db_session: AsyncSession,
    make_person: MakePerson,
    statement: str,
    constraint: str,
) -> None:
    await make_person()

    await check_fails(db_session, statement, constraint)


async def test_consent_may_exist_before_its_person(db_session: AsyncSession) -> None:
    # The consent comes first; the person is created with it.
    consent = Consent(
        basis="Written consent",
        granted_at=GRANTED,
        scope=["identification"],
        expires_at=EXPIRES,
        confirmation_ref="HR-1",
    )
    db_session.add(consent)
    await db_session.flush()
    await db_session.refresh(consent)

    assert (consent.person_id, consent.status) == (None, ConsentStatus.VALID)


@pytest.mark.parametrize(
    ("status", "scope", "expires_at", "allowed"),
    [
        (ConsentStatus.VALID, ["identification"], EXPIRES, True),
        (ConsentStatus.VALID, ["identification", "other"], EXPIRES, True),
        (ConsentStatus.VALID, ["other"], EXPIRES, False),
        (ConsentStatus.VALID, ["identification"], NOW, False),
        (ConsentStatus.REVOKED, ["identification"], EXPIRES, False),
        (ConsentStatus.EXPIRED, ["identification"], EXPIRES, False),
    ],
)
def test_allows_search(
    status: ConsentStatus, scope: list[str], expires_at: datetime, allowed: bool
) -> None:
    # §11.8: valid, scope includes identification, expiry in the future.
    assert allows_search(status, scope, expires_at, NOW) is allowed


# Face vectors


async def test_vector_of_a_searchable_person_is_stored(
    db_session: AsyncSession, make_person: MakePerson
) -> None:
    person = await make_person()
    embedding = FaceEmbedding(
        person_id=person.id,
        vector=unit(0.6),
        model_version="insightface-buffalo_l-1.0",
    )
    db_session.add(embedding)
    await db_session.flush()
    embedding_id = embedding.id
    db_session.expire_all()

    stored = await db_session.get_one(FaceEmbedding, embedding_id)
    assert len(stored.vector) == EMBEDDING_DIM
    assert stored.vector[0] == pytest.approx(0.6)
    assert stored.created_at is not None


@pytest.mark.parametrize(
    "change",
    [
        pytest.param("UPDATE persons SET search_enabled = false", id="not-searchable"),
        pytest.param(
            "UPDATE persons SET search_enabled = false, status = 'removed', "
            "display_label = NULL, removed_at = now()",
            id="removed",
        ),
    ],
)
async def test_trigger_refuses_a_person_who_may_not_be_searched(
    db_session: AsyncSession, make_person: MakePerson, change: str
) -> None:
    # ТЗ §10.3: no record in the Face DB without a confirmed consent.
    person = await make_person()
    await db_session.execute(text(change))

    with pytest.raises(IntegrityError, match="needs a person with a valid"):
        async with db_session.begin_nested():
            db_session.add(
                FaceEmbedding(
                    person_id=person.id, vector=unit(), model_version="model-1"
                )
            )
            await db_session.flush()


@pytest.mark.parametrize(
    ("vector", "error"),
    [
        pytest.param([1.0] + [0.0] * (EMBEDDING_DIM - 2), "dimensions", id="511"),
        pytest.param([0.5] + [0.0] * (EMBEDDING_DIM - 1), "unit_length", id="short"),
        pytest.param([1.02] + [0.0] * (EMBEDDING_DIM - 1), "unit_length", id="long"),
    ],
)
async def test_vector_shape_is_checked(
    db_session: AsyncSession,
    make_person: MakePerson,
    vector: list[float],
    error: str,
) -> None:
    person = await make_person()

    with pytest.raises(DBAPIError, match=error):
        async with db_session.begin_nested():
            db_session.add(
                FaceEmbedding(person_id=person.id, vector=vector, model_version="m")
            )
            await db_session.flush()


async def test_vector_within_the_length_tolerance_is_stored(
    db_session: AsyncSession, make_person: MakePerson
) -> None:
    # The ML contract allows 1 ± 0.01.
    person = await make_person()
    db_session.add(
        FaceEmbedding(
            person_id=person.id,
            vector=[1.009] + [0.0] * (EMBEDDING_DIM - 1),
            model_version="m",
        )
    )
    await db_session.flush()


async def test_vector_needs_a_model_version(
    db_session: AsyncSession, make_person: MakePerson
) -> None:
    person = await make_person()

    with pytest.raises(IntegrityError, match="model_version_not_blank"):
        async with db_session.begin_nested():
            db_session.add(
                FaceEmbedding(person_id=person.id, vector=unit(), model_version=" ")
            )
            await db_session.flush()


async def test_nearest_vector_by_cosine_distance(
    db_session: AsyncSession, make_person: MakePerson
) -> None:
    # The operator identification will use (vector_cosine_ops).
    near, far = await make_person(), await make_person()
    db_session.add_all(
        [
            FaceEmbedding(person_id=near.id, vector=unit(0.9), model_version="m"),
            FaceEmbedding(person_id=far.id, vector=unit(0.1), model_version="m"),
        ]
    )
    await db_session.flush()

    nearest = await db_session.scalar(
        select(FaceEmbedding.person_id)
        .order_by(FaceEmbedding.vector.cosine_distance(unit(1.0)))
        .limit(1)
    )

    assert nearest == near.id


# What the app may not do


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("DELETE FROM persons", id="delete-person"),
        pytest.param("DELETE FROM consents", id="delete-consent"),
        pytest.param(
            "UPDATE face_embeddings SET model_version = 'other'", id="change-vector"
        ),
    ],
)
async def test_app_may_not(
    db_session: AsyncSession, make_person: MakePerson, statement: str
) -> None:
    person = await make_person()
    db_session.add(FaceEmbedding(person_id=person.id, vector=unit(), model_version="m"))
    await db_session.flush()

    with pytest.raises(DBAPIError, match="permission denied"):
        async with db_session.begin_nested():
            await db_session.execute(text(statement))


async def test_app_may_delete_vectors(
    db_session: AsyncSession, make_person: MakePerson
) -> None:
    # Revocation and removal delete them (§11.8).
    person = await make_person()
    db_session.add(FaceEmbedding(person_id=person.id, vector=unit(), model_version="m"))
    await db_session.flush()

    await db_session.execute(text("DELETE FROM face_embeddings"))
