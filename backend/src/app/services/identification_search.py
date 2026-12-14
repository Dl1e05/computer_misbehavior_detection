"""The identification search (SRS §11.2, §11.10), run by the timer worker.

One due identification at a time, each in its own transaction with its
audit entry (BE-FR-47): check the preconditions, compare the participant's
face with the searchable Face DB records, apply the decision rules, save
the result. Nothing else follows from a result (BE-FR-46).
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError, StatementError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.errors import describe, is_database_unavailable
from app.db.models import (
    AuditEntry,
    Consent,
    FaceEmbedding,
    Identification,
    Incident,
    ParticipantEmbedding,
    Person,
)
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.event import FailureCode
from app.domain.face import IDENTIFICATION_SCOPE, ConsentStatus
from app.domain.identification import (
    IDENTIFIABLE_INCIDENT_STATUSES,
    Decision,
    IdentificationStatus,
    Match,
    decide,
)
from app.services.realtime import announce_identification

logger = logging.getLogger(__name__)

BATCH = 20
# A failed search is tried this often in all, RETRY_AFTER apart: three
# attempts over about a minute (§11.7, proposed).
MAX_ATTEMPTS = 3
RETRY_AFTER = timedelta(seconds=20)
# A search slower than this counts as the Face DB being unavailable; the
# alarm never waits for it (BE-FR-23, BE-FR-34).
SEARCH_TIMEOUT_MS = 2000
# query_canceled: the statement timeout above, not an outage.
_TIMED_OUT = "57014"


@dataclass(frozen=True)
class SearchRules:
    # The Face DB's model version (§11.6).
    model_version: str
    top_k: int
    threshold: float
    margin: float

    @classmethod
    def from_settings(cls, settings: Settings) -> "SearchRules":
        return cls(
            model_version=settings.face_db_model_version,
            top_k=settings.ident_top_k,
            threshold=settings.ident_match_threshold,
            margin=settings.ident_margin,
        )


async def search_due_identifications(
    session_factory: async_sessionmaker[AsyncSession],
    rules: SearchRules,
    now: datetime,
    *,
    broken: set[uuid.UUID] | None = None,
) -> int:
    """Runs the due searches, one transaction each; returns how many ran.

    As with timers: one that fails for a reason other than a database
    outage is added to `broken` and left until a restart, so it cannot
    block the others.
    """
    statement = (
        select(Identification.id)
        .where(Identification.next_attempt_at <= now)
        .order_by(Identification.next_attempt_at)
        .limit(BATCH)
    )
    if broken:
        statement = statement.where(Identification.id.not_in(broken))
    async with session_factory() as session:
        due = (await session.scalars(statement)).all()

    ran = 0
    for identification_id in due:
        try:
            if await _search_one(session_factory, identification_id, rules, now):
                ran += 1
        except Exception as error:
            if is_database_unavailable(error):
                raise
            if broken is not None:
                broken.add(identification_id)
            logger.error(
                "identification %s failed, left until restart (%s)",
                identification_id,
                describe(error),
                exc_info=not isinstance(error, StatementError),
            )
    return ran


async def _search_one(
    session_factory: async_sessionmaker[AsyncSession],
    identification_id: uuid.UUID,
    rules: SearchRules,
    now: datetime,
) -> bool:
    async with session_factory() as session:
        # SKIP LOCKED: another worker has it, or the Head of Security is
        # deciding on it.
        identification = await session.scalar(
            select(Identification)
            .where(
                Identification.id == identification_id,
                Identification.next_attempt_at <= now,
            )
            .with_for_update(skip_locked=True)
        )
        if identification is None:
            return False
        incident = await session.get_one(Incident, identification.incident_id)
        identification.attempts += 1
        identification.next_attempt_at = None

        if incident.status not in IDENTIFIABLE_INCIDENT_STATUSES:
            # P2 no longer holds (e.g. a false alarm since the face came):
            # no query at all (§11.1). The result stays pending, never run.
            session.add(
                _entry(
                    identification,
                    result=AuditResult.DENIED,
                    reason=FailureCode.IDENTIFICATION_NOT_ALLOWED.value,
                )
            )
            await session.commit()
            return True

        decision = await _decide(session, identification, rules, now)
        if decision is None:
            _unavailable(identification, now)
            session.add(
                _entry(
                    identification,
                    result=AuditResult.FAILED,
                    reason=IdentificationStatus.DATABASE_UNAVAILABLE.value,
                )
            )
        else:
            _apply(identification, decision, rules)
            session.add(
                _entry(
                    identification,
                    result=AuditResult.SUCCESS,
                    reason=decision.status.value,
                    close_matches=decision.close_matches,
                )
            )
        # §11.2 step 7: a signal only; OP and HOS read the result over REST.
        await announce_identification(session, identification)
        await session.commit()
        logger.info(
            "identification %s: %s", identification.id, identification.status.value
        )
        return True


async def _decide(
    session: AsyncSession,
    identification: Identification,
    rules: SearchRules,
    now: datetime,
) -> Decision | None:
    """The result for this participant; None if the Face DB failed."""
    face = await session.scalar(
        select(ParticipantEmbedding).where(
            ParticipantEmbedding.participant_id == identification.participant_id
        )
    )
    if face is None:
        # P4 / R4: ML found no usable face.
        return Decision(IdentificationStatus.NO_USABLE_FACE)
    if face.embedding_model_version != rules.model_version:
        # §11.6: comparing vectors of two models means nothing.
        return Decision(IdentificationStatus.MODEL_VERSION_MISMATCH)
    try:
        async with session.begin_nested():
            # LOCAL: until this transaction ends (or the savepoint fails).
            await session.execute(
                text(f"SET LOCAL statement_timeout = {SEARCH_TIMEOUT_MS}")
            )
            matches = await top_matches(session, face.embedding, rules=rules, now=now)
    except DBAPIError as error:
        if is_database_unavailable(error) and not _timed_out(error):
            # The whole database is gone: nothing can be saved, so the
            # worker waits and this search runs again.
            raise
        logger.warning(
            "identification %s: face search failed (%s)",
            identification.id,
            describe(error),
        )
        return None
    return decide(matches, threshold=rules.threshold, margin=rules.margin)


async def top_matches(
    session: AsyncSession,
    vector: list[float],
    *,
    rules: SearchRules,
    now: datetime,
) -> list[Match]:
    """The persons closest to the face, best first, at most top_k of them.

    Only persons a consent lets be searched (§11.8, R-ID-7), and the filter
    is part of the query: search_enabled, and the person's active consent
    valid, for identification, and not past its end. The end
    date is checked here too: the expiry sweep runs only once a minute.

    One row per person (their closest vector), so a person enrolled with
    several photos cannot look like several close matches (R3). That needs
    the exact distances, so the HNSW index is not used; the Face DB of the
    demo is small (§12.4 allows an exact scan).
    """
    distance = func.min(FaceEmbedding.vector.cosine_distance(vector))
    rows = await session.execute(
        select(FaceEmbedding.person_id, distance)
        .join(Person, Person.id == FaceEmbedding.person_id)
        .join(Consent, Consent.id == Person.active_consent_id)
        .where(
            # Enough for removal too: a removed person is never searchable
            # (ck_persons_removed_is_empty).
            Person.search_enabled,
            Consent.person_id == Person.id,
            Consent.status == ConsentStatus.VALID,
            Consent.scope.contains([IDENTIFICATION_SCOPE]),
            Consent.expires_at > now,
            FaceEmbedding.model_version == rules.model_version,
        )
        .group_by(FaceEmbedding.person_id)
        .order_by(distance, FaceEmbedding.person_id)
        .limit(rules.top_k)
    )
    # pgvector keeps the distance within 0..2, so the score is within -1..1.
    return [
        Match(person_id=person_id, score=1 - float(found))
        for person_id, found in rows.all()
    ]


def _timed_out(error: DBAPIError) -> bool:
    return getattr(error.orig, "sqlstate", None) == _TIMED_OUT


def _unavailable(identification: Identification, now: datetime) -> None:
    # §11.7: shown as "temporarily unavailable"; tried again a few times.
    identification.status = IdentificationStatus.DATABASE_UNAVAILABLE
    if identification.attempts < MAX_ATTEMPTS:
        identification.next_attempt_at = now + RETRY_AFTER


def _apply(
    identification: Identification, decision: Decision, rules: SearchRules
) -> None:
    identification.status = decision.status
    if decision.status in (
        IdentificationStatus.CANDIDATE_PRESENTED,
        IdentificationStatus.NO_MATCH,
        IdentificationStatus.AMBIGUOUS,
    ):
        identification.model_version = rules.model_version
    if decision.candidate is not None:
        identification.candidate_person_id = decision.candidate.person_id
        identification.score = decision.candidate.score
    identification.close_matches = decision.close_matches


def _entry(
    identification: Identification,
    *,
    result: AuditResult,
    reason: str,
    close_matches: int | None = None,
) -> AuditEntry:
    # Who the candidate is stays in the identification row: the audit says
    # that a search ran and how it ended. Seen by the Head of Security only.
    context: dict[str, object] = {
        "incident_id": str(identification.incident_id),
        "participant_id": str(identification.participant_id),
        "attempt": identification.attempts,
    }
    if close_matches is not None:
        context["close_matches"] = close_matches
    return AuditEntry(
        actor_id=None,
        actor_role=None,
        action="identification.search",
        object_type=AuditObjectType.IDENTIFICATION,
        object_id=str(identification.id),
        result=result,
        reason=reason,
        access_context=context,
    )
