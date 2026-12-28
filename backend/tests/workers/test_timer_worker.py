"""The timer worker loop against a real database (SRS §6.5)."""

import asyncio
import json
import uuid
from asyncio import FIRST_COMPLETED
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.models import (
    AnalyticsNode,
    Camera,
    Consent,
    DeadLetter,
    Escalation,
    FaceMessageHold,
    Identification,
    Incident,
    Participant,
    ParticipantEmbedding,
    Person,
    Timer,
    User,
    WorkerStatus,
)
from app.db.session import build_engine, create_session_factory
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.camera import CameraSourceType
from app.domain.face import ConsentStatus
from app.domain.identification import IdentificationStatus, SnapshotQuality
from app.domain.incident import (
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
    TimerKind,
    TimerState,
)
from app.domain.worker import WorkerName
from app.mqtt.heartbeat import parse_heartbeat
from app.services import face_db, retention
from app.services.analytics import (
    HeartbeatApplied,
    apply_heartbeat,
    mark_silent_nodes_lost,
)
from app.services.changes import Actor
from app.services.face_db import (
    NewConsent,
    SweepResult,
    create_consent,
    create_person,
)
from app.services.identification_search import search_due_identifications
from app.services.retention import RetentionResult
from app.services.timers import fire_due_timers
from app.services.worker_status import save_worker_status
from app.workers import timers as worker

TIMEOUT = 10.0


@pytest.fixture
async def sessions(
    migrated_db: Settings,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    # The worker commits for real, so the tables are emptied after.
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text(
                        "TRUNCATE cameras, audit_entries, analytics_nodes, "
                        "notifications, worker_status, users, persons, "
                        "consents, dead_letters CASCADE"
                    )
                )
                await connection.execute(
                    text(
                        "UPDATE analytics_state SET status = 'lost', reason = NULL, "
                        "changed_at = now()"
                    )
                )
        finally:
            await owner.dispose()


async def add_due_escalation(sessions: async_sessionmaker[AsyncSession]) -> None:
    now = datetime.now(UTC)
    async with sessions() as session:
        camera = Camera(
            code="cam-01",
            name="Camera 1",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media-server/cam-01",
        )
        session.add(camera)
        await session.flush()
        incident = Incident(
            incident_type=IncidentType.FALL,
            severity=Severity.HIGH,
            status=IncidentStatus.NEW,
            camera_id=camera.id,
            occurred_at=now,
            created_received_at=now,
            model_version="test-model-1",
        )
        session.add(incident)
        await session.flush()
        session.add(
            Timer(
                incident_id=incident.id,
                kind=TimerKind.ESCALATION,
                deadline_at=now - timedelta(seconds=1),
            )
        )
        await session.commit()


async def escalations(sessions: async_sessionmaker[AsyncSession]) -> int:
    async with sessions() as session:
        return await session.scalar(select(func.count()).select_from(Escalation)) or 0


async def run_until_escalated(
    settings: Settings, sessions: async_sessionmaker[AsyncSession]
) -> None:
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await escalations(sessions) == 0:  # noqa: ASYNC110
                await asyncio.sleep(0.05)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def run_until_escalated_and_logged(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
    message: str,
) -> None:
    """Until the escalation fired and the message was logged, the worker
    still running. Both: the sweep and the face cleanup run after the timers
    in a tick, so the escalation alone may come before the log."""
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            while (  # noqa: ASYNC110
                await escalations(sessions) == 0 or message not in caplog.text
            ):
                await asyncio.sleep(0.05)
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.acceptance("T-RES-01")
async def test_worker_fires_due_timers(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.05)
    await add_due_escalation(sessions)

    await run_until_escalated(migrated_db, sessions)

    assert await escalations(sessions) == 1


async def test_worker_repeats_the_escalation_when_turned_on(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # BE-FR-35: the worker reads the repeat settings; 1 s apart, 2 levels.
    monkeypatch.setattr(worker, "TICK", 0.05)
    settings = migrated_db.model_copy(
        update={"escalation_repeat_seconds": 1, "escalation_max_level": 2}
    )
    await add_due_escalation(sessions)

    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await escalations(sessions) < 2:  # noqa: ASYNC110
                await asyncio.sleep(0.05)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async with sessions() as session:
        levels = sorted((await session.scalars(select(Escalation.level))).all())
        left = await session.scalar(
            select(func.count())
            .select_from(Timer)
            .where(Timer.state == TimerState.PENDING)
        )
    assert levels == [1, 2]
    assert left == 0  # the last level is not repeated


async def test_worker_keeps_going_while_the_database_is_down(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    failures = 2

    async def down_twice(*args: object, **kwargs: object) -> int:
        nonlocal failures
        if failures:
            failures -= 1
            raise OperationalError("SELECT ...", {}, Exception("connection lost"))
        return await fire_due_timers(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("app.workers.timers.fire_due_timers", down_twice)
    await add_due_escalation(sessions)

    await run_until_escalated(migrated_db, sessions)

    # Logged and survived: the timer still fired once the database was back.
    warnings = [r for r in caplog.records if "not reachable" in r.getMessage()]
    assert len(warnings) == 2


async def test_worker_stops_on_a_bug(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def bug(*args: object, **kwargs: object) -> int:
        raise RuntimeError("bug outside any single timer")

    monkeypatch.setattr("app.workers.timers.fire_due_timers", bug)

    with pytest.raises(RuntimeError, match="bug outside"):
        async with asyncio.timeout(TIMEOUT):
            await worker.run(migrated_db)


async def test_worker_tries_a_broken_timer_only_once(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Otherwise it would be retried, and logged, on every tick forever.
    monkeypatch.setattr(worker, "TICK", 0.01)
    tries = 0

    async def always_fails(*args: object) -> bool:
        nonlocal tries
        tries += 1
        raise RuntimeError("bug")

    monkeypatch.setattr("app.services.timers._fire_one", always_fails)
    await add_due_escalation(sessions)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.5)  # dozens of ticks
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert tries == 1


# Silent ML nodes (SRS §15 F1)

SILENCE = timedelta(seconds=15)
HEARTBEAT = parse_heartbeat(
    json.dumps(
        {
            "schema_version": "1.0",
            "node_id": "ml-node-1",
            "run_id": "run-1",
            "status": "online",
            "sent_at": "2026-12-05T09:00:00.000Z",
        }
    ).encode()
)


async def add_silent_node(sessions: async_sessionmaker[AsyncSession]) -> None:
    async with sessions() as session:
        await apply_heartbeat(
            session, HEARTBEAT, received_at=datetime.now(UTC) - timedelta(minutes=1)
        )
        await session.commit()


async def node(sessions: async_sessionmaker[AsyncSession]) -> AnalyticsNode:
    async with sessions() as session:
        stored = await session.get(AnalyticsNode, "ml-node-1")
    assert stored is not None
    return stored


async def run_until_lost(
    settings: Settings, sessions: async_sessionmaker[AsyncSession]
) -> None:
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            while (await node(sessions)).status is not AnalyticsNodeStatus.LOST:  # noqa: ASYNC110
                await asyncio.sleep(0.05)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_worker_marks_a_silent_node_lost(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.05)
    await add_silent_node(sessions)

    await run_until_lost(migrated_db, sessions)

    assert (await node(sessions)).lost_reason is AnalyticsLossReason.HEARTBEAT_TIMEOUT
    assert "analytics node ml-node-1 lost: no heartbeat for 15s" in caplog.text


async def test_heartbeat_check_survives_a_database_outage(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    failures = 2

    async def down_twice(*args: object, **kwargs: object) -> list[str]:
        nonlocal failures
        if failures:
            failures -= 1
            raise OperationalError("UPDATE ...", {}, Exception("connection lost"))
        return await mark_silent_nodes_lost(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("app.workers.timers.mark_silent_nodes_lost", down_twice)
    await add_silent_node(sessions)

    await run_until_lost(migrated_db, sessions)

    warnings = [r for r in caplog.records if "not reachable" in r.getMessage()]
    assert len(warnings) == 2


async def test_a_heartbeat_being_saved_wins_over_the_check(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    # The node was silent, but its heartbeat is saving right now (row
    # locked). The check waits for it and then finds the node alive.
    await add_silent_node(sessions)
    async with sessions() as heartbeat:
        await apply_heartbeat(heartbeat, HEARTBEAT, received_at=datetime.now(UTC))
        check = asyncio.create_task(worker.check_heartbeats(sessions, SILENCE))
        await asyncio.sleep(0.3)
        assert not check.done()  # really waiting on the heartbeat's lock
        await heartbeat.commit()

    assert await asyncio.wait_for(check, TIMEOUT) == []
    assert (await node(sessions)).status is AnalyticsNodeStatus.ONLINE


async def test_a_heartbeat_after_the_check_brings_the_node_back(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    # The other order: the check holds the row, the heartbeat waits, then
    # sees the node lost and reports it online again (a change to announce).
    await add_silent_node(sessions)
    async with sessions() as check:
        lost = await mark_silent_nodes_lost(
            check, now=datetime.now(UTC), silence=SILENCE
        )
        assert lost == ["ml-node-1"]

        async def save_heartbeat() -> HeartbeatApplied:
            async with sessions() as session:
                applied = await apply_heartbeat(
                    session, HEARTBEAT, received_at=datetime.now(UTC)
                )
                await session.commit()
                return applied

        heartbeat = asyncio.create_task(save_heartbeat())
        await asyncio.sleep(0.3)
        assert not heartbeat.done()
        await check.commit()

    applied = await asyncio.wait_for(heartbeat, TIMEOUT)
    assert applied.node_status is AnalyticsNodeStatus.ONLINE
    assert (await node(sessions)).status is AnalyticsNodeStatus.ONLINE


# Reporting for the health check (SRS §18.6)


async def reports(sessions: async_sessionmaker[AsyncSession]) -> list[datetime]:
    async with sessions() as session:
        status = await session.get(WorkerStatus, WorkerName.TIMERS)
    return [] if status is None else [status.reported_at]


async def test_worker_reports_itself_running(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.1)
    before = datetime.now(UTC)
    seen: list[datetime] = []

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while len(set(seen)) < 3:  # noqa: ASYNC110
                seen += await reports(sessions)
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async with sessions() as session:
        status = await session.get(WorkerStatus, WorkerName.TIMERS)
    assert status is not None
    assert before <= status.started_at <= seen[0]
    assert (status.broker_connected, status.last_event_at) == (None, None)


async def test_worker_reports_at_most_every_few_seconds(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Not on every 1 s tick: one small write per REPORT_EVERY is enough.
    # Counted in ticks, not seconds: a busy machine (the full suite, CI)
    # may take any time for them; REPORT_EVERY cannot pass meanwhile.
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "REPORT_EVERY", 3600.0)
    written = 0
    ticks = 0
    dozens = asyncio.Event()
    real_fire = fire_due_timers

    async def counting(*args: Any, **kwargs: Any) -> None:
        nonlocal written
        written += 1
        await save_worker_status(*args, **kwargs)

    async def ticking(*args: Any, **kwargs: Any) -> int:
        nonlocal ticks
        ticks += 1
        if ticks == 30:
            dozens.set()
        return await real_fire(*args, **kwargs)

    monkeypatch.setattr("app.workers.timers.save_worker_status", counting)
    monkeypatch.setattr("app.workers.timers.fire_due_timers", ticking)
    task = asyncio.create_task(worker.run(migrated_db))
    waiting = asyncio.create_task(dozens.wait())
    try:
        # The worker too: if it stops first, its own error is the failure,
        # not a timeout 30 s later.
        await asyncio.wait({task, waiting}, timeout=30, return_when=FIRST_COMPLETED)
        if task.done():
            task.result()
            raise AssertionError("the worker stopped")
        assert dozens.is_set(), "no 30 ticks in 30 s"
    finally:
        waiting.cancel()
        task.cancel()
        await asyncio.gather(task, waiting, return_exceptions=True)

    assert written == 1
    assert await reports(sessions) != []


async def test_a_failing_tick_is_not_reported_as_running(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The database answers the report but the work fails each time: the
    # row must age, so the health check shows the worker as not working.
    monkeypatch.setattr(worker, "TICK", 0.01)

    async def always_down(*args: object, **kwargs: object) -> int:
        raise OperationalError("SELECT ...", {}, Exception("connection lost"))

    monkeypatch.setattr("app.workers.timers.fire_due_timers", always_down)
    monkeypatch.setattr(worker, "MAX_DELAY", 0.01)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await reports(sessions) == []


async def add_person_whose_consent_ended(
    sessions: async_sessionmaker[AsyncSession],
) -> Person:
    now = datetime.now(UTC)
    then = now - timedelta(days=1)  # when it was recorded, still current
    async with sessions() as session:
        user = User(
            login=f"adm-{uuid.uuid4().hex[:6]}",
            password_hash="x",
            role=Role.ADMINISTRATOR,
        )
        session.add(user)
        await session.flush()
        actor = Actor(id=user.id, role=user.role, request_id=None)
        consent = await create_consent(
            session,
            NewConsent(
                basis="Written consent",
                granted_at=now - timedelta(days=2),
                scope=["identification"],
                expires_at=now - timedelta(seconds=1),
                confirmation_ref="HR-1",
            ),
            person_id=None,
            actor=actor,
            now=then,
        )
        person = await create_person(
            session, display_label="P", consent_id=consent.id, actor=actor, now=then
        )
        await session.commit()
        return person


async def test_worker_expires_ended_consents(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    person = await add_person_whose_consent_ended(sessions)

    async def searchable() -> bool:
        async with sessions() as session:
            found = await session.get_one(Person, person.id)
            return found.search_enabled

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await searchable():  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async with sessions() as session:
        statuses = list(await session.scalars(select(Consent.status)))
    assert statuses == [ConsentStatus.EXPIRED]


async def test_worker_sweeps_consents_once_a_minute(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On the first tick, then not on every 1 s tick.
    monkeypatch.setattr(worker, "TICK", 0.01)
    swept = 0

    async def counting(*args: Any, **kwargs: Any) -> SweepResult:
        nonlocal swept
        swept += 1
        return SweepResult(expired=0, more=False)

    monkeypatch.setattr("app.workers.timers.expire_consents", counting)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.5)  # dozens of ticks
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert swept == 1


async def test_worker_clears_a_backlog_without_waiting_a_minute(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Many consents ending at once: one batch per tick until none is left
    # (BE-FR-65: "at once"), not one batch a minute.
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(face_db, "SWEEP_BATCH", 1)
    for _ in range(3):
        await add_person_whose_consent_ended(sessions)

    async def searchable() -> int:
        async with sessions() as session:
            statement = select(func.count()).where(Person.search_enabled)
            return await session.scalar(statement) or 0

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        # Far less than CONSENT_SWEEP_EVERY.
        async with asyncio.timeout(TIMEOUT):
            while await searchable():  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_a_broken_sweep_does_not_stop_the_timers(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A bug in the expiry sweep is logged; the incident timers go on.
    monkeypatch.setattr(worker, "TICK", 0.05)

    async def broken(*args: Any, **kwargs: Any) -> SweepResult:
        raise RuntimeError("bug in the sweep")

    monkeypatch.setattr("app.workers.timers.expire_consents", broken)
    await add_due_escalation(sessions)

    await run_until_escalated_and_logged(
        migrated_db, sessions, caplog, "consent expiry sweep failed"
    )

    assert await escalations(sessions) == 1


async def test_sweep_waits_out_a_database_outage_like_the_rest(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unreachable is not a bug: raised, so the loop waits and tries again.
    async def down(*args: Any, **kwargs: Any) -> SweepResult:
        raise OperationalError("SELECT ...", {}, Exception("connection lost"))

    monkeypatch.setattr("app.workers.timers.expire_consents", down)
    engine = build_engine(migrated_db)
    try:
        with pytest.raises(OperationalError):
            await worker.sweep_consents(create_session_factory(engine))
    finally:
        await engine.dispose()


# Face messages whose event never came


async def add_held_faces(sessions: async_sessionmaker[AsyncSession]) -> None:
    """One held face message past its grace period, one still within it."""
    now = datetime.now(UTC)
    async with sessions() as session:
        camera = Camera(
            code="cam-01",
            name="Camera 1",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media-server/cam-01",
        )
        session.add(camera)
        await session.flush()
        for expires_at in (now - timedelta(seconds=1), now + timedelta(minutes=5)):
            session.add(
                FaceMessageHold(
                    event_id=uuid.uuid4(),
                    track_id=1,
                    camera_id=camera.id,
                    snapshot_quality=SnapshotQuality.NO_USABLE_FACE,
                    received_at=expires_at - timedelta(seconds=60),
                    expires_at=expires_at,
                )
            )
        await session.commit()


async def held(sessions: async_sessionmaker[AsyncSession]) -> int:
    async with sessions() as session:
        statement = select(func.count()).select_from(FaceMessageHold)
        return await session.scalar(statement) or 0


async def test_worker_drops_face_messages_past_their_grace_period(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    await add_held_faces(sessions)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await held(sessions) == 2:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await held(sessions) == 1


async def test_a_broken_face_cleanup_does_not_stop_the_timers(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.05)

    async def broken(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("bug in the cleanup")

    monkeypatch.setattr("app.workers.timers.drop_expired_holds", broken)
    await add_due_escalation(sessions)

    await run_until_escalated_and_logged(
        migrated_db, sessions, caplog, "face message cleanup failed"
    )

    assert await escalations(sessions) == 1


async def test_face_cleanup_waits_out_a_database_outage_like_the_rest(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def down(*args: Any, **kwargs: Any) -> int:
        raise OperationalError("DELETE ...", {}, Exception("connection lost"))

    monkeypatch.setattr("app.workers.timers.drop_expired_holds", down)
    engine = build_engine(migrated_db)
    try:
        with pytest.raises(OperationalError):
            await worker.drop_face_holds(create_session_factory(engine))
    finally:
        await engine.dispose()


# Identification searches (SRS §11.2)


async def add_due_search(sessions: async_sessionmaker[AsyncSession]) -> uuid.UUID:
    """A fall with one participant whose face matches nobody: no Face DB."""
    now = datetime.now(UTC)
    async with sessions() as session:
        camera = Camera(
            code="cam-01",
            name="Camera 1",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media-server/cam-01",
        )
        session.add(camera)
        await session.flush()
        incident = Incident(
            incident_type=IncidentType.FALL,
            severity=Severity.HIGH,
            status=IncidentStatus.NEW,
            camera_id=camera.id,
            occurred_at=now,
            created_received_at=now,
            model_version="test-model-1",
        )
        session.add(incident)
        await session.flush()
        participant = Participant(
            incident_id=incident.id,
            run_id="run-1",
            track_id=1,
            confidence=0.9,
            model_version="test-model-1",
        )
        session.add(participant)
        await session.flush()
        session.add(
            ParticipantEmbedding(
                participant_id=participant.id,
                embedding=[1.0] + [0.0] * 511,
                embedding_model_version="insightface-buffalo_l-1.0",
            )
        )
        identification = Identification(
            incident_id=incident.id,
            participant_id=participant.id,
            next_attempt_at=now,
        )
        session.add(identification)
        await session.commit()
        return identification.id


async def test_worker_runs_due_identification_searches(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    identification_id = await add_due_search(sessions)

    async def status() -> IdentificationStatus:
        async with sessions() as session:
            found = await session.get_one(Identification, identification_id)
            return found.status

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await status() is IdentificationStatus.PENDING:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await status() is IdentificationStatus.NO_MATCH


async def test_a_broken_search_does_not_stop_the_timers(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.05)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("bug in the search")

    monkeypatch.setattr("app.services.identification_search.decide", broken)
    await add_due_escalation(sessions)
    async with sessions() as session:
        camera = await session.scalar(select(Camera))
        assert camera is not None
        camera.code = "cam-00"
        await session.commit()
    await add_due_search(sessions)

    await run_until_escalated(migrated_db, sessions)

    assert await escalations(sessions) == 1
    assert "failed, not tried again" in caplog.text


async def test_a_slow_search_does_not_delay_the_timers(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # BE-FR-34: the searches run in their own task.
    monkeypatch.setattr(worker, "TICK", 0.05)
    started = asyncio.Event()

    async def hangs(*args: Any, **kwargs: Any) -> int:
        started.set()
        await asyncio.Event().wait()
        return 0

    monkeypatch.setattr(worker, "search_due_identifications", hangs)
    await add_due_escalation(sessions)

    await run_until_escalated(migrated_db, sessions)

    assert started.is_set()
    assert await escalations(sessions) == 1


async def test_a_bug_in_the_search_loop_stops_the_worker(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)

    async def bug(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("bug outside any single search")

    monkeypatch.setattr(worker, "search_due_identifications", bug)

    with pytest.raises(RuntimeError, match="bug outside any single search"):
        async with asyncio.timeout(TIMEOUT):
            await worker.run(migrated_db)


async def test_searches_wait_out_a_database_outage(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    failures = 2
    real = search_due_identifications

    async def down_twice(*args: Any, **kwargs: Any) -> int:
        nonlocal failures
        if failures:
            failures -= 1
            raise OperationalError("SELECT ...", {}, Exception("connection lost"))
        return await real(*args, **kwargs)

    monkeypatch.setattr(worker, "search_due_identifications", down_twice)
    identification_id = await add_due_search(sessions)

    async def status() -> IdentificationStatus:
        async with sessions() as session:
            found = await session.get_one(Identification, identification_id)
            return found.status

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await status() is IdentificationStatus.PENDING:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await status() is IdentificationStatus.NO_MATCH
    warnings = [
        record
        for record in caplog.records
        if "identification search: database not reachable" in record.getMessage()
    ]
    assert len(warnings) == 2


async def test_worker_reports_what_its_searches_saw_of_the_face_db(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # §18.6: the Face DB as the searches find it.
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.05)
    await add_due_search(sessions)

    async def face_db() -> bool | None:
        async with sessions() as session:
            status = await session.get(WorkerStatus, WorkerName.TIMERS)
            return None if status is None else status.face_db_available

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await face_db() is not True:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await face_db() is True


# Retention (OQ-17)


async def add_old_dead_letters(
    sessions: async_sessionmaker[AsyncSession], count: int
) -> None:
    received = datetime.now(UTC) - timedelta(days=31)
    async with sessions() as session:
        for _ in range(count):
            session.add(
                DeadLetter(
                    received_at=received,
                    topic="events/cam-01",
                    failure_code="MALFORMED_JSON",
                    payload_hash="a" * 64,
                )
            )
        await session.commit()


async def dead_letters(sessions: async_sessionmaker[AsyncSession]) -> int:
    async with sessions() as session:
        return await session.scalar(select(func.count()).select_from(DeadLetter)) or 0


async def test_worker_deletes_rows_past_their_retention(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    caplog.set_level("INFO", logger=worker.__name__)
    await add_old_dead_letters(sessions, 1)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await dead_letters(sessions):  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert "retention: deleted dead_letters=1" in caplog.text


async def test_worker_uses_the_configured_periods(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 31 days old, kept for 60: nothing is deleted.
    monkeypatch.setattr(worker, "TICK", 0.01)
    await add_old_dead_letters(sessions, 1)
    ran = asyncio.Event()
    real = retention.delete_expired_rows

    async def watched(*args: Any, **kwargs: Any) -> RetentionResult:
        result = await real(*args, **kwargs)
        ran.set()
        return result

    monkeypatch.setattr(worker, "delete_expired_rows", watched)
    settings = migrated_db.model_copy(update={"retention_dead_letters_days": 60})
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            await ran.wait()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await dead_letters(sessions) == 1


async def test_worker_sweeps_retention_every_few_minutes(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On the first tick, then not on every 1 s tick.
    monkeypatch.setattr(worker, "TICK", 0.01)
    swept = 0

    async def counting(*args: Any, **kwargs: Any) -> RetentionResult:
        nonlocal swept
        swept += 1
        return RetentionResult(deleted={}, more=False)

    monkeypatch.setattr(worker, "delete_expired_rows", counting)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.5)  # dozens of ticks
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert swept == 1


async def test_worker_clears_a_retention_backlog_without_waiting(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "RETENTION_BACKLOG_PAUSE", 0.05)
    monkeypatch.setattr(retention, "BATCH", 1)
    await add_old_dead_letters(sessions, 3)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        # Far less than RETENTION_SWEEP_EVERY.
        async with asyncio.timeout(TIMEOUT):
            while await dead_letters(sessions):  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_a_retention_backlog_does_not_take_every_tick(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The incident timers keep their second (SRS §6.5).
    monkeypatch.setattr(worker, "TICK", 0.01)
    swept = 0

    async def backlog(*args: Any, **kwargs: Any) -> RetentionResult:
        nonlocal swept
        swept += 1
        return RetentionResult(deleted={"dead_letters": 1}, more=True)

    monkeypatch.setattr(worker, "delete_expired_rows", backlog)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.5)  # dozens of ticks, far less than the pause
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert swept == 1


async def test_a_broken_retention_sweep_does_not_stop_the_timers(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.05)

    async def broken(*args: Any, **kwargs: Any) -> RetentionResult:
        raise RuntimeError("bug in the retention sweep")

    monkeypatch.setattr(worker, "delete_expired_rows", broken)
    await add_due_escalation(sessions)

    await run_until_escalated_and_logged(
        migrated_db, sessions, caplog, "retention sweep failed"
    )

    assert await escalations(sessions) == 1


async def test_a_broken_retention_sweep_is_tried_again_later(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Not on every tick: the same bug would only fill the log.
    async def broken(*args: Any, **kwargs: Any) -> RetentionResult:
        raise RuntimeError("bug in the retention sweep")

    monkeypatch.setattr(worker, "delete_expired_rows", broken)
    engine = build_engine(migrated_db)
    try:
        more = await worker.sweep_retention(
            create_session_factory(engine),
            retention.RetentionRules.from_settings(migrated_db),
        )
    finally:
        await engine.dispose()

    assert more is False


async def test_retention_sweep_waits_out_a_database_outage_like_the_rest(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def down(*args: Any, **kwargs: Any) -> RetentionResult:
        raise OperationalError("DELETE ...", {}, Exception("connection lost"))

    monkeypatch.setattr(worker, "delete_expired_rows", down)
    engine = build_engine(migrated_db)
    try:
        with pytest.raises(OperationalError):
            await worker.sweep_retention(
                create_session_factory(engine),
                retention.RetentionRules.from_settings(migrated_db),
            )
    finally:
        await engine.dispose()


async def test_retention_sweep_commits_and_reports_more(
    migrated_db: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A full batch may leave more; a short one leaves none.
    monkeypatch.setattr(retention, "BATCH", 2)
    await add_old_dead_letters(sessions, 3)
    rules = retention.RetentionRules.from_settings(migrated_db)

    first = await worker.sweep_retention(sessions, rules)
    second = await worker.sweep_retention(sessions, rules)

    assert (first, second) == (True, False)
    assert await dead_letters(sessions) == 0
