import math
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Camera, Incident, Participant
from app.domain.incident import (
    SEVERITY_BY_TYPE,
    TERMINAL_STATUSES,
    ClipState,
    IncidentStatus,
    IncidentType,
    Severity,
)

# The make_camera fixture (tests/conftest.py); test modules cannot import
# conftest types.
MakeCamera = Callable[[str], Awaitable[Camera]]


def make_incident(camera_id: uuid.UUID, **changes: object) -> Incident:
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera_id,
        occurred_at=datetime(2026, 1, 1, tzinfo=UTC),
        created_received_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
        model_version="test-model-1",
    )
    for name, value in changes.items():
        setattr(incident, name, value)
    return incident


async def test_incident_gets_database_defaults(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    incident = make_incident(camera_id)
    db_session.add(incident)
    await db_session.flush()
    await db_session.refresh(incident)

    assert incident.clip_state is ClipState.PENDING
    assert incident.version == 1
    assert incident.zone_id is None
    assert incident.measures is None


async def test_incident_clip_can_be_deleted_by_retention(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    db_session.add(make_incident(camera_id, clip_state=ClipState.DELETED))
    await db_session.flush()


async def test_incident_clip_state_is_checked(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    incident = make_incident(camera_id)
    db_session.add(incident)
    await db_session.flush()
    with pytest.raises(IntegrityError, match="ck_incidents_clipstate"):
        await db_session.execute(
            text("UPDATE incidents SET clip_state = 'gone' WHERE id = :id"),
            {"id": incident.id},
        )


async def test_severity_must_match_incident_type(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # A fall is HIGH (SRS §5); the database refuses any other severity.
    db_session.add(make_incident(camera_id, severity=Severity.MEDIUM))
    with pytest.raises(IntegrityError, match="ck_incidents_severity_matches_type"):
        await db_session.flush()


async def test_severity_check_matches_domain_map(
    db_session: AsyncSession, camera_id: uuid.UUID, zone_id: uuid.UUID
) -> None:
    # Autogenerate does not compare CHECK bodies, so a change to
    # SEVERITY_BY_TYPE without a migration would only show up here.
    accepted = set()
    for incident_type in IncidentType:
        for severity in Severity:
            try:
                async with db_session.begin_nested():
                    db_session.add(
                        make_incident(
                            camera_id,
                            incident_type=incident_type,
                            severity=severity,
                            zone_id=zone_id,
                        )
                    )
            except IntegrityError:
                continue
            accepted.add((incident_type, severity))

    assert accepted == set(SEVERITY_BY_TYPE.items())


async def test_zone_intrusion_needs_a_zone(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # V11 (SRS §7.4).
    db_session.add(
        make_incident(
            camera_id,
            incident_type=IncidentType.ZONE_INTRUSION,
            severity=Severity.MEDIUM,
        )
    )
    with pytest.raises(IntegrityError, match="ck_incidents_zone_intrusion_requires"):
        await db_session.flush()


async def test_zone_intrusion_with_a_zone_is_accepted(
    db_session: AsyncSession, camera_id: uuid.UUID, zone_id: uuid.UUID
) -> None:
    db_session.add(
        make_incident(
            camera_id,
            incident_type=IncidentType.ZONE_INTRUSION,
            severity=Severity.MEDIUM,
            zone_id=zone_id,
        )
    )
    await db_session.flush()


@pytest.mark.parametrize(
    "measures",
    [
        pytest.param(None, id="no measures"),
        pytest.param("   ", id="spaces"),
        pytest.param("\n", id="newline"),
        pytest.param(" \t\r\n ", id="mixed whitespace"),
    ],
)
@pytest.mark.acceptance("T-INC-05")
async def test_closed_incident_needs_measures(
    db_session: AsyncSession, camera_id: uuid.UUID, measures: str | None
) -> None:
    # I7 (SRS §12.5).
    db_session.add(
        make_incident(
            camera_id,
            status=IncidentStatus.CLOSED,
            measures=measures,
        )
    )
    with pytest.raises(IntegrityError, match="ck_incidents_closed_requires_measures"):
        await db_session.flush()


async def test_closed_incident_with_measures_is_accepted(
    db_session: AsyncSession,
    camera_id: uuid.UUID,
) -> None:
    incident = make_incident(
        camera_id,
        status=IncidentStatus.CLOSED,
        measures="Guard sent to the corridor",
    )
    db_session.add(incident)
    await db_session.flush()

    assert incident.id is not None


async def test_occurred_at_is_required(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # No default on purpose: the time must come from the ML event.
    db_session.add(make_incident(camera_id, occurred_at=None))
    with pytest.raises(IntegrityError, match="occurred_at"):
        await db_session.flush()


async def test_received_at_is_required(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # No default on purpose: ingest sets it when the message arrives.
    db_session.add(make_incident(camera_id, created_received_at=None))
    with pytest.raises(IntegrityError, match="created_received_at"):
        await db_session.flush()


async def test_incident_needs_an_existing_camera(db_session: AsyncSession) -> None:
    db_session.add(make_incident(camera_id=uuid.uuid4()))
    with pytest.raises(IntegrityError, match="fk_incidents_camera_id_cameras"):
        await db_session.flush()


def make_participant(incident_id: uuid.UUID, **changes: object) -> Participant:
    participant = Participant(
        incident_id=incident_id,
        run_id="run-1",
        track_id=17,
        confidence=0.9,
        bbox=[0.25, 0.1, 0.5, 0.75],
        model_version="test-model-1",
    )
    for name, value in changes.items():
        setattr(participant, name, value)
    return participant


async def test_participant_round_trips(
    db_session: AsyncSession, incident_id: uuid.UUID
) -> None:
    participant = make_participant(incident_id)
    db_session.add(participant)
    await db_session.flush()

    participant_id = participant.id
    db_session.expire_all()
    stored = await db_session.scalar(
        select(Participant).where(Participant.id == participant_id)
    )
    assert stored is not None
    assert stored.run_id == "run-1"
    assert stored.track_id == 17
    assert stored.bbox == [0.25, 0.1, 0.5, 0.75]
    assert stored.confidence == 0.9
    assert stored.snapshot_ref is None


async def test_participant_without_bbox_is_accepted(
    db_session: AsyncSession, incident_id: uuid.UUID
) -> None:
    # bbox is optional in the event contract (SRS §7.3).
    db_session.add(make_participant(incident_id, bbox=None))
    await db_session.flush()


async def test_track_is_unique_within_an_incident_and_run(
    db_session: AsyncSession, incident_id: uuid.UUID
) -> None:
    db_session.add(make_participant(incident_id))
    await db_session.flush()

    db_session.add(make_participant(incident_id))
    with pytest.raises(
        IntegrityError, match="uq_participants_incident_id_run_id_track_id"
    ):
        await db_session.flush()


async def test_same_track_in_another_run_is_accepted(
    db_session: AsyncSession, incident_id: uuid.UUID
) -> None:
    # After a restart ML counts tracks from 0 again: another person.
    db_session.add_all(
        [
            make_participant(incident_id),
            make_participant(incident_id, run_id="run-2"),
        ]
    )
    await db_session.flush()


async def test_largest_track_id_is_stored(
    db_session: AsyncSession, incident_id: uuid.UUID
) -> None:
    # The largest track_id the event contract lets through.
    db_session.add(make_participant(incident_id, track_id=2**63 - 1))
    await db_session.flush()


async def test_participant_needs_a_run_id(
    db_session: AsyncSession, incident_id: uuid.UUID
) -> None:
    db_session.add(make_participant(incident_id, run_id=None))
    with pytest.raises(IntegrityError, match="run_id"):
        await db_session.flush()


async def test_same_track_in_another_incident_is_accepted(
    db_session: AsyncSession,
    camera_id: uuid.UUID,
    incident_id: uuid.UUID,
) -> None:
    second = make_incident(camera_id)
    db_session.add(second)
    await db_session.flush()

    db_session.add_all([make_participant(incident_id), make_participant(second.id)])
    await db_session.flush()


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        pytest.param(
            {"confidence": 1.5}, "ck_participants_confidence_in_range", id="conf > 1"
        ),
        pytest.param(
            {"confidence": -0.1}, "ck_participants_confidence_in_range", id="conf < 0"
        ),
        pytest.param(
            {"track_id": -1}, "ck_participants_track_id_not_negative", id="track < 0"
        ),
    ],
)
async def test_invalid_participant_is_rejected(
    db_session: AsyncSession,
    incident_id: uuid.UUID,
    changes: dict[str, object],
    constraint: str,
) -> None:
    db_session.add(make_participant(incident_id, **changes))
    with pytest.raises(IntegrityError, match=constraint):
        await db_session.flush()


async def test_participants_are_removed_with_their_incident(
    db_session: AsyncSession,
    incident_id: uuid.UUID,
) -> None:
    db_session.add(make_participant(incident_id))
    await db_session.flush()

    await db_session.execute(
        text("DELETE FROM incidents WHERE id = :id"), {"id": incident_id}
    )

    remaining = await db_session.scalar(
        text("SELECT count(*) FROM participants WHERE incident_id = :id"),
        {"id": incident_id},
    )
    assert remaining == 0


@pytest.mark.parametrize(
    ("bbox", "constraint"),
    [
        pytest.param([0.1, 0.1, 0.9], "bbox_", id="3 values"),
        pytest.param([0.1, 0.1, 0.9, 0.9, 0.9], "bbox_has_4_values", id="5 values"),
        pytest.param([412.0, 188.5, 498.0, 402.0], "bbox_normalized", id="pixels"),
        pytest.param([-0.1, 0.1, 0.9, 0.9], "bbox_normalized", id="below 0"),
        pytest.param([0.1, 0.1, 0.9, 1.1], "bbox_normalized", id="above 1"),
        pytest.param([0.9, 0.1, 0.1, 0.9], "bbox_normalized", id="x reversed"),
        pytest.param([0.1, 0.9, 0.9, 0.1], "bbox_normalized", id="y reversed"),
        pytest.param([0.1, None, 0.9, 0.9], "bbox_normalized", id="null inside"),
        pytest.param([0.1, 0.1, math.nan, 0.9], "bbox_normalized", id="NaN"),
    ],
)
async def test_invalid_bbox_is_rejected(
    db_session: AsyncSession,
    camera_id: uuid.UUID,
    incident_id: uuid.UUID,
    bbox: list[float],
    constraint: str,
) -> None:
    for row, table in (
        (make_participant(incident_id, bbox=bbox), "participants"),
        (make_incident(camera_id, bbox=bbox), "incidents"),
    ):
        with pytest.raises(IntegrityError, match=f"ck_{table}_{constraint}"):
            async with db_session.begin_nested():
                db_session.add(row)


@pytest.mark.parametrize(
    "box",
    [
        pytest.param([0.0, 0.0, 1.0, 1.0], id="whole frame"),
        pytest.param([1.0, 0.1, 1.0, 0.9], id="no width"),
        pytest.param([0.1, 0.5, 0.9, 0.5], id="no height"),
    ],
)
async def test_bbox_limits_are_accepted(
    db_session: AsyncSession,
    camera_id: uuid.UUID,
    incident_id: uuid.UUID,
    box: list[float],
) -> None:
    db_session.add_all(
        [make_participant(incident_id, bbox=box), make_incident(camera_id, bbox=box)]
    )
    await db_session.flush()


async def test_fire_keeps_its_detection_data(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    incident = make_incident(
        camera_id,
        incident_type=IncidentType.FIRE,
        severity=Severity.CRITICAL,
        model_version="fire-1.0",
        confidence=0.87,
        bbox=[0.25, 0.5, 0.5, 0.75],
        zone_version=3,
    )
    db_session.add(incident)
    await db_session.flush()

    incident_id = incident.id
    db_session.expire_all()
    stored = await db_session.get(Incident, incident_id)
    assert stored is not None
    assert stored.model_version == "fire-1.0"
    assert stored.confidence == 0.87
    assert stored.bbox == [0.25, 0.5, 0.5, 0.75]
    assert stored.zone_version == 3


@pytest.mark.parametrize("confidence", [-0.1, 1.5, math.nan])
async def test_incident_confidence_must_be_in_range(
    db_session: AsyncSession, camera_id: uuid.UUID, confidence: float
) -> None:
    db_session.add(make_incident(camera_id, confidence=confidence))
    with pytest.raises(IntegrityError, match="ck_incidents_confidence_in_range"):
        await db_session.flush()


async def test_incident_needs_a_model_version(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    db_session.add(make_incident(camera_id, model_version=None))
    with pytest.raises(IntegrityError, match="model_version"):
        await db_session.flush()


# One open fight per camera and episode


def make_fight(camera_id: uuid.UUID, **changes: object) -> Incident:
    fight = {
        "incident_type": IncidentType.FIGHT,
        "severity": Severity.CRITICAL,
        "status": IncidentStatus.SUSPECTED,
        "episode_id": "episode-1",
    }
    return make_incident(camera_id, **(fight | changes))


async def test_second_open_fight_of_an_episode_is_refused(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    db_session.add(make_fight(camera_id))
    await db_session.flush()

    db_session.add(make_fight(camera_id, status=IncidentStatus.NEW))
    with pytest.raises(IntegrityError, match="uq_incidents_open_episode"):
        await db_session.flush()


async def test_only_open_incidents_count_for_an_episode(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # Autogenerate does not compare the index condition, so a change to
    # TERMINAL_STATUSES without a migration would only show up here.
    clashing = set()
    for status in IncidentStatus:
        episode = f"episode-{status.value}"
        try:
            async with db_session.begin_nested():
                db_session.add(
                    make_fight(
                        camera_id, status=status, episode_id=episode, measures="x"
                    )
                )
                await db_session.flush()
                db_session.add(make_fight(camera_id, episode_id=episode))
        except IntegrityError:
            clashing.add(status)

    assert clashing == set(IncidentStatus) - TERMINAL_STATUSES


async def test_same_episode_on_another_camera_is_accepted(
    db_session: AsyncSession, camera_id: uuid.UUID, make_camera: MakeCamera
) -> None:
    other = await make_camera("cam-02")
    db_session.add_all([make_fight(camera_id), make_fight(other.id)])
    await db_session.flush()


async def test_incidents_without_an_episode_never_clash(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    db_session.add_all(
        [make_fight(camera_id, episode_id=None), make_fight(camera_id, episode_id=None)]
    )
    await db_session.flush()


async def test_decision_note_is_optional_free_text(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    without = make_incident(camera_id)
    with_note = make_incident(camera_id, decision_note="A cat, not a person.")
    db_session.add_all([without, with_note])
    await db_session.flush()
    await db_session.refresh(without)
    await db_session.refresh(with_note)

    assert without.decision_note is None
    assert with_note.decision_note == "A cat, not a person."


# When BE received the event that made it an alarm (BE-NFR-03)


@pytest.mark.parametrize(
    "status", [IncidentStatus.SUSPECTED, IncidentStatus.NOT_CONFIRMED]
)
async def test_a_fight_that_never_rang_has_no_alarm_time(
    db_session: AsyncSession, camera_id: uuid.UUID, status: IncidentStatus
) -> None:
    db_session.add(
        make_fight(
            camera_id,
            status=status,
            alarm_received_at=datetime(2026, 1, 1, 0, 0, 5, tzinfo=UTC),
        )
    )
    with pytest.raises(
        IntegrityError, match="ck_incidents_alarm_received_only_for_alarms"
    ):
        await db_session.flush()


async def test_the_alarm_is_never_before_the_first_event(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    db_session.add(
        make_incident(
            camera_id, alarm_received_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        )
    )
    with pytest.raises(
        IntegrityError, match="ck_incidents_alarm_received_after_creation"
    ):
        await db_session.flush()


@pytest.mark.parametrize(
    "status",
    sorted(
        set(IncidentStatus) - {IncidentStatus.SUSPECTED, IncidentStatus.NOT_CONFIRMED}
    ),
)
async def test_every_status_after_the_alarm_keeps_its_time(
    db_session: AsyncSession, camera_id: uuid.UUID, status: IncidentStatus
) -> None:
    # Made before the column, an alarm may have none; later ones keep it.
    changes: dict[str, object] = {"status": status, "measures": "Done"}
    for alarm_received_at in (None, datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC)):
        db_session.add(
            make_incident(camera_id, alarm_received_at=alarm_received_at, **changes)
        )
        await db_session.flush()
