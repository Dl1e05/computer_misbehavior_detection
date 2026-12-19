"""What the load drill sends, and when (T-NFR-01, T-NFR-02; task 25 D3).

Synthetic events in the agreed contract shape (SRS §7.2), as ML would send
them, for a few cameras at once. Each camera makes one incident every
`every` seconds, its types in turn:

- fall: a detection, and a repeat of it 5 s later (attached, BE-FR-19);
- fire: a detection with its box, no participants;
- fight: a suspicion, and its confirmation 2 s later (T1, T3);
- zone intrusion: a detection in the camera's zone, if it has one.

So every incident makes exactly one alarm, and the report can count them.
The same type comes back to a camera only after the repeat window, or it
would be attached to the last incident instead of making a new one.

Event ids are derived from the run id and the event's number, in UUID v4
form (V4): the check on the stand finds every event of the run from these
two values alone, without a list of ids passed around.
"""

import hashlib
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from app.domain.event import EventType
from app.domain.incident import IncidentType

SCHEMA_VERSION = "1.0"
MODEL_VERSION = "load-drill-1.0"
# BE's repeat window by default (REPEAT_WINDOW_SECONDS, BE-FR-19; a stand may
# set another), and some room for a late message: the same type on a camera
# sooner would be a repeat.
REPEAT_WINDOW = timedelta(seconds=60)
SAFETY = timedelta(seconds=5)
REPEAT_AFTER = 5.0  # a fall's repeat, seconds after it
CONFIRM_AFTER = 2.0  # a fight's confirmation, seconds after its suspicion
# ML detects a moment before it sends.
DETECTION_DELAY = timedelta(milliseconds=300)


@dataclass(frozen=True)
class DrillCamera:
    code: str
    # One of its active zones, for zone intrusions; None: it gets none.
    zone_id: str | None = None
    zone_version: int | None = None


@dataclass(frozen=True)
class Step:
    """One event: when it goes out, counted from the start of the run."""

    number: int
    at: float
    camera: DrillCamera
    event_type: EventType
    incident_type: IncidentType
    # Fights: links the suspicion and its confirmation.
    episode_id: str | None
    # Makes the incident's alarm: a detection (not its repeat) or a
    # confirmation.
    alarm: bool
    # The participant's track: one person per incident, kept by a repeat.
    track_id: int

    @property
    def topic(self) -> str:
        return f"videoanalytics/v1/cameras/{self.camera.code}/events"


def types_of(camera: DrillCamera) -> list[IncidentType]:
    types = [IncidentType.FALL, IncidentType.FIRE, IncidentType.FIGHT]
    if camera.zone_id is not None:
        types.append(IncidentType.ZONE_INTRUSION)
    return types


def shortest_every(
    cameras: list[DrillCamera], repeat_window: timedelta = REPEAT_WINDOW
) -> float:
    """The shortest interval at which no incident would become a repeat."""
    fewest = min(len(types_of(camera)) for camera in cameras)
    return math.ceil((repeat_window + SAFETY).total_seconds() / fewest)


def plan(
    cameras: list[DrillCamera],
    *,
    run_id: str,
    seconds: float,
    every: float,
    repeat_window: timedelta = REPEAT_WINDOW,
) -> list[Step]:
    """Every event of the run, in the order they go out."""
    if not cameras:
        raise ValueError("no cameras")
    if len({camera.code for camera in cameras}) != len(cameras):
        raise ValueError("a camera is named twice")
    shortest = shortest_every(cameras, repeat_window)
    if every < shortest:
        raise ValueError(
            f"every {every:g} s is too often: the same type would come back "
            f"within the repeat window (at least {shortest:g} s)"
        )
    if every <= REPEAT_AFTER:
        raise ValueError("every must be longer than the repeat delay")

    raw: list[tuple[float, int, DrillCamera, str, IncidentType, int]] = []
    for index, camera in enumerate(cameras):
        types = types_of(camera)
        # The cameras take turns, so the load is spread out.
        start = index * every / len(cameras)
        cycle = 0
        while start + cycle * every < seconds:
            at = start + cycle * every
            kind = types[cycle % len(types)]
            track = cycle
            if kind is IncidentType.FIGHT:
                raw.append((at, index, camera, "suspicion", kind, track))
                raw.append(
                    (at + CONFIRM_AFTER, index, camera, "confirmation", kind, track)
                )
            else:
                raw.append((at, index, camera, "detection", kind, track))
                if kind is IncidentType.FALL:
                    raw.append(
                        (at + REPEAT_AFTER, index, camera, "repeat", kind, track)
                    )
            cycle += 1
    raw.sort(key=lambda item: (item[0], item[1]))

    steps = []
    for number, (at, _, camera, stage, kind, track) in enumerate(raw):
        steps.append(
            Step(
                number=number,
                at=at,
                camera=camera,
                event_type=EventType.DETECTION
                if stage == "repeat"
                else EventType(stage),
                incident_type=kind,
                episode_id=(
                    f"{run_id}-{camera.code}-{track}"
                    if kind is IncidentType.FIGHT
                    else None
                ),
                alarm=stage in ("detection", "confirmation"),
                track_id=track,
            )
        )
    return steps


def event_id(run_id: str, number: int) -> uuid.UUID:
    """The id of a run's event: the same every time, in UUID v4 form."""
    digest = hashlib.sha256(f"load-drill:{run_id}:{number}".encode()).digest()
    return uuid.UUID(bytes=digest[:16], version=4)


def _utc(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def payload(step: Step, *, run_id: str, now: datetime) -> dict[str, Any]:
    """The event as ML sends it (SRS §7.2); now is the moment it goes out."""
    event: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_id": str(event_id(run_id, step.number)),
        "event_type": step.event_type.value,
        "camera_id": step.camera.code,
        "occurred_at": _utc(now - DETECTION_DELAY),
        "sent_at": _utc(now),
        "incident_type": step.incident_type.value,
        "run_id": run_id,
        "model_version": MODEL_VERSION,
        "confidence": 0.9,
    }
    if step.incident_type is IncidentType.FIRE:
        event["bbox"] = [0.2, 0.2, 0.4, 0.5]
    else:
        event["participants"] = [
            {"track_id": step.track_id, "confidence": 0.9, "bbox": [0.3, 0.2, 0.5, 0.9]}
        ]
    if step.incident_type is IncidentType.ZONE_INTRUSION:
        event["zone_id"] = step.camera.zone_id
        event["zone_version"] = step.camera.zone_version
    if step.episode_id is not None:
        event["episode_id"] = step.episode_id
    return event
