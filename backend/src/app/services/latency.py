"""Alarm latency and API timings, for the acceptance runs (SRS §16).

- BE-NFR-03 / T-NFR-02: from BE receiving the event that made an incident an
  alarm (Incident.alarm_received_at) to the realtime message being sent to
  a screen (Notification.delivered_at of its incident.created message).
  p50 and p95 over at least 30 alarms, p95 at most 3 s.
- BE-NFR-04: the time of the feed and card requests, read from the request
  lines the API logs (app.api.request_id); p95 at most 500 ms.

Percentiles are nearest-rank: a value that was really measured, and never
below the share asked for (with 30 values, p95 is the 29th smallest).

Both times of an alarm come from BE's own clock (the events worker and the
API run on one host), so ML's clock does not count here (§6.6).
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Incident, Notification
from app.domain.incident import IncidentType, Role
from app.domain.notification import NotificationKind

# Targets (proposed in the SRS: the ТЗ says "a few seconds").
ALARM_P95_TARGET = timedelta(seconds=3)
MIN_ALARMS = 30
API_P95_TARGET_MS = 500.0


def percentile(values: Sequence[float], share: float) -> float:
    """Nearest-rank percentile, share in (0, 100]."""
    if not values:
        raise ValueError("no values")
    if not 0 < share <= 100:
        raise ValueError(f"share out of range: {share}")
    ordered = sorted(values)
    return ordered[math.ceil(share / 100 * len(ordered)) - 1]


@dataclass(frozen=True)
class AlarmLatencies:
    # Seconds from receipt to send, of every alarm that was sent.
    seconds: list[float]
    # Alarms received in the window, by type (a mixed run, T-NFR-02).
    by_type: Counter[IncidentType]
    # Received, but never sent to a screen of that role: none was connected.
    not_sent: int

    @property
    def received(self) -> int:
        return sum(self.by_type.values())

    def problems(self) -> list[str]:
        """Why the run does not meet BE-NFR-03; empty when it does."""
        found = []
        if self.received < MIN_ALARMS:
            found.append(f"only {self.received} alarms, at least {MIN_ALARMS} needed")
        if self.not_sent:
            found.append(f"{self.not_sent} alarms were not sent to a screen")
        if self.seconds and percentile(self.seconds, 95) > (
            ALARM_P95_TARGET.total_seconds()
        ):
            found.append("p95 above the target")
        return found


async def alarm_latencies(
    session: AsyncSession,
    *,
    since: datetime,
    until: datetime,
    role: Role = Role.OPERATOR,
) -> AlarmLatencies:
    """The alarms BE received in [since, until) and when each was sent."""
    rows = await session.execute(
        select(
            Incident.incident_type,
            Incident.alarm_received_at,
            Notification.delivered_at,
        )
        .join(
            Notification,
            (Notification.incident_id == Incident.id)
            # The incident.created message: the only one of this kind.
            & (Notification.kind == NotificationKind.ALARM)
            & (Notification.target_role == role),
        )
        .where(
            Incident.alarm_received_at >= since,
            Incident.alarm_received_at < until,
        )
    )
    seconds = []
    by_type: Counter[IncidentType] = Counter()
    not_sent = 0
    for incident_type, received_at, delivered_at in rows:
        by_type[incident_type] += 1
        # received_at is never None here (the WHERE); mypy cannot tell.
        if delivered_at is None or received_at is None:
            not_sent += 1
        else:
            seconds.append((delivered_at - received_at).total_seconds())
    return AlarmLatencies(seconds=seconds, by_type=by_type, not_sent=not_sent)


# The two requests of BE-NFR-04, as the request log names them.
FEED = "GET /api/v1/incidents"
CARD = "GET /api/v1/incidents/{id}"
WATCHED = {FEED: "feed", CARD: "card"}

# "... app.api.request_id: GET /api/v1/incidents 200 12ms request=..."
_REQUEST_LINE = re.compile(
    r"app\.api\.request_id: (?P<method>[A-Z]+) (?P<path>/\S*) "
    r"(?P<status>\d{3}) (?P<ms>\d+)ms request="
)
_UUID = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


@dataclass
class ApiTimings:
    # Milliseconds of the answered (2xx) requests, by route.
    ms: dict[str, list[float]] = field(default_factory=dict)
    # Feed and card requests that were refused or failed: not timed, since
    # a quick 401 would make the feed look faster than it is.
    not_ok: Counter[str] = field(default_factory=Counter)

    def problems(self) -> list[str]:
        found = []
        for route, name in WATCHED.items():
            values = self.ms.get(route, [])
            if not values:
                found.append(f"no {name} requests in the log")
            elif percentile(values, 95) > API_P95_TARGET_MS:
                found.append(f"{name} p95 above the target")
        return found


def api_timings(lines: Iterable[str]) -> ApiTimings:
    """The feed and card timings in these log lines; other lines are skipped."""
    timings = ApiTimings()
    for line in lines:
        found = _REQUEST_LINE.search(line)
        if found is None:
            continue
        route = f"{found['method']} {_UUID.sub('{id}', found['path'])}"
        if route not in WATCHED:
            continue
        if found["status"].startswith("2"):
            timings.ms.setdefault(route, []).append(float(found["ms"]))
        else:
            timings.not_ok[route] += 1
    return timings
