"""The background workers, as the health check sees them (SRS §18.6).

The API process does not talk to the broker or fire timers itself: the
workers do, and each one reports its own state for the health endpoint.
"""

from enum import StrEnum


class WorkerName(StrEnum):
    # Receives ML events and heartbeats over MQTT (app.workers.events).
    EVENTS = "events"
    # Fires due timers, marks silent ML nodes lost, runs the identification
    # searches (app.workers.timers).
    TIMERS = "timers"
    # Copies clips from the media server into the clip storage
    # (app.workers.archive).
    ARCHIVE = "archive"
