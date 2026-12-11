"""What the database can store, shared by every MQTT message model.

A value past these limits fails to save. For an event, that rolls back the
transaction, so the message is never acknowledged and comes back forever;
for a heartbeat, every heartbeat would be dropped. So the models refuse
(or cap) such values while parsing.
"""

from datetime import UTC, datetime

# Postgres integer and bigint.
INT32_MAX = 2**31 - 1
INT64_MAX = 2**63 - 1

# The database driver saves exactly these times as -infinity and infinity,
# which come back without a timezone and cannot be compared with other times.
# Only UTC times are accepted, so other offsets cannot overflow near them.
MIN_TIME = datetime.min.replace(tzinfo=UTC)
MAX_TIME = datetime.max.replace(tzinfo=UTC)


def without_nul[T](value: T) -> T:
    """Refuses text with U+0000: Postgres text and jsonb cannot store it."""
    if isinstance(value, str) and "\x00" in value:
        raise ValueError("text must not contain U+0000")
    return value


def storable_time(value: datetime) -> bool:
    """A UTC time the database saves and gives back as it is."""
    return MIN_TIME < value < MAX_TIME
