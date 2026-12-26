from enum import StrEnum


class IncidentStatus(StrEnum):
    SUSPECTED = "SUSPECTED"
    NEW = "NEW"
    IN_PROGRESS = "IN_PROGRESS"
    CONFIRMED = "CONFIRMED"
    FALSE_ALARM = "FALSE_ALARM"
    NOT_CONFIRMED = "NOT_CONFIRMED"
    CLOSED = "CLOSED"


class IncidentType(StrEnum):
    ZONE_INTRUSION = "zone_intrusion"
    FALL = "fall"
    FIGHT = "fight"
    FIRE = "fire"
    # Proposed, not in the SRS (ML schema 1.1): someone other than the owner took
    # a thing. A signal to check, not proof of a theft.
    OBJECT_TAKEN = "object_taken"


class Severity(StrEnum):
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Role(StrEnum):
    OPERATOR = "OPERATOR"
    HEAD_OF_SECURITY = "HEAD_OF_SECURITY"
    ADMINISTRATOR = "ADMINISTRATOR"


class ClipState(StrEnum):
    PENDING = "pending"
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    NOT_REQUIRED = "not_required"
    # Its retention period ended: the file is gone, the record stays.
    DELETED = "deleted"


class ClipRecordState(StrEnum):
    """State of the clip file itself (ТЗ §12.4).

    Not the same as ClipState: that is the incident's summary and has
    not_required instead of error.
    """

    PENDING = "pending"
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    ERROR = "error"
    # Deleted by the deletion procedure (§13.10): no file any more, the
    # record kept so the archive and the audit still show what existed.
    DELETED = "deleted"


TERMINAL_STATUSES = frozenset(
    {IncidentStatus.FALSE_ALARM, IncidentStatus.NOT_CONFIRMED, IncidentStatus.CLOSED}
)


SEVERITY_BY_TYPE: dict[IncidentType, Severity] = {
    IncidentType.ZONE_INTRUSION: Severity.MEDIUM,
    IncidentType.FALL: Severity.HIGH,
    IncidentType.FIGHT: Severity.CRITICAL,
    IncidentType.FIRE: Severity.CRITICAL,
    IncidentType.OBJECT_TAKEN: Severity.MEDIUM,
}


def severity_for(incident_type: IncidentType) -> Severity:
    return SEVERITY_BY_TYPE[incident_type]


SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
}


class TimerKind(StrEnum):
    SUSPICION_TIMEOUT = "SUSPICION_TIMEOUT"
    ESCALATION = "ESCALATION"


class TimerState(StrEnum):
    PENDING = "PENDING"
    FIRED = "FIRED"
    CANCELLED = "CANCELLED"
