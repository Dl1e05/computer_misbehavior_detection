"""Who may do what: SRS §10, row by row. Default deny (§14.2).

A code constant on purpose: no setting can change it (row 27). Rows without
a permission: 1 (any logged-in user), 13 (the system only) and 24, 26, 27
(nobody, so no endpoint can exist for them).
"""

import uuid
from collections.abc import Mapping, Sequence
from enum import StrEnum

from app.db.models import AuditEntry
from app.domain.analytics import node_id_valid
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.incident import Role


class Permission(StrEnum):
    CAMERAS_VIEW = "cameras.view"  # row 2
    # No row (proposed): watching a camera live. The Operator watches
    # cameras (glossary); the Administrator checks each stream opens when
    # registering it (§18.3 D6). The media server asks the BE (D-05).
    CAMERAS_LIVE = "cameras.live"
    ZONES_VIEW = "zones.view"  # row 3
    CAMERAS_MANAGE = "cameras.manage"  # row 4
    ZONES_MANAGE = "zones.manage"  # row 5
    INCIDENTS_VIEW = "incidents.view"  # row 6
    INCIDENT_TAKE = "incidents.take"  # row 7 (T5)
    INCIDENT_CONFIRM = "incidents.confirm"  # row 8 (T6)
    INCIDENT_REJECT = "incidents.reject"  # row 8 (T7)
    ESCALATIONS_VIEW = "escalations.view"  # row 9
    # Row 9 too (proposed): marking one seen changes stored data, so it is
    # not implied by being allowed to read escalations.
    ESCALATIONS_ACKNOWLEDGE = "escalations.acknowledge"
    INCIDENT_CLOSE = "incidents.close"  # row 10 (T8)
    ARCHIVE_VIEW = "archive.view"  # row 11
    # No row (proposed, §8.6, §13.8): asking for a failed clip again.
    CLIP_RETRY = "archive.clip.retry"
    CANDIDATE_VIEW = "identification.candidate.view"  # row 12
    IDENTIFICATION_CONFIRM = "identification.confirm"  # row 14
    IDENTIFICATION_REJECT = "identification.reject"  # row 15
    IDENTIFICATION_HISTORY_VIEW = "identification.history.view"  # row 16
    FACE_DB_VIEW = "face_db.view"  # row 17
    FACE_DB_EDIT = "face_db.edit"  # row 18
    FACE_DB_DELETE = "face_db.delete"  # row 19
    CONSENTS_MANAGE = "consents.manage"  # row 20
    AUDIT_VIEW_OWN = "audit.view.own"  # row 21
    AUDIT_VIEW_INCIDENTS = "audit.view.incidents"  # row 22
    AUDIT_VIEW_IDENTIFICATION = "audit.view.identification"  # row 23
    HEALTH_VIEW_INCIDENTS = "health.view.incidents"  # row 25, HOS part
    HEALTH_VIEW_SYSTEM = "health.view.system"  # row 25, ADM part
    # No row (proposed): removing a retired ML node is system management,
    # like the cameras of row 4.
    ML_NODES_MANAGE = "ml_nodes.manage"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.OPERATOR: frozenset(
        {
            Permission.CAMERAS_VIEW,
            Permission.CAMERAS_LIVE,
            Permission.ZONES_VIEW,
            Permission.INCIDENTS_VIEW,
            Permission.INCIDENT_TAKE,
            # OQ-03 open: the SRS default lets only the Operator decide.
            Permission.INCIDENT_CONFIRM,
            Permission.INCIDENT_REJECT,
            Permission.ARCHIVE_VIEW,
            Permission.CANDIDATE_VIEW,
            Permission.AUDIT_VIEW_OWN,
        }
    ),
    Role.HEAD_OF_SECURITY: frozenset(
        {
            Permission.CAMERAS_VIEW,
            Permission.CAMERAS_LIVE,
            Permission.ZONES_VIEW,
            Permission.INCIDENTS_VIEW,
            Permission.ESCALATIONS_VIEW,
            Permission.ESCALATIONS_ACKNOWLEDGE,
            Permission.INCIDENT_CLOSE,
            Permission.ARCHIVE_VIEW,
            Permission.CLIP_RETRY,
            Permission.CANDIDATE_VIEW,
            Permission.IDENTIFICATION_CONFIRM,
            Permission.IDENTIFICATION_REJECT,
            Permission.IDENTIFICATION_HISTORY_VIEW,
            Permission.AUDIT_VIEW_OWN,
            Permission.AUDIT_VIEW_INCIDENTS,
            Permission.AUDIT_VIEW_IDENTIFICATION,
            Permission.HEALTH_VIEW_INCIDENTS,
        }
    ),
    # Never anything about incidents or identification (BE-FR-71).
    Role.ADMINISTRATOR: frozenset(
        {
            Permission.CAMERAS_VIEW,
            Permission.CAMERAS_LIVE,
            Permission.ZONES_VIEW,
            Permission.CAMERAS_MANAGE,
            Permission.ZONES_MANAGE,
            Permission.FACE_DB_VIEW,
            Permission.FACE_DB_EDIT,
            Permission.FACE_DB_DELETE,
            Permission.CONSENTS_MANAGE,
            Permission.AUDIT_VIEW_OWN,
            Permission.HEALTH_VIEW_SYSTEM,
            Permission.ML_NODES_MANAGE,
        }
    ),
}


def has_permission(role: Role, permission: Permission) -> bool:
    # .get: a role missing from the table has no permissions at all.
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def permissions_of(role: Role) -> list[Permission]:
    """The role's permissions for the UI to show or hide buttons (§8.2).

    Never trusted as a check: every request is checked again. Sorted, as a
    set has no fixed order and the answer would change between calls.
    """
    return sorted(ROLE_PERMISSIONS.get(role, frozenset()))


def permission_names(permissions: Sequence[Permission]) -> str:
    """How a check's permissions are written in logs and audit entries."""
    return ",".join(p.value for p in permissions)


# Path parameters naming the object of a request, most specific first: a
# participant of an incident is filed under the participant.
_OBJECT_PARAMETERS = (
    ("participant_id", AuditObjectType.PARTICIPANT),
    ("identification_id", AuditObjectType.IDENTIFICATION),
    ("person_id", AuditObjectType.PERSON),
    ("consent_id", AuditObjectType.CONSENT),
    ("incident_id", AuditObjectType.INCIDENT),
    ("zone_id", AuditObjectType.ZONE),
    ("camera_id", AuditObjectType.CAMERA),
    ("node_id", AuditObjectType.ML_NODE),
)

# A path is untrusted input; this much is enough to recognise it.
_MAX_PATH = 512


def denied_entry(
    *,
    actor_id: uuid.UUID,
    actor_role: Role,
    permissions: Sequence[Permission],
    method: str,
    path: str,
    path_params: Mapping[str, str],
    request_id: str | None,
) -> AuditEntry:
    """A denied attempt (BE-FR-72), filed under the object it was aimed at.

    "All entries for incident X" (BE-FR-76) then shows the attempt, e.g. an
    Administrator asking for a participant (T-AC-01).
    """
    object_type = AuditObjectType.USER
    object_id: str | None = str(actor_id)
    for name, kind in _OBJECT_PARAMETERS:
        if name in path_params:
            object_type, object_id = kind, _object_id(kind, path_params[name])
            break
    return AuditEntry(
        actor_id=actor_id,
        actor_role=actor_role,
        action="auth.denied",
        object_type=object_type,
        object_id=object_id,
        result=AuditResult.DENIED,
        reason="FORBIDDEN",
        access_context=audit_context(
            request_id,
            # Any of these would have been enough; one, for most routes.
            permission=permission_names(permissions),
            method=method,
            # The path only, never the query string: it may hold data.
            path=_storable(path),
        ),
    )


def _object_id(kind: AuditObjectType, value: str) -> str | None:
    # Ids in a path are untrusted: only a well-formed one is kept. An ML
    # node's id is ML's own name; every other object has a UUID.
    if kind is AuditObjectType.ML_NODE:
        return value if node_id_valid(value) else None
    return _canonical_uuid(value)


def _canonical_uuid(value: str) -> str | None:
    # Ids in a path are untrusted: only a real UUID is kept, in one form.
    try:
        return str(uuid.UUID(value))
    except ValueError:
        return None


def _storable(text: str) -> str:
    # Postgres cannot store U+0000 (e.g. %00 in a URL); the entry must not
    # fail to save because of the path it records.
    return text.replace("\x00", "")[:_MAX_PATH]
