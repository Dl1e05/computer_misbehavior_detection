"""Who may do what: SRS §10, row by row. Default deny (§14.2).

A code constant on purpose: no setting can change it (row 27). Rows without
a permission: 1 (any logged-in user), 13 (the system only) and 24, 26, 27
(nobody, so no endpoint can exist for them).
"""

from enum import StrEnum

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import AuditEntry, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role


class Permission(StrEnum):
    CAMERAS_VIEW = "cameras.view"  # row 2
    ZONES_VIEW = "zones.view"  # row 3
    CAMERAS_MANAGE = "cameras.manage"  # row 4
    ZONES_MANAGE = "zones.manage"  # row 5
    INCIDENTS_VIEW = "incidents.view"  # row 6
    INCIDENT_TAKE = "incidents.take"  # row 7 (T5)
    INCIDENT_CONFIRM = "incidents.confirm"  # row 8 (T6)
    INCIDENT_REJECT = "incidents.reject"  # row 8 (T7)
    ESCALATIONS_VIEW = "escalations.view"  # row 9
    INCIDENT_CLOSE = "incidents.close"  # row 10 (T8)
    ARCHIVE_VIEW = "archive.view"  # row 11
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


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.OPERATOR: frozenset(
        {
            Permission.CAMERAS_VIEW,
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
            Permission.ZONES_VIEW,
            Permission.INCIDENTS_VIEW,
            Permission.ESCALATIONS_VIEW,
            Permission.INCIDENT_CLOSE,
            Permission.ARCHIVE_VIEW,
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
            Permission.ZONES_VIEW,
            Permission.CAMERAS_MANAGE,
            Permission.ZONES_MANAGE,
            Permission.FACE_DB_VIEW,
            Permission.FACE_DB_EDIT,
            Permission.FACE_DB_DELETE,
            Permission.CONSENTS_MANAGE,
            Permission.AUDIT_VIEW_OWN,
            Permission.HEALTH_VIEW_SYSTEM,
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


async def record_denied(
    sessions: async_sessionmaker[AsyncSession],
    user: User,
    permission: Permission,
    *,
    method: str,
    path: str,
    request_id: str | None,
) -> None:
    """Saves a denied attempt (BE-FR-72) in a transaction of its own.

    The request's session is rolled back with the 403, which would take the
    entry with it.
    """
    async with sessions() as session:
        session.add(
            AuditEntry(
                actor_id=user.id,
                actor_role=user.role,
                action="auth.denied",
                # The check runs before the endpoint, so the object is not
                # known yet: the path names it.
                object_type=AuditObjectType.USER,
                object_id=str(user.id),
                result=AuditResult.DENIED,
                reason="FORBIDDEN",
                access_context={
                    "permission": permission.value,
                    "method": method,
                    # The path only, never the query string: it may hold data.
                    "path": path,
                    "request_id": request_id,
                },
            )
        )
        await session.commit()
