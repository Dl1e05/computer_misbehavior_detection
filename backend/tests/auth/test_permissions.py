"""The role matrix of SRS §10, written out again here on purpose."""

import pytest

from app.auth.permissions import (
    ROLE_PERMISSIONS,
    Permission,
    has_permission,
    permissions_of,
)
from app.domain.incident import IncidentStatus, Role
from app.domain.state_machine import ROLE_ACTOR, TRANSITIONS

P = Permission
OP, HOS, ADM = Role.OPERATOR, Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR

# permission: (OP, HOS, ADM), copied from the SRS table row by row.
MATRIX: dict[Permission, tuple[bool, bool, bool]] = {
    P.CAMERAS_VIEW: (True, True, True),  # row 2
    P.CAMERAS_LIVE: (True, True, True),  # no row (proposed), §18.3 D6
    P.ZONES_VIEW: (True, True, True),  # row 3
    P.CAMERAS_MANAGE: (False, False, True),  # row 4
    P.ZONES_MANAGE: (False, False, True),  # row 5
    P.INCIDENTS_VIEW: (True, True, False),  # row 6
    P.INCIDENT_TAKE: (True, False, False),  # row 7
    P.INCIDENT_CONFIRM: (True, False, False),  # row 8 (OQ-03 default)
    P.INCIDENT_REJECT: (True, False, False),  # row 8 (OQ-03 default)
    P.ESCALATIONS_VIEW: (False, True, False),  # row 9
    P.ESCALATIONS_ACKNOWLEDGE: (False, True, False),  # row 9 (proposed)
    P.INCIDENT_CLOSE: (False, True, False),  # row 10
    P.ARCHIVE_VIEW: (True, True, False),  # row 11
    P.CLIP_RETRY: (False, True, False),  # §8.6 (proposed)
    P.CANDIDATE_VIEW: (True, True, False),  # row 12
    P.IDENTIFICATION_CONFIRM: (False, True, False),  # row 14
    P.IDENTIFICATION_REJECT: (False, True, False),  # row 15
    P.IDENTIFICATION_HISTORY_VIEW: (False, True, False),  # row 16
    P.FACE_DB_VIEW: (False, False, True),  # row 17
    P.FACE_DB_EDIT: (False, False, True),  # row 18
    P.FACE_DB_DELETE: (False, False, True),  # row 19
    P.CONSENTS_MANAGE: (False, False, True),  # row 20
    P.AUDIT_VIEW_OWN: (True, True, True),  # row 21
    P.AUDIT_VIEW_INCIDENTS: (False, True, False),  # row 22
    P.AUDIT_VIEW_IDENTIFICATION: (False, True, False),  # row 23
    P.HEALTH_VIEW_INCIDENTS: (False, True, False),  # row 25
    P.HEALTH_VIEW_SYSTEM: (False, False, True),  # row 25
    P.ML_NODES_MANAGE: (False, False, True),  # no row (proposed), like row 4
}


def test_matrix_covers_every_permission() -> None:
    assert set(MATRIX) == set(Permission)


@pytest.mark.parametrize("permission", list(Permission))
@pytest.mark.parametrize("role", [OP, HOS, ADM])
def test_role_has_exactly_the_srs_permissions(
    role: Role, permission: Permission
) -> None:
    expected = MATRIX[permission][[OP, HOS, ADM].index(role)]
    assert has_permission(role, permission) is expected


def test_every_role_is_in_the_table() -> None:
    # A role missing from the table would silently have no rights at all.
    assert set(ROLE_PERMISSIONS) == set(Role)


# Hard rules no change to the table may break (§13.1, row 27).

IDENTIFICATION = {
    P.CANDIDATE_VIEW,
    P.IDENTIFICATION_CONFIRM,
    P.IDENTIFICATION_REJECT,
    P.IDENTIFICATION_HISTORY_VIEW,
    P.AUDIT_VIEW_IDENTIFICATION,
}


@pytest.mark.acceptance("T-AC-01")
def test_administrator_never_sees_identification_data() -> None:
    # BE-FR-71, T-AC-01.
    assert not ROLE_PERMISSIONS[ADM] & IDENTIFICATION


def test_administrator_never_sees_incidents() -> None:
    assert not has_permission(ADM, P.INCIDENTS_VIEW)


def test_only_head_of_security_confirms_an_identification() -> None:
    # BE-FR-44: never the Operator.
    allowed = {role for role in Role if has_permission(role, P.IDENTIFICATION_CONFIRM)}
    assert allowed == {HOS}


def test_unknown_role_has_no_permissions() -> None:
    # Default deny: has_permission must not fail open for a role it does not
    # know (e.g. a value added to Role but not to the table).
    assert not has_permission("JANITOR", P.CAMERAS_VIEW)  # type: ignore[arg-type]


# The state machine and the table must agree on T5..T8.

ACTION_TRANSITION = {
    P.INCIDENT_TAKE: (IncidentStatus.NEW, IncidentStatus.IN_PROGRESS),  # T5
    P.INCIDENT_CONFIRM: (IncidentStatus.IN_PROGRESS, IncidentStatus.CONFIRMED),  # T6
    P.INCIDENT_REJECT: (IncidentStatus.IN_PROGRESS, IncidentStatus.FALSE_ALARM),  # T7
    P.INCIDENT_CLOSE: (IncidentStatus.CONFIRMED, IncidentStatus.CLOSED),  # T8
}


@pytest.mark.parametrize("permission", list(ACTION_TRANSITION))
def test_permission_matches_the_transition_actor(permission: Permission) -> None:
    # Otherwise an endpoint could let a role in that the state machine then
    # refuses, or the other way round.
    actor = TRANSITIONS[ACTION_TRANSITION[permission]].actor
    by_state_machine = {role for role, a in ROLE_ACTOR.items() if a == actor}
    by_table = {role for role in Role if has_permission(role, permission)}
    assert by_table == by_state_machine


@pytest.mark.parametrize("role", list(Role))
def test_permissions_of_lists_the_table_sorted(role: Role) -> None:
    listed = permissions_of(role)
    assert set(listed) == ROLE_PERMISSIONS[role]
    assert listed == sorted(listed)


def test_permissions_of_an_unknown_role_is_empty() -> None:
    assert permissions_of("JANITOR") == []  # type: ignore[arg-type]
