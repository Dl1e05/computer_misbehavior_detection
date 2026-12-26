"""add object taken incident type

ML schema 1.1: someone other than the owner took a thing (object_taken). A
signal to check, so its severity is MEDIUM. Written by hand: autogenerate
does not compare CHECK bodies.

Revision ID: c4e7a91d3b60
Revises: a2d0051bb837
Create Date: 2026-12-26 00:40:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c4e7a91d3b60"
down_revision: str | Sequence[str] | None = "a2d0051bb837"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TYPES = "ck_incidents_incidenttype"
_SEVERITY = "ck_incidents_severity_matches_type"
_OLD_TYPES = "'zone_intrusion', 'fall', 'fight', 'fire'"
_OLD_PAIRS = (
    "('zone_intrusion', 'MEDIUM'), ('fall', 'HIGH'), "
    "('fight', 'CRITICAL'), ('fire', 'CRITICAL')"
)


def _replace(types: str, pairs: str) -> None:
    # op.f: the names are final, not to be run through the naming convention.
    op.drop_constraint(op.f(_TYPES), "incidents", type_="check")
    op.drop_constraint(op.f(_SEVERITY), "incidents", type_="check")
    op.create_check_constraint(op.f(_TYPES), "incidents", f"incident_type IN ({types})")
    op.create_check_constraint(
        op.f(_SEVERITY), "incidents", f"(incident_type, severity) IN ({pairs})"
    )


def upgrade() -> None:
    """Upgrade schema."""
    _replace(
        f"{_OLD_TYPES}, 'object_taken'", f"{_OLD_PAIRS}, ('object_taken', 'MEDIUM')"
    )


def downgrade() -> None:
    """Downgrade schema."""
    # Fails if a taken thing was recorded already: the incident is history,
    # which a downgrade must not lose or rewrite.
    _replace(_OLD_TYPES, _OLD_PAIRS)
