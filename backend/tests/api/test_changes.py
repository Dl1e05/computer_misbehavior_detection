"""Shared handling of refused admin changes (api/changes.py)."""

import logging
import uuid
from typing import Any

import pytest

from app.api.changes import refuse
from app.domain.audit import AuditObjectType
from app.domain.incident import Role
from app.services.changes import Actor, ChangeFailed


class BrokenSession:
    """A session whose rollback fails: the refusal's entry cannot be saved."""

    async def rollback(self) -> None:
        raise ConnectionResetError

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"not expected: {name}")


async def test_a_lost_refusal_is_logged_with_its_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # If the audit entry is lost, the log line is all that is left: it must
    # say which camera was refused, also before the camera exists.
    actor = Actor(id=uuid.uuid4(), role=Role.ADMINISTRATOR, request_id="req-1")
    failure = ChangeFailed(409, "CODE_TAKEN", "A camera with this code exists.")

    error = await refuse(
        BrokenSession(),  # type: ignore[arg-type]
        failure,
        action="camera.create",
        object_type=AuditObjectType.CAMERA,
        object_id=None,
        actor=actor,
        code="cam-lobby",
    )

    assert (error.status, error.code) == (409, "CODE_TAKEN")
    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "code=cam-lobby" in record.getMessage()
    assert "reason=CODE_TAKEN" in record.getMessage()
