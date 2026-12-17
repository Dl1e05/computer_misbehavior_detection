"""What the API process opens at startup it closes at shutdown."""

import pytest

from app.archive.storage import ClipStorage
from app.config import Settings
from app.main import create_app


@pytest.mark.usefixtures("migrated_db")
async def test_the_clip_storage_is_closed_at_shutdown(
    monkeypatch: pytest.MonkeyPatch, migrated_db: Settings
) -> None:
    closed: list[ClipStorage] = []
    monkeypatch.setattr(ClipStorage, "close", lambda self: closed.append(self))
    app = create_app()

    async with app.router.lifespan_context(app):
        storage = app.state.clip_storage
        assert closed == []

    assert closed == [storage]
