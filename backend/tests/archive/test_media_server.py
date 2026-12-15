"""The media server client against the real MediaMTX, configured as in dev
(media/mediamtx.yml): recording, playback and its login."""

import io
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest

from app.archive.media import MediaServer, NoRecording, covers

WaitForRecording = Callable[[float], Awaitable[datetime]]


async def test_reachable_with_our_login_only(
    media: MediaServer, media_with_password: Callable[[str], MediaServer]
) -> None:
    assert await media.reachable() is True
    assert await media_with_password("wrong-password").reachable() is False


async def test_a_recorded_window_is_cut_as_one_mp4(
    media: MediaServer, wait_for_recording: WaitForRecording
) -> None:
    end = await wait_for_recording(3)
    start = end - timedelta(seconds=3)
    into = io.BytesIO()

    size = await media.download("cam-01", start, end, into, max_bytes=50_000_000)

    assert size == len(into.getvalue()) > 0
    # An MP4 starts with its ftyp box.
    assert into.getvalue()[4:8] == b"ftyp"


async def test_a_window_not_over_yet_is_not_covered(
    media: MediaServer, wait_for_recording: WaitForRecording
) -> None:
    # The playback API would cut it short (200, shorter clip): covers() is
    # what tells the worker to wait.
    await wait_for_recording(1)
    start = datetime.now(UTC) - timedelta(seconds=1)
    end = start + timedelta(seconds=30)

    spans = await media.recorded("cam-01", start, end)

    assert spans != []
    assert covers(spans, start, end) is False


async def test_nothing_recorded_long_ago(media: MediaServer) -> None:
    start = datetime.now(UTC) - timedelta(days=1)
    end = start + timedelta(seconds=10)

    assert await media.recorded("cam-01", start, end) == []
    with pytest.raises(NoRecording):
        await media.download("cam-01", start, end, io.BytesIO(), max_bytes=1000)


async def test_a_camera_that_never_streamed_has_no_recording(
    media: MediaServer,
) -> None:
    end = datetime.now(UTC)
    start = end - timedelta(seconds=5)

    assert await media.recorded("cam-never", start, end) == []
    with pytest.raises(NoRecording):
        await media.download("cam-never", start, end, io.BytesIO(), max_bytes=1000)
