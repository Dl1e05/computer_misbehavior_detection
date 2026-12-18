"""The media server client against the real MediaMTX, configured as in dev
(media/mediamtx.yml): recording, playback and its login."""

import asyncio
import io
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from tests.archive.conftest import TEST_STREAM
from tests.conftest import MakeCamera

from app.archive.media import MediaServer, MediaServerError, NoRecording, covers
from app.domain.camera import CameraSourceType
from app.domain.media_paths import needs_change, path_config
from app.services.media_sync import sync_camera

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

    size = await media.download(TEST_STREAM, start, end, into, max_bytes=50_000_000)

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

    spans = await media.recorded(TEST_STREAM, start, end)

    assert spans != []
    assert covers(spans, start, end) is False


async def test_nothing_recorded_long_ago(media: MediaServer) -> None:
    start = datetime.now(UTC) - timedelta(days=1)
    end = start + timedelta(seconds=10)

    assert await media.recorded(TEST_STREAM, start, end) == []
    with pytest.raises(NoRecording):
        await media.download(TEST_STREAM, start, end, io.BytesIO(), max_bytes=1000)


async def test_a_camera_that_never_streamed_has_no_recording(
    media: MediaServer,
) -> None:
    end = datetime.now(UTC)
    start = end - timedelta(seconds=5)

    assert await media.recorded("cam-never", start, end) == []
    with pytest.raises(NoRecording):
        await media.download("cam-never", start, end, io.BytesIO(), max_bytes=1000)


# Camera paths through the control API


async def test_a_camera_path_is_added_replaced_and_removed(media: MediaServer) -> None:
    name = "cam-sync-test"
    first = path_config(CameraSourceType.RTSP, "rtsp://10.255.255.1/a")
    second = path_config(CameraSourceType.FILE, "demo/fight.mp4")
    try:
        await media.add_path(name, first)
        added = await media.path_config(name)
        await media.replace_path(name, second)
        replaced = await media.path_config(name)
        listed = await media.path_configs()
    finally:
        await media.delete_path(name)

    assert added is not None and not needs_change(added, first)
    # Recorded like every path (pathDefaults), with nothing of the old one.
    assert replaced is not None and not needs_change(replaced, second)
    assert replaced["record"] is True
    assert name in listed and "all_others" in listed
    assert await media.path_config(name) is None


async def test_adding_a_path_twice_is_an_error(media: MediaServer) -> None:
    name = "cam-twice-test"
    config = path_config(CameraSourceType.RTSP, "rtsp://10.255.255.1/a")
    try:
        await media.add_path(name, config)
        with pytest.raises(MediaServerError, match="400"):
            await media.add_path(name, config)
    finally:
        await media.delete_path(name)
    # Gone already: still fine.
    await media.delete_path(name)


async def test_a_synced_camera_pulling_the_test_stream_is_recorded(
    db_session: AsyncSession, make_camera: MakeCamera, media: MediaServer
) -> None:
    # As the README sets up dev: a camera whose source is the test stream.
    camera = await make_camera("cam-pull-test")
    camera.source_ref = f"rtsp://localhost:8554/{TEST_STREAM}"
    await db_session.flush()
    try:
        assert (await sync_camera(db_session, media, camera.id)).added == 1
        async with asyncio.timeout(30):
            while True:
                end = datetime.now(UTC) - timedelta(seconds=1)
                start = end - timedelta(seconds=2)
                if covers(await media.recorded(camera.code, start, end), start, end):
                    break
                await asyncio.sleep(0.5)
    finally:
        await media.delete_path(camera.code)
