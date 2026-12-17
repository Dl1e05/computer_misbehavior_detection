"""The media server client against canned answers (no Docker).

The answers are the ones MediaMTX 1.22 gives (see app.archive.media);
test_media_server.py checks them against the real one.
"""

import base64
import io
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone

import httpx
import pytest

from app.archive.media import (
    TOLERANCE,
    ClipTooLarge,
    MediaServer,
    MediaServerError,
    NoRecording,
    Span,
    covers,
)

START = datetime(2026, 12, 15, 9, 0, 0, 250000, tzinfo=UTC)
END = START + timedelta(seconds=10)
Handler = Callable[[httpx.Request], httpx.Response]


def server(handler: Handler) -> MediaServer:
    return MediaServer(
        playback_url="http://media:9996",
        api_url="http://media:9997",
        user="backend",
        password="secret-password",
        transport=httpx.MockTransport(handler),
    )


def error(status: int, text: str) -> httpx.Response:
    return httpx.Response(status, json={"status": "error", "error": text})


# What is recorded


async def test_recorded_spans_are_read() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json=[
                {"start": "2026-12-15T09:00:00.25Z", "duration": 4.5, "url": "x"},
                {"start": "2026-12-15T09:00:06Z", "duration": 4, "url": "y"},
            ],
        )

    spans = await server(handler).recorded("cam-01", START, END)

    assert spans == [
        Span(START, timedelta(seconds=4.5)),
        Span(datetime(2026, 12, 15, 9, 0, 6, tzinfo=UTC), timedelta(seconds=4)),
    ]
    [request] = seen
    assert request.url.path == "/list"
    assert dict(request.url.params) == {
        "path": "cam-01",
        "start": "2026-12-15T09:00:00.250000Z",
        "end": "2026-12-15T09:00:10.250000Z",
    }
    expected = base64.b64encode(b"backend:secret-password").decode()
    assert request.headers["authorization"] == f"Basic {expected}"


async def test_times_are_sent_in_utc() -> None:
    # A local-time moment is the same instant, written in UTC.
    local = START.astimezone(timezone(timedelta(hours=5)))
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params["start"])
        return httpx.Response(200, json=[])

    await server(handler).recorded("cam-01", local, END)

    assert seen == ["2026-12-15T09:00:00.250000Z"]


@pytest.mark.parametrize(
    "response",
    [
        error(404, "no recording segments found"),
        # A camera that never streamed.
        error(400, "lstat /recordings/cam-09: no such file or directory"),
    ],
)
async def test_nothing_recorded_is_an_empty_list(response: httpx.Response) -> None:
    assert await server(lambda _: response).recorded("cam-01", START, END) == []


@pytest.mark.parametrize(
    "response",
    [
        error(400, 'invalid start: parsing time "bad"'),
        httpx.Response(401, text="secret-password was wrong"),
        httpx.Response(500),
        httpx.Response(200, json=[{"start": "not a time", "duration": 1}]),
        httpx.Response(200, json=[{"duration": 1}]),
        httpx.Response(200, json={"not": "a list"}),
    ],
)
async def test_other_answers_are_errors(response: httpx.Response) -> None:
    with pytest.raises(MediaServerError) as raised:
        await server(lambda _: response).recorded("cam-01", START, END)

    assert not isinstance(raised.value, NoRecording)
    # Never the body: it may echo what was sent.
    assert "secret" not in str(raised.value)


async def test_an_unreachable_server_is_an_error_without_its_address() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("cannot connect to media:9996", request=request)

    with pytest.raises(MediaServerError) as raised:
        await server(handler).recorded("cam-01", START, END)

    assert "media" not in str(raised.value)


# The clip


async def test_clip_is_written_into_the_file() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"\x00\x00\x00\x18ftypisom" + b"x" * 100)

    into = io.BytesIO()

    size = await server(handler).download("cam-01", START, END, into, max_bytes=1000)

    assert size == 112
    assert into.getvalue()[4:8] == b"ftyp"
    [request] = seen
    assert request.url.path == "/get"
    assert dict(request.url.params) == {
        "path": "cam-01",
        "start": "2026-12-15T09:00:00.250000Z",
        "duration": "10.000",
        "format": "mp4",
    }


@pytest.mark.parametrize(
    "response",
    [
        error(404, "no recording segments found"),
        error(400, "lstat /recordings/cam-09: no such file or directory"),
    ],
)
async def test_no_recording_for_the_clip(response: httpx.Response) -> None:
    with pytest.raises(NoRecording):
        await server(lambda _: response).download(
            "cam-01", START, END, io.BytesIO(), max_bytes=1000
        )


async def test_a_clip_too_large_is_its_own_error() -> None:
    # Not worth asking again: the same window gives the same size.
    with pytest.raises(ClipTooLarge):
        await server(lambda _: httpx.Response(200, content=b"x" * 1001)).download(
            "cam-01", START, END, io.BytesIO(), max_bytes=1000
        )


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"x" * 1001),
        httpx.Response(200, content=b""),
        httpx.Response(401),
        error(400, 'invalid start: parsing time "bad"'),
    ],
)
async def test_bad_clips_are_errors(response: httpx.Response) -> None:
    with pytest.raises(MediaServerError) as raised:
        await server(lambda _: response).download(
            "cam-01", START, END, io.BytesIO(), max_bytes=1000
        )

    assert not isinstance(raised.value, NoRecording)


async def test_a_broken_download_is_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(MediaServerError):
        await server(handler).download(
            "cam-01", START, END, io.BytesIO(), max_bytes=1000
        )


# Is it there


@pytest.mark.parametrize(
    ("response", "reachable"),
    [
        (httpx.Response(200, json={"version": "v1.22.1"}), True),
        (httpx.Response(401), False),
        (httpx.Response(500), False),
    ],
)
async def test_reachable(response: httpx.Response, reachable: bool) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.url.host}:{request.url.port}{request.url.path}")
        return response

    assert await server(handler).reachable() is reachable
    # The control API, not playback.
    assert seen == ["media:9997/v3/info"]


async def test_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    assert await server(handler).reachable() is False


# Is the window covered


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        ([Span(START, END - START)], True),
        # Segments start on key frames: a little off still counts.
        ([Span(START + TOLERANCE, END - START - 2 * TOLERANCE)], True),
        ([Span(START - timedelta(seconds=5), timedelta(seconds=30))], True),
        # Not fully recorded yet.
        ([Span(START, timedelta(seconds=3))], False),
        ([Span(START + 2 * TOLERANCE, END - START)], False),
        # A gap: the camera dropped out in between.
        (
            [
                Span(START, timedelta(seconds=4)),
                Span(START + timedelta(seconds=6), timedelta(seconds=4)),
            ],
            False,
        ),
        ([], False),
    ],
)
def test_covers(spans: list[Span], expected: bool) -> None:
    assert covers(spans, START, END) is expected
