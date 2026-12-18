"""The media server, as the backend uses it (SRS §13.2, §13.4, D-05).

MediaMTX (OQ-18) records every camera path into a ring buffer; the path is
the camera code. Its playback API lists what is recorded and cuts a time
window out as one MP4. Its control API says whether it runs, and holds the
cameras' paths (services.media_sync).

What the playback API does (checked against MediaMTX 1.22):
- GET /list?path=&start=&end= gives the recorded spans, cut to the window.
- GET /get?path=&start=&duration=&format=mp4 gives the MP4 of whatever is
  recorded in the window, so a window that has not fully passed yet gives a
  shorter clip with 200. covers() is checked first for that reason.
- Nothing recorded in the window: 404. A camera that never streamed (every
  path is recorded, media/mediamtx.yml): 400 "...: no such file or
  directory". A bad parameter is a 400 too, so the text tells them apart.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from app.config import Settings

# A recording may start or end this much off the window and still count:
# segments start on key frames, and MediaMTX rounds the cut.
TOLERANCE = timedelta(milliseconds=500)
# An answer slower than this means the media server is not usable now.
TIMEOUT = httpx.Timeout(10.0, connect=3.0)
# Path configurations asked for per page of the control API's list.
PATHS_PER_PAGE = 100


class Sink(Protocol):
    """Where a clip is written: a file, or anything that takes bytes."""

    def write(self, data: bytes, /) -> object: ...


class MediaServerError(Exception):
    """The media server could not be asked: down, wrong login, odd answer."""


class NoRecording(MediaServerError):
    """Nothing is recorded in the window (yet, or any more)."""


class ClipTooLarge(MediaServerError):
    """The clip is larger than allowed: asking again gives the same."""


@dataclass(frozen=True)
class Span:
    """A stretch of recording without a gap."""

    start: datetime
    duration: timedelta

    @property
    def end(self) -> datetime:
        return self.start + self.duration


def covers(spans: Sequence[Span], start: datetime, end: datetime) -> bool:
    """Whether one gapless span holds the whole window [start, end]."""
    return any(
        span.start <= start + TOLERANCE and span.end >= end - TOLERANCE
        for span in spans
    )


class MediaServer:
    def __init__(
        self,
        *,
        playback_url: str,
        api_url: str,
        user: str,
        password: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        auth = httpx.BasicAuth(user, password)
        self._playback = httpx.AsyncClient(
            base_url=playback_url, auth=auth, timeout=TIMEOUT, transport=transport
        )
        self._api = httpx.AsyncClient(
            base_url=api_url, auth=auth, timeout=TIMEOUT, transport=transport
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "MediaServer":
        host = settings.media_server_host
        return cls(
            playback_url=f"http://{host}:{settings.media_playback_port}",
            api_url=f"http://{host}:{settings.media_api_port}",
            user=settings.media_server_user,
            password=settings.media_server_password.get_secret_value(),
        )

    async def aclose(self) -> None:
        await self._playback.aclose()
        await self._api.aclose()

    async def recorded(self, path: str, start: datetime, end: datetime) -> list[Span]:
        """The recorded spans of the window, cut to it; [] if none."""
        response = await self._ask(
            self._playback,
            "/list",
            {"path": path, "start": _time(start), "end": _time(end)},
        )
        if _no_recording(response):
            return []
        _check(response)
        try:
            return [
                Span(
                    start=datetime.fromisoformat(item["start"]),
                    duration=timedelta(seconds=float(item["duration"])),
                )
                for item in response.json()
            ]
        except (ValueError, KeyError, TypeError) as error:
            raise MediaServerError(f"unexpected recording list: {error}") from None

    async def download(
        self,
        path: str,
        start: datetime,
        end: datetime,
        into: Sink,
        *,
        max_bytes: int,
    ) -> int:
        """Writes the window as one MP4 into `into`; returns its size.

        Streamed, so a long clip is never held in memory. Larger than
        max_bytes is an error, not a cut file.
        """
        params = {
            "path": path,
            "start": _time(start),
            "duration": f"{(end - start).total_seconds():.3f}",
            "format": "mp4",
        }
        try:
            async with self._playback.stream("GET", "/get", params=params) as response:
                if response.status_code != httpx.codes.OK:
                    await response.aread()
                if _no_recording(response):
                    raise NoRecording("no recording in the window")
                _check(response)
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise ClipTooLarge(f"clip larger than {max_bytes} bytes")
                    into.write(chunk)
        except httpx.HTTPError as error:
            raise MediaServerError(_describe(error)) from None
        if size == 0:
            raise MediaServerError("empty clip")
        return size

    async def reachable(self) -> bool:
        """Whether the media server runs and accepts our login."""
        try:
            response = await self._api.get("/v3/info")
        except httpx.HTTPError:
            return False
        return response.status_code == httpx.codes.OK

    async def path_configs(self) -> dict[str, dict[str, Any]]:
        """Every path's configuration, by name (the control API's list,
        page by page). Static paths of mediamtx.yml are in it too."""
        configs: dict[str, dict[str, Any]] = {}
        page = 0
        while True:
            response = await self._ask(
                self._api,
                "/v3/config/paths/list",
                {"itemsPerPage": str(PATHS_PER_PAGE), "page": str(page)},
            )
            _check(response)
            try:
                listing = response.json()
                for item in listing["items"]:
                    configs[str(item["name"])] = dict(item)
                pages = int(listing["pageCount"])
            except (ValueError, KeyError, TypeError) as error:
                raise MediaServerError(f"unexpected path list: {error}") from None
            page += 1
            if page >= pages:
                return configs

    async def path_config(self, name: str) -> dict[str, Any] | None:
        """One path's configuration, or None if it has none."""
        response = await self._call("GET", f"/v3/config/paths/get/{_name(name)}")
        if response.status_code == httpx.codes.NOT_FOUND:
            return None
        _check(response)
        try:
            return dict(response.json())
        except (ValueError, TypeError) as error:
            raise MediaServerError(f"unexpected path: {error}") from None

    async def add_path(self, name: str, config: dict[str, Any]) -> None:
        _check(await self._call("POST", f"/v3/config/paths/add/{_name(name)}", config))

    async def replace_path(self, name: str, config: dict[str, Any]) -> None:
        """Sets the path to exactly `config` (and the path defaults)."""
        response = await self._call(
            "POST", f"/v3/config/paths/replace/{_name(name)}", config
        )
        _check(response)

    async def delete_path(self, name: str) -> None:
        """Removes the path; one already gone is fine."""
        response = await self._call("DELETE", f"/v3/config/paths/delete/{_name(name)}")
        if response.status_code != httpx.codes.NOT_FOUND:
            _check(response)

    async def _call(
        self, method: str, url: str, body: dict[str, Any] | None = None
    ) -> httpx.Response:
        try:
            return await self._api.request(method, url, json=body)
        except httpx.HTTPError as error:
            raise MediaServerError(_describe(error)) from None

    async def _ask(
        self, client: httpx.AsyncClient, url: str, params: dict[str, str]
    ) -> httpx.Response:
        try:
            return await client.get(url, params=params)
        except httpx.HTTPError as error:
            raise MediaServerError(_describe(error)) from None


def _name(path: str) -> str:
    # A camera code has only URL-safe characters; quoted all the same.
    return quote(path, safe="")


def _no_recording(response: httpx.Response) -> bool:
    if response.status_code == httpx.codes.NOT_FOUND:
        return True
    return (
        response.status_code == httpx.codes.BAD_REQUEST
        and "no such file or directory" in response.text
    )


def _check(response: httpx.Response) -> None:
    if response.status_code != httpx.codes.OK:
        # 401: our login is wrong; 400: a bad request of ours. Never the
        # body: it may echo the request.
        raise MediaServerError(f"media server answered {response.status_code}")


def _time(moment: datetime) -> str:
    # RFC 3339 in UTC, as MediaMTX expects; microseconds kept.
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _describe(error: httpx.HTTPError) -> str:
    # The class only: a message can hold the URL, and so the host.
    return type(error).__name__
