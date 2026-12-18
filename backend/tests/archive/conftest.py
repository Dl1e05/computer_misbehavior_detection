"""The real media server and clip storage, set up exactly as in dev.

The images come from compose.dev.yaml, the media server's config from
media/mediamtx.yml and the storage setup from minio/: the tests check the
very files compose uses, so the two cannot drift.
"""

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from testcontainers.core.container import DockerContainer
from testcontainers.core.network import Network

from app.archive.media import MediaServer, covers
from app.archive.storage import ClipStorage

BACKEND = Path(__file__).resolve().parents[2]
COMPOSE = BACKEND / "compose.dev.yaml"

MEDIA_USER = "backend"
MEDIA_PASSWORD = "test-media-password"
# The dev media server's own test stream (media/mediamtx.yml): always
# recording, a path name like any camera code.
TEST_STREAM = "test-pattern"
STORAGE_ADMIN = "test-admin"
STORAGE_ADMIN_PASSWORD = "test-admin-password"
STORAGE_KEY = "test-backend"
STORAGE_SECRET = "test-backend-secret"
STARTUP = 60.0  # seconds


def compose_image(service: str) -> str:
    """The image (with its digest) a compose.dev.yaml service runs."""
    match = re.search(
        rf"^  {re.escape(service)}:\n(?:(?:    .*)?\n)*?    image: (\S+)$",
        COMPOSE.read_text(),
        re.MULTILINE,
    )
    assert match is not None, f"no image for {service} in compose.dev.yaml"
    return match.group(1)


# Media server


@pytest.fixture(scope="session")
def media_container() -> Iterator[DockerContainer]:
    container = (
        DockerContainer(compose_image("media-server"))
        .with_env("MTX_AUTHINTERNALUSERS_1_USER", MEDIA_USER)
        .with_env("MTX_AUTHINTERNALUSERS_1_PASS", MEDIA_PASSWORD)
        .with_volume_mapping(str(BACKEND / "media/mediamtx.yml"), "/mediamtx.yml")
        .with_exposed_ports(9996, 9997)
    )
    with container:
        yield container


def media_server(container: DockerContainer, password: str) -> MediaServer:
    host = container.get_container_host_ip()
    return MediaServer(
        playback_url=f"http://{host}:{container.get_exposed_port(9996)}",
        api_url=f"http://{host}:{container.get_exposed_port(9997)}",
        user=MEDIA_USER,
        password=password,
    )


@pytest.fixture
async def media(media_container: DockerContainer) -> AsyncIterator[MediaServer]:
    server = media_server(media_container, MEDIA_PASSWORD)
    try:
        async with asyncio.timeout(STARTUP):
            while not await server.reachable():  # noqa: ASYNC110
                await asyncio.sleep(0.2)
        yield server
    finally:
        await server.aclose()


@pytest.fixture
async def media_with_password(
    media: MediaServer, media_container: DockerContainer
) -> AsyncIterator[Callable[[str], MediaServer]]:
    """The same media server, logged in with another password."""
    made: list[MediaServer] = []

    def make(password: str) -> MediaServer:
        made.append(media_server(media_container, password))
        return made[-1]

    yield make
    for server in made:
        await server.aclose()


WaitForRecording = Callable[[float], Awaitable[datetime]]


@pytest.fixture
def wait_for_recording(media: MediaServer) -> WaitForRecording:
    """Waits until the test stream has this much recorded; its end."""

    async def wait(seconds: float) -> datetime:
        async with asyncio.timeout(STARTUP):
            while True:
                end = datetime.now(UTC) - timedelta(seconds=1.5)
                start = end - timedelta(seconds=seconds)
                if covers(await media.recorded(TEST_STREAM, start, end), start, end):
                    return end
                await asyncio.sleep(0.5)

    return wait


# Clip storage


def run_storage_setup(network: Network) -> str:
    """Runs minio/setup.sh as compose does; its output."""
    setup = (
        DockerContainer(compose_image("clip-storage-setup"))
        .with_kwargs(entrypoint=["/bin/sh", "/setup/setup.sh"])
        # mc keeps its config in HOME; inside the container, not here.
        .with_env("HOME", "/tmp")  # noqa: S108
        .with_env("MINIO_ROOT_USER", STORAGE_ADMIN)
        .with_env("MINIO_ROOT_PASSWORD", STORAGE_ADMIN_PASSWORD)
        .with_env("APP_ACCESS_KEY", STORAGE_KEY)
        .with_env("APP_SECRET_KEY", STORAGE_SECRET)
        .with_volume_mapping(str(BACKEND / "minio"), "/setup")
        .with_network(network)
    )
    setup.start()
    try:
        container = setup.get_wrapped_container()
        result = container.wait(timeout=STARTUP)
        output: str = container.logs().decode()
        assert result["StatusCode"] == 0, output
        return output
    finally:
        setup.stop()


@pytest.fixture(scope="session")
def storage_network() -> Iterator[Network]:
    with Network() as network:
        yield network


@pytest.fixture(scope="session")
def storage_container(storage_network: Network) -> Iterator[DockerContainer]:
    container = (
        DockerContainer(compose_image("clip-storage"))
        .with_command("server /data")
        .with_env("MINIO_ROOT_USER", STORAGE_ADMIN)
        .with_env("MINIO_ROOT_PASSWORD", STORAGE_ADMIN_PASSWORD)
        .with_network(storage_network)
        .with_network_aliases("clip-storage")
        .with_exposed_ports(9000)
    )
    with container:
        run_storage_setup(storage_network)
        yield container


def clip_storage(container: DockerContainer, secret: str) -> ClipStorage:
    return ClipStorage(
        host=container.get_container_host_ip(),
        port=int(container.get_exposed_port(9000)),
        access_key=STORAGE_KEY,
        secret_key=secret,
    )


@pytest.fixture
def storage(storage_container: DockerContainer) -> ClipStorage:
    return clip_storage(storage_container, STORAGE_SECRET)


@pytest.fixture
def storage_with_secret(
    storage_container: DockerContainer,
) -> Callable[[str], ClipStorage]:
    return lambda secret: clip_storage(storage_container, secret)


@pytest.fixture
def storage_address(storage_container: DockerContainer) -> tuple[str, int]:
    return (
        storage_container.get_container_host_ip(),
        int(storage_container.get_exposed_port(9000)),
    )


@pytest.fixture
def rerun_storage_setup(
    storage_container: DockerContainer, storage_network: Network
) -> Callable[[], str]:
    return lambda: run_storage_setup(storage_network)
