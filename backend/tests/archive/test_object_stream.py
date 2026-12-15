"""Reading a stored clip out, when the reader goes away (a seek, a closed
tab): its connection must still be given back."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import anyio
import pytest

from app.archive.storage import ClipStorage, ObjectStream


class BlockingResponse:
    """Like MinIO's response; read() waits until released."""

    def __init__(self) -> None:
        self.reading = threading.Event()
        self.release = threading.Event()
        self.closes = 0
        self.releases = 0

    def read(self, amount: int) -> bytes:
        self.reading.set()
        self.release.wait(timeout=5)
        return b""

    def close(self) -> None:
        self.closes += 1

    def release_conn(self) -> None:
        self.releases += 1


@pytest.fixture
def storage() -> ClipStorage:
    return ClipStorage(host="unused", port=1, access_key="key", secret_key="secret-key")


async def test_a_reader_cancelled_mid_read_still_closes(storage: ClipStorage) -> None:
    # anyio cancels every later await of the cancelled scope too, as
    # Starlette does when the client leaves: the close must not need one.
    # One worker thread, kept busy by the blocked read: work handed to a
    # thread now waits in the queue, where a cancel drops it (the threads
    # of a busy server).
    response = BlockingResponse()
    stream = ObjectStream(storage, response)
    workers = ThreadPoolExecutor(max_workers=1)
    # This test's own loop (pytest-asyncio gives each test one).
    asyncio.get_running_loop().set_default_executor(workers)

    async def play() -> None:
        async for _ in stream.chunks():
            pass

    try:
        async with anyio.create_task_group() as group:
            group.start_soon(play)
            while not response.reading.is_set():  # noqa: ASYNC110
                await anyio.sleep(0.01)
            group.cancel_scope.cancel()
    finally:
        response.release.set()
        workers.shutdown(wait=True)

    assert (response.closes, response.releases) == (1, 1)
    # The fallback close after the response finds it closed already.
    await stream.aclose()
    assert (response.closes, response.releases) == (1, 1)


async def test_an_unread_stream_closes_once(storage: ClipStorage) -> None:
    response = BlockingResponse()
    stream = ObjectStream(storage, response)

    await stream.aclose()
    await stream.aclose()

    assert (response.closes, response.releases) == (1, 1)
