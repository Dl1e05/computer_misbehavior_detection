"""The clip storage against the real MinIO, set up as in dev (minio/):
the app's login works in the clips bucket only, nobody reads anonymously."""

import asyncio
import io
import logging
from collections.abc import Callable

import httpx
import pytest
from minio import Minio
from minio.error import S3Error

from app.archive.storage import (
    BUCKET,
    POOL_SIZE,
    ClipStorage,
    NoSuchObject,
    StorageError,
)

PUBLIC_POLICY = (
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":"*",'
    '"Action":["s3:GetObject"],"Resource":["arn:aws:s3:::clips/*"]}]}'
)


async def test_a_clip_is_stored_and_found(storage: ClipStorage) -> None:
    data = b"\x00\x00\x00\x18ftypisom" + b"x" * 1000

    await storage.put(
        "incidents/a/clip.mp4", io.BytesIO(data), len(data), content_type="video/mp4"
    )

    assert await storage.size_of("incidents/a/clip.mp4") == len(data)


async def test_storing_again_replaces(storage: ClipStorage) -> None:
    for data in (b"first try", b"second"):
        await storage.put(
            "incidents/b/clip.mp4",
            io.BytesIO(data),
            len(data),
            content_type="video/mp4",
        )

    assert await storage.size_of("incidents/b/clip.mp4") == len(b"second")


async def test_a_missing_clip_has_no_size(storage: ClipStorage) -> None:
    assert await storage.size_of("incidents/none/clip.mp4") is None


async def read(storage: ClipStorage, key: str, **window: int) -> bytes:
    stream = await storage.open(key, **window)
    return b"".join([chunk async for chunk in stream.chunks()])


async def test_a_stored_clip_is_read_back(storage: ClipStorage) -> None:
    # Larger than one chunk: read in several.
    data = bytes(range(256)) * 1000
    await storage.put(
        "incidents/c/clip.mp4", io.BytesIO(data), len(data), content_type="video/mp4"
    )

    assert await read(storage, "incidents/c/clip.mp4") == data
    assert (
        await read(storage, "incidents/c/clip.mp4", offset=10, length=5)
        == (data[10:15])
    )
    assert (
        await read(storage, "incidents/c/clip.mp4", offset=len(data) - 3) == (data[-3:])
    )


async def test_reading_a_missing_clip(storage: ClipStorage) -> None:
    with pytest.raises(NoSuchObject):
        await storage.open("incidents/none/clip.mp4")


async def test_a_stream_closed_unread_frees_its_connection(
    storage: ClipStorage,
) -> None:
    await storage.put("incidents/d/clip.mp4", io.BytesIO(b"abc"), 3, content_type="x")
    # More streams than the pool's 10 connections, each left unread.
    for _ in range(12):
        stream = await storage.open("incidents/d/clip.mp4")
        await stream.aclose()
        await stream.aclose()  # twice is harmless

    assert await read(storage, "incidents/d/clip.mp4") == b"abc"


async def test_a_clip_is_deleted(storage: ClipStorage) -> None:
    await storage.put("incidents/e/clip.mp4", io.BytesIO(b"abc"), 3, content_type="x")

    await storage.delete("incidents/e/clip.mp4")
    # Gone already: no error either.
    await storage.delete("incidents/e/clip.mp4")

    assert await storage.size_of("incidents/e/clip.mp4") is None


async def test_closing_drops_the_open_connections(storage: ClipStorage) -> None:
    await storage.put("incidents/f/clip.mp4", io.BytesIO(b"abc"), 3, content_type="x")
    assert len(storage._http.pools) == 1

    storage.close()

    assert len(storage._http.pools) == 0


async def test_reachable_with_our_login_only(
    storage: ClipStorage, storage_with_secret: Callable[[str], ClipStorage]
) -> None:
    wrong = storage_with_secret("wrong-secret-key")

    assert await storage.reachable() is True
    assert await wrong.reachable() is False
    with pytest.raises(StorageError) as raised:
        await wrong.put("x", io.BytesIO(b"x"), 1, content_type="video/mp4")
    assert "wrong-secret" not in str(raised.value)


async def test_a_storage_that_is_not_there_is_not_reachable() -> None:
    # Port 9 (discard) is closed: refused at once, not hanging.
    absent = ClipStorage(
        host="127.0.0.1", port=9, access_key="backend", secret_key="secret-key"
    )

    assert await absent.reachable() is False


async def test_an_unreachable_storage_error_does_not_name_its_address() -> None:
    absent = ClipStorage(
        host="127.0.0.1", port=9, access_key="backend", secret_key="secret-key"
    )

    with pytest.raises(StorageError) as raised:
        await absent.put("x", io.BytesIO(b"x"), 1, content_type="video/mp4")

    assert "127.0.0.1" not in str(raised.value)


@pytest.mark.parametrize(
    "change",
    [
        lambda client: client.make_bucket("other"),
        lambda client: client.set_bucket_policy(BUCKET, PUBLIC_POLICY),
        lambda client: client.delete_bucket_policy(BUCKET),
        lambda client: client.remove_bucket(BUCKET),
    ],
)
def test_the_app_login_cannot_change_the_bucket(
    storage_address: tuple[str, int], change: Callable[[Minio], object]
) -> None:
    # SRS §13.6: not even a bug in the app can make clips public.
    host, port = storage_address
    client = Minio(
        f"{host}:{port}",
        access_key="test-backend",
        secret_key="test-backend-secret",
        secure=False,
    )

    with pytest.raises(S3Error) as raised:
        change(client)

    assert raised.value.code == "AccessDenied"


@pytest.mark.parametrize("path", [f"/{BUCKET}/incidents/a/clip.mp4", f"/{BUCKET}"])
async def test_nobody_reads_or_lists_anonymously(
    storage: ClipStorage, storage_address: tuple[str, int], path: str
) -> None:
    data = b"secret video"
    await storage.put(
        "incidents/a/clip.mp4", io.BytesIO(data), len(data), content_type="video/mp4"
    )
    host, port = storage_address

    async with httpx.AsyncClient() as client:
        response = await client.get(f"http://{host}:{port}{path}")

    assert response.status_code == 403
    assert b"secret video" not in response.content


async def test_setup_is_safe_to_run_again(
    storage: ClipStorage, rerun_storage_setup: Callable[[], str]
) -> None:
    # compose runs it on every start.
    data = b"kept"
    await storage.put("kept.mp4", io.BytesIO(data), len(data), content_type="video/mp4")

    assert "clip storage ready" in rerun_storage_setup()

    assert await storage.size_of("kept.mp4") == len(data)
    assert await storage.reachable() is True


async def test_the_bucket_is_listed_with_sizes(storage: ClipStorage) -> None:
    await storage.put(
        "incidents/list/a.mp4", io.BytesIO(b"12345"), 5, content_type="video/mp4"
    )
    await storage.put(
        "incidents/list/deep/b.mp4", io.BytesIO(b"1"), 1, content_type="video/mp4"
    )

    listed = await storage.list_sizes()

    # Every level, not only the top one.
    assert listed["incidents/list/a.mp4"] == 5
    assert listed["incidents/list/deep/b.mp4"] == 1


async def test_listing_with_a_wrong_login_is_a_storage_error(
    storage_with_secret: Callable[[str], ClipStorage],
) -> None:
    with pytest.raises(StorageError, match="clip storage failed"):
        await storage_with_secret("wrong-secret").list_sizes()


# Connections


async def test_parallel_calls_keep_their_connections(
    storage: ClipStorage, caplog: pytest.LogCaptureFixture
) -> None:
    # Every call runs in a thread of its own, so calls do overlap: the
    # worker cuts clips while it sweeps, the API streams several clips at
    # once. A pool of one connection would open a new one for each extra
    # call and throw it away ("Connection pool is full").
    data = b"clip"
    await storage.put(
        "incidents/p/clip.mp4", io.BytesIO(data), len(data), content_type="video/mp4"
    )
    caplog.set_level(logging.WARNING, logger="urllib3.connectionpool")

    for _ in range(3):
        sizes = await asyncio.gather(
            *(storage.size_of("incidents/p/clip.mp4") for _ in range(POOL_SIZE))
        )
        assert sizes == [len(data)] * POOL_SIZE

    assert "Connection pool is full" not in caplog.text


async def test_waves_of_calls_reuse_the_connections(
    storage: ClipStorage, caplog: pytest.LogCaptureFixture
) -> None:
    # The pool grows to what the calls need and then keeps it: over many
    # waves, never more connections than it holds. With a pool of one,
    # each wave opened its extra connections anew.
    data = b"clip"
    await storage.put(
        "incidents/r/clip.mp4", io.BytesIO(data), len(data), content_type="video/mp4"
    )
    caplog.set_level(logging.DEBUG, logger="urllib3.connectionpool")
    caplog.clear()

    for _ in range(6):
        await asyncio.gather(
            *(storage.size_of("incidents/r/clip.mp4") for _ in range(POOL_SIZE))
        )

    opened = caplog.text.count("Starting new HTTP connection")
    assert 1 <= opened <= POOL_SIZE
