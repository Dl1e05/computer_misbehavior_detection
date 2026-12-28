"""The clip archive: one private MinIO bucket (SRS §2.3, §13.6, OQ-15).

Objects are found by key, never by URL: keys stay inside BE, and the bucket
allows no anonymous read or listing (compose sets it private). The app's
login may only read, write and delete objects in this bucket.

The MinIO client blocks, so every call runs in a thread.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any, BinaryIO

import urllib3
from minio import Minio
from minio.error import MinioException, S3Error

from app.config import Settings

# Fixed, not a setting: minio/clips-policy.json names it too.
BUCKET = "clips"
# Short: a health check and a worker must not hang on a dead storage.
_TIMEOUT = urllib3.Timeout(connect=3.0, read=30.0)
_RETRIES = urllib3.Retry(
    total=2, backoff_factor=0.2, status_forcelist=(500, 502, 503, 504)
)
# Connections kept for reuse. Every call runs in a thread of its own, so
# calls overlap (the archive worker cuts clips while it sweeps and checks
# health; the API streams several clips at once). The default, one, made
# each extra call open a connection and throw it away ("Connection pool is
# full"). Calls never wait for a slot (block=False): past this many, a
# connection is still opened, only not kept.
POOL_SIZE = 10


# Read at a time while streaming a clip out.
CHUNK = 64 * 1024


class StorageError(Exception):
    """The clip storage could not be used: down, wrong login, refused."""


class NoSuchObject(StorageError):
    """Nothing is stored under the key."""


class ObjectStream:
    """An object being read; read it with chunks(), which closes it after.

    Call aclose() if chunks() is never run (e.g. the client left first).
    """

    def __init__(self, storage: "ClipStorage", response: Any) -> None:
        self._storage = storage
        self._response = response
        self._closed = False

    async def chunks(self) -> AsyncIterator[bytes]:
        try:
            while data := await self._storage._run(lambda: self._response.read(CHUNK)):
                yield data
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        # No await in here, so a cancelled request (a seek, a closed tab)
        # cannot stop it half way: closing a response does not block.
        # Marked closed only once done.
        if self._closed:
            return
        self._response.close()
        self._response.release_conn()
        self._closed = True


class ClipStorage:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        access_key: str,
        secret_key: str,
        secure: bool = False,
    ) -> None:
        self._http = urllib3.PoolManager(
            timeout=_TIMEOUT, retries=_RETRIES, maxsize=POOL_SIZE, block=False
        )
        self._client = Minio(
            f"{host}:{port}",
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            http_client=self._http,
        )

    def close(self) -> None:
        """Closes the pooled connections; at shutdown."""
        self._http.clear()

    @classmethod
    def from_settings(cls, settings: Settings) -> "ClipStorage":
        return cls(
            host=settings.clip_storage_host,
            port=settings.clip_storage_port,
            access_key=settings.clip_storage_access_key,
            secret_key=settings.clip_storage_secret_key.get_secret_value(),
        )

    async def put(
        self, key: str, data: BinaryIO, size: int, *, content_type: str
    ) -> None:
        """Stores `size` bytes from `data` under key; replaces what was there."""

        def put() -> None:
            self._client.put_object(
                BUCKET, key, data, length=size, content_type=content_type
            )

        await self._run(put)

    async def delete(self, key: str) -> None:
        """Removes the object; nothing happens if there is none."""
        await self._run(lambda: self._client.remove_object(BUCKET, key))

    async def size_of(self, key: str) -> int | None:
        """The stored size, or None if there is no such object."""

        def stat() -> int | None:
            try:
                return self._client.stat_object(BUCKET, key).size
            except S3Error as error:
                if error.code == "NoSuchKey":
                    return None
                raise

        return await self._run(stat)

    async def list_sizes(self) -> dict[str, int]:
        """Every object in the bucket, key to size (the clip check, §18.5).
        One listing, paged by the client."""

        def listing() -> dict[str, int]:
            return {
                item.object_name: item.size
                for item in self._client.list_objects(BUCKET, recursive=True)
                if item.object_name is not None and item.size is not None
            }

        return await self._run(listing)

    async def open(
        self, key: str, *, offset: int = 0, length: int | None = None
    ) -> ObjectStream:
        """Starts reading `length` bytes from `offset` (to the end if None).

        NoSuchObject if nothing is stored under the key.
        """

        def get() -> Any:
            try:
                return self._client.get_object(
                    BUCKET, key, offset=offset, length=length or 0
                )
            except S3Error as error:
                if error.code == "NoSuchKey":
                    raise NoSuchObject("no such clip object") from None
                raise

        return ObjectStream(self, await self._run(get))

    async def reachable(self) -> bool:
        """Whether the bucket can be used with our login."""
        try:
            return await self._run(lambda: self._client.bucket_exists(BUCKET))
        except StorageError:
            return False

    async def _run[T](self, call: Callable[[], T]) -> T:
        try:
            return await asyncio.to_thread(call)
        except (MinioException, urllib3.exceptions.HTTPError) as error:
            # S3Error has a code (AccessDenied, NoSuchBucket, ...); a network
            # error only its class: its message holds the host.
            code = getattr(error, "code", None) or type(error).__name__
            raise StorageError(f"clip storage failed: {code}") from None
