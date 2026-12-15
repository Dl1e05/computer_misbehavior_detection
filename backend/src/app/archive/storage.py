"""The clip archive: one private MinIO bucket (SRS §2.3, §13.6, OQ-15).

Objects are found by key, never by URL: keys stay inside BE, and the bucket
allows no anonymous read or listing (compose sets it private). The app's
login may only read, write and delete objects in this bucket.

The MinIO client blocks, so every call runs in a thread.
"""

import asyncio
from collections.abc import Callable
from typing import BinaryIO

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


class StorageError(Exception):
    """The clip storage could not be used: down, wrong login, refused."""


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
        self._client = Minio(
            f"{host}:{port}",
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            http_client=urllib3.PoolManager(timeout=_TIMEOUT, retries=_RETRIES),
        )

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
