"""Rate limits (SRS §14.8): login, identification, refused clip links.

Kept in memory, in this API process: the stand runs one. They start empty
after a restart, and several API processes would each count on their own.

A token bucket per key (a client address, a login name, a user): up to the
per-minute number at once, then one more every 60/n seconds. A refused
request is logged, never audited: the limit is there so that floods do not
reach the audit log.

The client address is the connection's: behind the reverse proxy, uvicorn
takes it from X-Forwarded-For only when sent by the proxy
(--forwarded-allow-ips), so a client cannot choose its own.
"""

import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Self

from fastapi import Depends, Request

from app.api.deps import CurrentUser, SettingsDep
from app.api.errors import ApiError, request_id_of
from app.config import Settings

logger = logging.getLogger(__name__)

# Keys kept per limit: enough for any real use; one who sends from very
# many addresses only pushes out the longest unused ones.
MAX_KEYS = 10_000


@dataclass
class _Bucket:
    tokens: float
    at: float


class RateLimit:
    """Up to `per_minute` hits per key, refilled evenly."""

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = MAX_KEYS,
    ) -> None:
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0  # tokens a second
        self._clock = clock
        self._max_keys = max_keys
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()

    def wait(self, key: str) -> float | None:
        """Seconds until `key` may be let through again; None: now."""
        bucket = self._refilled(key)
        if bucket.tokens >= 1:
            return None
        return (1 - bucket.tokens) / self.rate

    def hit(self, key: str) -> None:
        """Counts one request of `key`."""
        bucket = self._refilled(key)
        bucket.tokens = max(bucket.tokens - 1, 0.0)

    def _refilled(self, key: str) -> _Bucket:
        now = self._clock()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=self.capacity, at=now)
            self._buckets[key] = bucket
            if len(self._buckets) > self._max_keys:
                self._buckets.popitem(last=False)
        else:
            bucket.tokens = min(
                self.capacity, bucket.tokens + (now - bucket.at) * self.rate
            )
            bucket.at = now
            self._buckets.move_to_end(key)
        return bucket


@dataclass(frozen=True)
class RateLimits:
    login_per_address: RateLimit
    login_per_name: RateLimit
    identification_per_user: RateLimit
    clip_refusals_per_address: RateLimit

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            login_per_address=RateLimit(settings.rate_limit_login_per_address),
            login_per_name=RateLimit(settings.rate_limit_login_per_name),
            identification_per_user=RateLimit(
                settings.rate_limit_identification_per_user
            ),
            clip_refusals_per_address=RateLimit(
                settings.rate_limit_clip_refusals_per_address
            ),
        )


def get_rate_limits(request: Request, settings: SettingsDep) -> RateLimits:
    # One set per app, made on first use: the limits live as long as the
    # process.
    limits: RateLimits | None = getattr(request.app.state, "rate_limits", None)
    if limits is None:
        limits = RateLimits.from_settings(settings)
        request.app.state.rate_limits = limits
    return limits


RateLimitsDep = Annotated[RateLimits, Depends(get_rate_limits)]


def client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def limit_identification(
    request: Request, user: CurrentUser, limits: RateLimitsDep
) -> None:
    """Per user, after the permission check: only calls the user may make
    count, and a refused one is still audited as denied."""
    key = str(user.id)
    check(request, "identification", limits.identification_per_user.wait(key))
    limits.identification_per_user.hit(key)


# Declared after the user parameter, so the permission is checked first.
IdentificationLimit = Annotated[None, Depends(limit_identification)]


def check(request: Request, scope: str, *waits: float | None) -> None:
    """Raises 429 RATE_LIMITED if any of the waits is not None."""
    longest = max((wait for wait in waits if wait is not None), default=None)
    if longest is None:
        return
    # Whole seconds, rounded up: never 0, since a wait is always above 0.
    seconds = math.ceil(longest)
    # Scope and request id only: never the login name or the address.
    logger.warning("rate limited: %s (request %s)", scope, request_id_of(request))
    raise ApiError(
        429,
        "RATE_LIMITED",
        "Too many requests. Try again later.",
        {"retry_after": seconds},
        headers={"Retry-After": str(seconds)},
    )
