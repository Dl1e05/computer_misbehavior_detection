"""Signed playback links (SRS §13.6, BE-FR-53, T-ARC-04)."""

import base64
import hashlib
import hmac
import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.archive.links import (
    MAX_TOKEN_LENGTH,
    ClipLink,
    LinkProblem,
    LinkRefused,
    sign,
    verify,
)

KEY = "k" * 32
NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
# Fixed, so every token below is the same on every run.
LINK = ClipLink(
    clip_id=uuid.UUID("0b6f7c1e-2d3a-4c5b-8e9f-1a2b3c4d5e6f"),
    incident_id=uuid.UUID("9f8e7d6c-5b4a-4321-9876-0fedcba98765"),
    user_id=uuid.UUID("12345678-90ab-4cde-8f01-23456789abcd"),
    expires_at=NOW + timedelta(seconds=60),
)
TOKEN = sign(LINK, KEY)


def refused(token: str, *, key: str = KEY, now: datetime = NOW) -> LinkRefused:
    with pytest.raises(LinkRefused) as raised:
        verify(token, key, now=now)
    return raised.value


def test_a_link_is_read_back() -> None:
    assert verify(sign(LINK, KEY), KEY, now=NOW) == LINK


def test_url_safe_as_it_is() -> None:
    token = sign(LINK, KEY)

    assert set(token) <= set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
    )
    assert len(token) < MAX_TOKEN_LENGTH


@pytest.mark.parametrize(
    ("now", "valid"),
    [
        (LINK.expires_at - timedelta(microseconds=1), True),
        (LINK.expires_at, False),
        (LINK.expires_at + timedelta(days=1), False),
    ],
)
def test_it_works_until_it_expires(now: datetime, valid: bool) -> None:
    token = sign(LINK, KEY)

    if valid:
        assert verify(token, KEY, now=now) == LINK
    else:
        error = refused(token, now=now)
        # Expired, not forged: it still tells who it was made for.
        assert (error.problem, error.link) == (LinkProblem.EXPIRED, LINK)


def test_another_key_does_not_fit() -> None:
    error = refused(sign(LINK, "x" * 32))

    assert (error.problem, error.link) == (LinkProblem.INVALID, None)


def changed_payload(token: str, **changes: object) -> str:
    version, payload, signature = token.split(".")
    fields = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    fields |= changes
    new = base64.urlsafe_b64encode(json.dumps(fields).encode()).rstrip(b"=").decode()
    return f"{version}.{new}.{signature}"


@pytest.mark.parametrize(
    "changes",
    [
        {"c": str(uuid.uuid4())},  # another clip
        {"i": str(uuid.uuid4())},  # another incident
        {"u": str(uuid.uuid4())},  # another user
        {"e": int(NOW.timestamp()) + 3600},  # longer
    ],
)
def test_a_changed_link_is_refused(changes: dict[str, object]) -> None:
    error = refused(changed_payload(sign(LINK, KEY), **changes))

    assert (error.problem, error.link) == (LinkProblem.INVALID, None)


def test_a_changed_signature_is_refused() -> None:
    version, payload, signature = sign(LINK, KEY).split(".")
    flipped = ("A" if signature[0] != "A" else "B") + signature[1:]

    assert refused(f"{version}.{payload}.{flipped}").problem is LinkProblem.INVALID


@pytest.mark.parametrize(
    "token",
    [
        "",
        "v1",
        "v1..",
        "v1.abc",
        "v1.abc.",
        "v1..abc",
        "v2" + sign(LINK, KEY)[2:],
        sign(LINK, KEY) + ".more",
        sign(LINK, KEY) + "=",
        # The same bytes in standard base64: not the link's text.
        TOKEN.replace("-", "+").replace("_", "/"),
        "v1.!!!!.????",
        "v1.ünïcode.ünïcode",
        "v1." + "A" * MAX_TOKEN_LENGTH + ".AAAA",
    ],
)
def test_garbage_is_refused(token: str) -> None:
    assert token != TOKEN
    assert refused(token).problem is LinkProblem.INVALID


def encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def signed_token(
    fields: dict[str, object], *, purpose: bytes = b"clip-link:v1:"
) -> str:
    payload = json.dumps(fields).encode()
    signature = hmac.new(KEY.encode(), purpose + payload, hashlib.sha256).digest()
    return f"v1.{encode(payload)}.{encode(signature)}"


def fields_of(link: ClipLink) -> dict[str, object]:
    return {
        "c": str(link.clip_id),
        "i": str(link.incident_id),
        "u": str(link.user_id),
        "e": int(link.expires_at.timestamp()),
    }


def test_the_helper_signs_as_the_links_do() -> None:
    assert verify(signed_token(fields_of(LINK)), KEY, now=NOW) == LINK


def test_signed_but_unreadable_is_refused() -> None:
    # Only a bug could make one; it must still be refused cleanly.
    assert refused(signed_token({"c": "not-a-uuid"})).problem is LinkProblem.INVALID


def test_a_signature_for_another_use_of_the_key_does_not_fit() -> None:
    # The same key signing something else (no purpose, or another one).
    for purpose in (b"", b"clip-link:v2:", b"session:"):
        token = signed_token(fields_of(LINK), purpose=purpose)

        assert refused(token).problem is LinkProblem.INVALID


def test_a_signed_but_too_long_link_is_refused() -> None:
    token = signed_token(fields_of(LINK) | {"x": "a" * MAX_TOKEN_LENGTH})

    assert refused(token).problem is LinkProblem.INVALID


def test_expiry_is_kept_in_whole_seconds() -> None:
    odd = ClipLink(
        clip_id=LINK.clip_id,
        incident_id=LINK.incident_id,
        user_id=LINK.user_id,
        expires_at=NOW + timedelta(seconds=60, microseconds=900_000),
    )

    assert verify(sign(odd, KEY), KEY, now=NOW).expires_at == NOW + timedelta(
        seconds=60
    )
