"""Short-lived playback links for clips (SRS §13.6, BE-FR-53).

A video element cannot send an Authorization header, so the link carries
its own proof: which clip, of which incident, for which user, until when,
signed with CLIP_LINK_SIGNING_KEY (HMAC-SHA256). Nothing is stored; a link
cannot be changed without the key, and it stops working when it expires.

    v1.<base64url(JSON payload)>.<base64url(signature)>

The payload is readable by whoever holds the link: it holds ids and a time
only, never the storage key.
"""

import base64
import hashlib
import hmac
import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

_VERSION = "v1"
# Signed with the payload: a signature made for something else (another
# version or use of the key) never fits.
_PURPOSE = b"clip-link:v1:"
# Far above a real link (about 230 characters): a longer one is not read.
MAX_TOKEN_LENGTH = 512
_BASE64URL = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class ClipLink:
    clip_id: uuid.UUID
    incident_id: uuid.UUID
    user_id: uuid.UUID
    expires_at: datetime


class LinkProblem(StrEnum):
    """Why a link was refused: the error code and the audit reason."""

    # No link at all: an anonymous request.
    MISSING = "UNAUTHENTICATED"
    # Changed, made with another key, or for another clip or incident.
    INVALID = "LINK_INVALID"
    # Good, but too old: ask the card for a new one.
    EXPIRED = "LINK_EXPIRED"
    # Good, but its user was disabled or lost the role since.
    USER_NOT_ALLOWED = "FORBIDDEN"


class LinkRefused(Exception):
    def __init__(self, problem: LinkProblem, link: ClipLink | None = None) -> None:
        super().__init__(problem.value)
        self.problem = problem
        # Set when the signature was good: who the link was made for.
        self.link = link


def sign(link: ClipLink, key: str) -> str:
    payload = json.dumps(
        {
            "c": str(link.clip_id),
            "i": str(link.incident_id),
            "u": str(link.user_id),
            # Whole seconds: the link says no more than it has to.
            "e": int(link.expires_at.timestamp()),
        },
        separators=(",", ":"),
    ).encode()
    return ".".join([_VERSION, _encode(payload), _encode(_signature(payload, key))])


def verify(token: str, key: str, *, now: datetime) -> ClipLink:
    """The link the token was signed for, or LinkRefused.

    The signature is checked before anything in the payload is read, and
    compared in constant time.
    """
    if len(token) > MAX_TOKEN_LENGTH:
        raise LinkRefused(LinkProblem.INVALID)
    version, _, rest = token.partition(".")
    encoded_payload, _, encoded_signature = rest.partition(".")
    try:
        payload = _decode(encoded_payload)
        signature = _decode(encoded_signature)
    except ValueError:
        raise LinkRefused(LinkProblem.INVALID) from None
    if version != _VERSION or not hmac.compare_digest(
        signature, _signature(payload, key)
    ):
        raise LinkRefused(LinkProblem.INVALID)
    try:
        fields = json.loads(payload)
        link = ClipLink(
            clip_id=uuid.UUID(fields["c"]),
            incident_id=uuid.UUID(fields["i"]),
            user_id=uuid.UUID(fields["u"]),
            expires_at=datetime.fromtimestamp(fields["e"], UTC),
        )
    except (ValueError, KeyError, TypeError, OverflowError):
        # Signed by us but not readable: a bug, never a forgery.
        raise LinkRefused(LinkProblem.INVALID) from None
    if now >= link.expires_at:
        raise LinkRefused(LinkProblem.EXPIRED, link)
    return link


def _signature(payload: bytes, key: str) -> bytes:
    return hmac.new(key.encode(), _PURPOSE + payload, hashlib.sha256).digest()


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _decode(text: str) -> bytes:
    # Only the form sign() writes: unpadded base64url. One link, one text.
    if _BASE64URL.fullmatch(text) is None:
        raise ValueError("not base64url")
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except ValueError:  # binascii.Error: a length no encoding has
        raise ValueError("not base64url") from None
