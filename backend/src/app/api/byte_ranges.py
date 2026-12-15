"""One byte range of a response (RFC 9110 §14), for video players.

Some players (Safari) ask for a range before playing; seeking asks for one
too. One range only: a request for several, or one we cannot read, is
answered with the whole content, as RFC 9110 allows.
"""

import re
from dataclasses import dataclass

_ONE_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


@dataclass(frozen=True)
class ByteRange:
    start: int
    # Inclusive, as in Content-Range.
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def content_range(self, size: int) -> str:
        return f"bytes {self.start}-{self.end}/{size}"


class Unsatisfiable(Exception):
    """The range starts past the end: answered with 416."""


def byte_range(header: str | None, size: int) -> ByteRange | None:
    """The range asked for, cut to the content; None for the whole of it."""
    if header is None:
        return None
    match = _ONE_RANGE.fullmatch(header.strip())
    if match is None:
        return None
    first, last = match.groups()
    if not first and not last:
        return None
    if size == 0:
        # No byte to send, whatever was asked for (RFC 9110 §14.1.1).
        raise Unsatisfiable
    if not first:
        # bytes=-N: the last N bytes.
        suffix = int(last)
        if suffix == 0:
            raise Unsatisfiable
        return ByteRange(max(0, size - suffix), size - 1)
    start = int(first)
    if last and int(last) < start:
        return None  # not a valid range: ignored
    if start >= size:
        raise Unsatisfiable
    end = int(last) if last else size - 1
    return ByteRange(start, min(end, size - 1))
