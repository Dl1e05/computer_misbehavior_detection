"""One byte range of the clip content (RFC 9110 §14)."""

import pytest

from app.api.byte_ranges import ByteRange, Unsatisfiable, byte_range

SIZE = 1000


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("bytes=0-1", ByteRange(0, 1)),
        ("bytes=0-0", ByteRange(0, 0)),
        ("bytes=0-", ByteRange(0, 999)),
        ("bytes=500-", ByteRange(500, 999)),
        ("bytes=999-", ByteRange(999, 999)),
        # Past the end: cut to it.
        ("bytes=990-5000", ByteRange(990, 999)),
        ("bytes=-10", ByteRange(990, 999)),
        ("bytes=-5000", ByteRange(0, 999)),
        ("  bytes=1-2  ", ByteRange(1, 2)),
        # Not one we read: the whole content.
        ("bytes=5-1", None),
        ("bytes=5000-10", None),
        ("bytes=-", None),
        ("bytes=0-1,5-6", None),
        ("items=0-1", None),
        ("bytes = 0-1", None),
        ("bytes=a-b", None),
        ("", None),
    ],
)
def test_ranges(header: str | None, expected: ByteRange | None) -> None:
    assert byte_range(header, SIZE) == expected


@pytest.mark.parametrize("header", ["bytes=1000-", "bytes=5000-6000", "bytes=-0"])
def test_unsatisfiable(header: str) -> None:
    with pytest.raises(Unsatisfiable):
        byte_range(header, SIZE)


def test_length_and_content_range() -> None:
    wanted = ByteRange(10, 19)

    assert (wanted.length, wanted.content_range(SIZE)) == (10, "bytes 10-19/1000")


@pytest.mark.parametrize("header", ["bytes=-5", "bytes=0-", "bytes=0-0"])
def test_nothing_to_send_from_an_empty_file(header: str) -> None:
    with pytest.raises(Unsatisfiable):
        byte_range(header, 0)


def test_an_empty_file_is_sent_whole_without_a_range() -> None:
    assert byte_range(None, 0) is None
    assert byte_range("bytes=0-1,2-3", 0) is None
