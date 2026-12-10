"""What every paged list shares (SRS §8.1: limit and cursor)."""

# SRS §8.1: lists use limit (default 50, max 200) and a cursor.
DEFAULT_LIMIT = 50
MAX_LIMIT = 200


class InvalidCursor(ValueError):
    """The cursor was not made by this API (or was changed)."""
