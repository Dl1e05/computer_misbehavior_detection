"""What every paged list shares (SRS §8.1: limit and cursor)."""


class InvalidCursor(ValueError):
    """The cursor was not made by this API (or was changed)."""
