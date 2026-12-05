"""What makes a zone's polygon usable (SRS §8.3, BE-FR-61)."""

import math
from collections.abc import Sequence

MIN_POINTS = 3
# Enough for any shape drawn by hand; a limit, so one zone cannot be huge.
MAX_POINTS = 100
# Below this (as a fraction of the frame) a zone covers nothing: all its
# points on one line, or the same point repeated.
MIN_AREA = 1e-6


def polygon_valid(polygon: Sequence[Sequence[float]]) -> bool:
    """Points [x, y], each a real number within 0..1, enclosing some area.

    The request model checks the shape too (pairs, at most MAX_POINTS), on
    purpose twice: this rule guards every way into the table (dev scripts,
    later imports), not only the API. The values are checked only here, so a
    refused polygon is audited. NaN and Infinity are refused: Python's JSON
    reader takes them, Postgres JSONB does not.
    """
    if not MIN_POINTS <= len(polygon) <= MAX_POINTS:
        return False
    for point in polygon:
        if len(point) != 2:
            return False
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in point):
            return False
    return _area(polygon) >= MIN_AREA


def _area(polygon: Sequence[Sequence[float]]) -> float:
    # Shoelace formula. A shape that crosses itself can come out smaller
    # than it looks, never larger, so this stays on the safe side.
    twice = 0.0
    for (x1, y1), (x2, y2) in zip(polygon, [*polygon[1:], polygon[0]], strict=True):
        twice += x1 * y2 - x2 * y1
    return abs(twice) / 2
