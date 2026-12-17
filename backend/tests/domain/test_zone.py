"""Which zone polygons are usable (SRS §8.3)."""

import math

import pytest

from app.domain.zone import MAX_POINTS, polygon_valid

SQUARE = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]


def circle(points: int) -> list[list[float]]:
    return [
        [
            0.5 + 0.4 * math.cos(2 * math.pi * i / points),
            0.5 + 0.4 * math.sin(2 * math.pi * i / points),
        ]
        for i in range(points)
    ]


@pytest.mark.parametrize(
    "polygon",
    [
        pytest.param(SQUARE, id="square"),
        pytest.param([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], id="triangle to the edges"),
        pytest.param(SQUARE[::-1], id="drawn the other way round"),
        pytest.param(circle(MAX_POINTS), id="the most points"),
        pytest.param([[0, 0], [1, 0], [1, 1]], id="whole numbers"),
    ],
)
def test_usable(polygon: list[list[float]]) -> None:
    assert polygon_valid(polygon)


@pytest.mark.parametrize(
    "polygon",
    [
        pytest.param(SQUARE[:2], id="two points"),
        pytest.param(circle(MAX_POINTS + 1), id="too many points"),
        pytest.param([[0.1, 0.1], [1.01, 0.1], [0.5, 0.8]], id="x above 1"),
        pytest.param([[0.1, -0.1], [0.9, 0.1], [0.5, 0.8]], id="y below 0"),
        pytest.param([[0.1, math.nan], [0.9, 0.1], [0.5, 0.8]], id="NaN"),
        pytest.param([[0.1, math.inf], [0.9, 0.1], [0.5, 0.8]], id="Infinity"),
        pytest.param([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]], id="all on one line"),
        pytest.param([[0.3, 0.3]] * 4, id="one point repeated"),
        pytest.param([[0.1, 0.1], [0.1001, 0.1], [0.1, 0.1001]], id="too small"),
        pytest.param([[0.1, 0.1, 0.1], [0.9, 0.1], [0.5, 0.8]], id="three numbers"),
    ],
)
def test_not_usable(polygon: list[list[float]]) -> None:
    assert not polygon_valid(polygon)
