"""Face vector rules (ML contract: 512 values, length 1 ± 0.01)."""

import math

import pytest

from app.domain.face import EMBEDDING_DIM, vector_problem


def along_first_axis(first: float) -> list[float]:
    return [first] + [0.0] * (EMBEDDING_DIM - 1)


def spread(length: float) -> list[float]:
    value = length / math.sqrt(EMBEDDING_DIM)
    return [value] * EMBEDDING_DIM


@pytest.mark.parametrize(
    "vector",
    [
        pytest.param(along_first_axis(1.0), id="unit"),
        pytest.param(spread(1.0), id="spread"),
        pytest.param(along_first_axis(-1.0), id="negative"),
        pytest.param(along_first_axis(1.0099), id="just-long"),
        pytest.param(along_first_axis(0.9901), id="just-short"),
        # Above 1.01 as a Python float, exactly 1.01 once stored as a 4-byte
        # float: the table accepts it, so the app must too.
        pytest.param(along_first_axis(1.0100000001), id="rounds-to-edge"),
    ],
)
def test_usable_vector(vector: list[float]) -> None:
    assert vector_problem(vector) is None


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        pytest.param([1.0] + [0.0] * 510, "512 values, not 511", id="511"),
        pytest.param(along_first_axis(1.0) + [0.0], "not 513", id="513"),
        pytest.param([], "not 0", id="empty"),
        pytest.param(along_first_axis(1.0101), "length 1", id="long"),
        pytest.param(along_first_axis(0.9899), "length 1", id="short"),
        pytest.param([0.0] * EMBEDDING_DIM, "length 1", id="zero"),
        pytest.param(spread(2.0), "length 1", id="spread-long"),
        pytest.param(along_first_axis(math.nan), "finite", id="nan"),
        pytest.param(along_first_axis(math.inf), "finite", id="inf"),
        # Too big for a 4-byte float: stored it would be infinite.
        pytest.param(along_first_axis(1e40), "finite", id="overflow"),
    ],
)
def test_unusable_vector(vector: list[float], message: str) -> None:
    problem = vector_problem(vector)

    assert problem is not None
    assert message in problem
