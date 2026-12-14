"""Decision rules R1-R3 (SRS §11.4)."""

import uuid

import pytest

from app.domain.identification import (
    Decision,
    IdentificationStatus,
    Match,
    decide,
)

# Values exact in binary, so "exactly margin apart" means exactly that.
THRESHOLD = 0.5
MARGIN = 0.125


def matches(*scores: float) -> list[Match]:
    return [Match(person_id=uuid.uuid4(), score=score) for score in scores]


def run(found: list[Match], margin: float = MARGIN) -> Decision:
    return decide(found, threshold=THRESHOLD, margin=margin)


@pytest.mark.parametrize(
    "scores",
    [
        pytest.param((), id="empty-face-db"),
        pytest.param((0.25,), id="one-below"),
        pytest.param((0.4375, 0.375), id="all-below-but-close"),
    ],
)
def test_r1_nobody_close_enough(scores: tuple[float, ...]) -> None:
    assert run(matches(*scores)) == Decision(IdentificationStatus.NO_MATCH)


@pytest.mark.parametrize(
    "scores",
    [
        pytest.param((0.75,), id="alone"),
        pytest.param((0.5,), id="at-the-threshold"),
        pytest.param((0.75, 0.25), id="next-far-below"),
        pytest.param((0.625, 0.5 - 2**-10), id="next-below-and-a-margin-behind"),
        # "At least M_margin better": exactly MARGIN behind is clear.
        pytest.param((0.5625, 0.4375), id="next-exactly-a-margin-behind"),
    ],
)
def test_r2_one_clear_candidate(scores: tuple[float, ...]) -> None:
    found = matches(*scores)

    assert run(found) == Decision(
        IdentificationStatus.CANDIDATE_PRESENTED, candidate=found[0]
    )


@pytest.mark.parametrize(
    ("scores", "close"),
    [
        pytest.param((0.875, 0.5), 2, id="two-above-far-apart"),
        pytest.param((0.5625, 0.453125), 2, id="next-below-but-within-margin"),
        pytest.param((0.75, 0.75), 2, id="tie"),
        pytest.param((0.9, 0.8, 0.7, 0.1), 3, id="three-above"),
        pytest.param((0.5, 0.4375, 0.4), 3, id="two-within-margin-below"),
    ],
)
def test_r3_several_close_names_nobody(scores: tuple[float, ...], close: int) -> None:
    # BE-FR-41: no candidate, only how many were too close.
    assert run(matches(*scores)) == Decision(
        IdentificationStatus.AMBIGUOUS, close_matches=close
    )


def test_without_a_margin_only_the_threshold_counts() -> None:
    found = matches(0.75, 0.4999)

    assert run(found, margin=0) == Decision(
        IdentificationStatus.CANDIDATE_PRESENTED, candidate=found[0]
    )


def test_matches_must_be_best_first() -> None:
    with pytest.raises(ValueError, match="best first"):
        run(matches(0.5, 0.75))
