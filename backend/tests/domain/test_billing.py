import pytest

from app.domain.billing import (
    PLANS,
    Period,
    Plan,
    amount_minor,
    cameras_fit,
    price_kzt,
)


@pytest.mark.parametrize(
    ("plan", "month", "year"),
    [
        # The table in landing/BILLING.md.
        (Plan.START, 29_900, 304_980),
        (Plan.CAMPUS, 99_900, 1_018_980),
        (Plan.NETWORK, 249_900, 2_548_980),
    ],
)
def test_prices_match_the_pricing_table(plan: Plan, month: int, year: int) -> None:
    assert price_kzt(plan, Period.MONTH) == month
    assert price_kzt(plan, Period.YEAR) == year


def test_amount_is_in_tiyn() -> None:
    assert amount_minor(Plan.START, Period.MONTH) == 2_990_000


@pytest.mark.parametrize("plan", list(Plan))
def test_cameras_up_to_the_plan_limit_fit(plan: Plan) -> None:
    limit = PLANS[plan].max_cameras
    assert cameras_fit(plan, 1)
    assert cameras_fit(plan, limit)
    assert not cameras_fit(plan, limit + 1)
    assert not cameras_fit(plan, 0)


def test_every_plan_has_a_price_and_limit() -> None:
    assert set(PLANS) == set(Plan)
