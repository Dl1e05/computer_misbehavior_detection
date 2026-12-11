"""Plans and prices of the landing's pricing page (landing/BILLING.md).

The server is the source of truth for amounts: the page shows the same
numbers, but what Stripe charges is computed here, never sent by the browser.
"""

from dataclasses import dataclass
from enum import StrEnum


class Plan(StrEnum):
    START = "start"
    CAMPUS = "campus"
    NETWORK = "network"


class Period(StrEnum):
    MONTH = "month"
    YEAR = "year"


@dataclass(frozen=True)
class PlanInfo:
    title: str
    monthly_kzt: int  # whole tenge
    max_cameras: int


# Must match `plans` in landing/pricing.html.
PLANS: dict[Plan, PlanInfo] = {
    Plan.START: PlanInfo("Start", 29_900, 4),
    Plan.CAMPUS: PlanInfo("Campus", 99_900, 16),
    Plan.NETWORK: PlanInfo("Network", 249_900, 48),
}

PERIOD_TITLES: dict[Period, str] = {
    Period.MONTH: "1 месяц",
    Period.YEAR: "1 год, предоплата -15%",
}

# KZT is a two-decimal currency in Stripe: amounts are sent in tiyn.
CURRENCY = "kzt"
MINOR_UNITS_PER_TENGE = 100
# A year paid in advance costs 12 months minus 15 %.
ANNUAL_DISCOUNT_PERCENT = 15


def price_kzt(plan: Plan, period: Period) -> int:
    """Whole tenge, the same formula as quoteAmount() in pricing.html."""
    monthly = PLANS[plan].monthly_kzt
    if period is Period.MONTH:
        return monthly
    # Integer math, rounded half up: no float error in a price.
    hundredths = monthly * 12 * (100 - ANNUAL_DISCOUNT_PERCENT)
    return (hundredths + 50) // 100


def amount_minor(plan: Plan, period: Period) -> int:
    """What Stripe charges, in tiyn."""
    return price_kzt(plan, period) * MINOR_UNITS_PER_TENGE


def cameras_fit(plan: Plan, cameras: int) -> bool:
    return 1 <= cameras <= PLANS[plan].max_cameras
