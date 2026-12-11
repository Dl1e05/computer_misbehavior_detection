import dataclasses
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Payment
from app.domain.billing import Period, Plan
from app.services.billing import (
    CheckoutSession,
    Order,
    checkout_params,
    checkout_status,
    paid_order,
    record_payment,
)

ORDER = Order(
    plan=Plan.CAMPUS,
    period=Period.YEAR,
    cameras=10,
    organization="KBTU",
    email="buyer@example.kz",
)

PAID = CheckoutSession(
    id="cs_test_1",
    status="complete",
    payment_status="paid",
    metadata={
        "plan": "campus",
        "period": "year",
        "cameras": "10",
        "organization": "KBTU",
    },
    amount_total=101_898_000,
    currency="kzt",
    email="buyer@example.kz",
    payment_intent_id="pi_1",
)


def params() -> dict[str, Any]:
    return checkout_params(ORDER, success_url="https://s", cancel_url="https://c")


def test_the_server_sets_the_amount_from_the_plan() -> None:
    (item,) = params()["line_items"]
    assert item["price_data"]["unit_amount"] == 101_898_000
    assert item["price_data"]["currency"] == "kzt"
    assert item["quantity"] == 1


def test_the_order_travels_in_metadata() -> None:
    expected = {
        "plan": "campus",
        "period": "year",
        "cameras": "10",
        "organization": "KBTU",
    }
    result = params()
    assert result["metadata"] == expected
    assert result["payment_intent_data"] == {"metadata": expected}


def test_checkout_is_a_one_time_payment_with_dynamic_methods() -> None:
    result = params()
    assert result["mode"] == "payment"
    assert result["customer_email"] == "buyer@example.kz"
    assert (result["success_url"], result["cancel_url"]) == ("https://s", "https://c")
    # Stripe picks the methods from the Dashboard settings.
    assert "payment_method_types" not in result


def test_the_status_shows_whole_tenge_and_the_plan_title() -> None:
    status = checkout_status(PAID)
    assert status.plan == "Campus"
    assert status.period is Period.YEAR
    assert status.amount_kzt == 1_018_980
    assert status.payment_status == "paid"


def test_the_status_survives_foreign_metadata() -> None:
    status = checkout_status(
        dataclasses.replace(PAID, metadata={"plan": "gold"}, amount_total=None)
    )
    assert (status.plan, status.period, status.amount_kzt) == (None, None, None)


def test_a_paid_checkout_becomes_a_payment() -> None:
    payment = paid_order(PAID)
    assert payment is not None
    assert payment.checkout_session_id == "cs_test_1"
    assert (payment.plan, payment.period, payment.cameras) == (
        Plan.CAMPUS,
        Period.YEAR,
        10,
    )
    assert payment.organization == "KBTU"
    assert payment.email == "buyer@example.kz"
    assert (payment.amount_minor, payment.currency) == (101_898_000, "kzt")
    assert payment.payment_intent_id == "pi_1"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"payment_status": "unpaid"}, id="not-paid-yet"),
        pytest.param({"amount_total": 100}, id="amount-mismatch"),
        pytest.param({"amount_total": None}, id="no-amount"),
        pytest.param({"currency": "usd"}, id="other-currency"),
        pytest.param({"metadata": {}}, id="no-metadata"),
        pytest.param({"metadata": PAID.metadata | {"plan": "gold"}}, id="unknown-plan"),
        pytest.param(
            {"metadata": PAID.metadata | {"period": "week"}}, id="unknown-period"
        ),
        pytest.param({"metadata": PAID.metadata | {"cameras": "-1"}}, id="bad-cameras"),
        pytest.param(
            {"metadata": PAID.metadata | {"organization": ""}}, id="no-organization"
        ),
    ],
)
def test_a_checkout_that_must_not_count_is_not_recorded(
    change: dict[str, object],
) -> None:
    assert paid_order(dataclasses.replace(PAID, **change)) is None  # type: ignore[arg-type]


def test_the_monthly_price_does_not_pass_for_a_year() -> None:
    # The buyer cannot pay a month's price and get a year.
    monthly = dataclasses.replace(PAID, amount_total=9_990_000)
    assert paid_order(monthly) is None


async def count(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(Payment)) or 0


async def test_a_payment_is_recorded_once(db_session: AsyncSession) -> None:
    first = paid_order(PAID)
    again = paid_order(PAID)
    assert first is not None and again is not None

    assert await record_payment(db_session, first) is True
    # Stripe delivers events at least once.
    assert await record_payment(db_session, again) is False
    assert await count(db_session) == 1


async def test_a_payment_without_optional_fields_is_recorded(
    db_session: AsyncSession,
) -> None:
    payment = paid_order(dataclasses.replace(PAID, email=None, payment_intent_id=None))
    assert payment is not None

    assert await record_payment(db_session, payment) is True

    saved = await db_session.scalar(select(Payment))
    assert saved is not None
    assert (saved.email, saved.payment_intent_id) == (None, None)
    assert saved.recorded_at is not None
