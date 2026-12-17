"""Landing purchases through Stripe Checkout (landing/BILLING.md).

The flow: the pricing page asks for a Checkout Session and sends the buyer
to Stripe's page; card data never reaches BE. A purchase counts as paid only
when Stripe's signed webhook says so and its amount and currency match the
plan; the buyer's return to the page only shows a status.

The provider (Stripe) sits behind PaymentProvider, so everything here is
tested without the network.
"""

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Payment
from app.domain.billing import (
    CURRENCY,
    MINOR_UNITS_PER_TENGE,
    PERIOD_TITLES,
    PLANS,
    Period,
    Plan,
    amount_minor,
)

logger = logging.getLogger(__name__)

# Webhook events that can mean "paid". Card payments are paid at
# completed; delayed methods (bank transfers) later, at async_payment_succeeded.
PAID_EVENT_TYPES = frozenset(
    {"checkout.session.completed", "checkout.session.async_payment_succeeded"}
)


@dataclass(frozen=True)
class Order:
    plan: Plan
    period: Period
    cameras: int
    organization: str
    email: str


@dataclass(frozen=True)
class CheckoutSession:
    """What BE needs of a Stripe Checkout Session."""

    id: str
    status: str | None
    payment_status: str | None
    metadata: dict[str, str]
    amount_total: int | None  # minor units
    currency: str | None
    email: str | None
    payment_intent_id: str | None


class PaymentProviderError(Exception):
    """The provider failed or refused; the message is safe to log."""


class CheckoutNotFound(Exception):
    pass


class InvalidWebhookSignature(Exception):
    pass


class PaymentProvider(Protocol):
    async def create_checkout(self, params: dict[str, Any]) -> str:
        """Creates a Checkout Session; gives the URL of its payment page."""
        ...

    async def get_checkout(self, checkout_id: str) -> CheckoutSession: ...

    def checkout_from_webhook(
        self, payload: bytes, signature: str | None, secret: str
    ) -> CheckoutSession | None:
        """The session of a verified checkout event; None for other events."""
        ...


def checkout_params(
    order: Order, *, success_url: str, cancel_url: str
) -> dict[str, Any]:
    """Stripe's parameters for this order. The amount comes from the plan."""
    plan = PLANS[order.plan]
    metadata = {
        "plan": order.plan.value,
        "period": order.period.value,
        "cameras": str(order.cameras),
        "organization": order.organization,
    }
    return {
        "mode": "payment",
        "locale": "ru",
        "customer_email": order.email,
        "line_items": [
            {
                "quantity": 1,
                "price_data": {
                    "currency": CURRENCY,
                    "unit_amount": amount_minor(order.plan, order.period),
                    "product_data": {
                        "name": (
                            f"Crimetor {plan.title}, {PERIOD_TITLES[order.period]}"
                        ),
                        "description": (
                            f"{order.organization}. "
                            f"Камер: {order.cameras} из {plan.max_cameras}."
                        ),
                    },
                },
            }
        ],
        # On the session for the webhook, on the payment for the Dashboard.
        "metadata": metadata,
        "payment_intent_data": {"metadata": metadata},
        "success_url": success_url,
        "cancel_url": cancel_url,
    }


@dataclass(frozen=True)
class CheckoutStatus:
    """What the pricing page shows after Stripe sends the buyer back."""

    status: str | None
    payment_status: str | None
    plan: str | None  # the plan's title
    period: Period | None
    amount_kzt: int | None  # whole tenge
    currency: str | None


def checkout_status(checkout: CheckoutSession) -> CheckoutStatus:
    plan = _enum_or_none(Plan, checkout.metadata.get("plan"))
    total = checkout.amount_total
    return CheckoutStatus(
        status=checkout.status,
        payment_status=checkout.payment_status,
        plan=PLANS[plan].title if plan is not None else None,
        period=_enum_or_none(Period, checkout.metadata.get("period")),
        amount_kzt=total // MINOR_UNITS_PER_TENGE if total is not None else None,
        currency=checkout.currency,
    )


def paid_order(checkout: CheckoutSession) -> Payment | None:
    """The payment to record, or None if this session must not count.

    Not paid yet, metadata BE did not write, or an amount or currency that
    does not match the plan: nothing is recorded. The webhook still answers
    200, so Stripe does not resend an event that will never be recorded.
    """
    if checkout.payment_status != "paid":
        logger.info("checkout %s completed, payment pending", checkout.id)
        return None
    meta = checkout.metadata
    plan = _enum_or_none(Plan, meta.get("plan"))
    period = _enum_or_none(Period, meta.get("period"))
    cameras = meta.get("cameras", "")
    organization = meta.get("organization")
    if plan is None or period is None or not cameras.isdigit() or not organization:
        logger.error("checkout %s has unexpected metadata, not recorded", checkout.id)
        return None
    expected = amount_minor(plan, period)
    if checkout.amount_total != expected or checkout.currency != CURRENCY:
        logger.error(
            "checkout %s amount mismatch: got %s %s, expected %s %s; not recorded",
            checkout.id,
            checkout.amount_total,
            checkout.currency,
            expected,
            CURRENCY,
        )
        return None
    return Payment(
        checkout_session_id=checkout.id,
        plan=plan,
        period=period,
        cameras=int(cameras),
        organization=organization,
        email=checkout.email,
        amount_minor=expected,
        currency=CURRENCY,
        payment_intent_id=checkout.payment_intent_id,
    )


async def record_payment(session: AsyncSession, payment: Payment) -> bool:
    """Saves the payment once; False if this session was already recorded
    (Stripe delivers an event at least once). The caller commits."""
    values = {
        column.key: getattr(payment, column.key)
        for column in Payment.__table__.columns
        if getattr(payment, column.key, None) is not None
    }
    inserted = await session.scalar(
        insert(Payment)
        .values(values)
        .on_conflict_do_nothing(index_elements=[Payment.checkout_session_id])
        .returning(Payment.id)
    )
    if inserted is not None:
        # No organization or email in the log: the table has them.
        logger.info(
            "payment recorded: checkout %s, %s/%s",
            payment.checkout_session_id,
            payment.plan.value,
            payment.period.value,
        )
    return inserted is not None


def _enum_or_none[E: (Plan, Period)](kind: type[E], value: str | None) -> E | None:
    try:
        return kind(value) if value is not None else None
    except ValueError:
        return None
