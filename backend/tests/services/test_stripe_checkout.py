"""The Stripe adapter's webhook side, with real signatures and no network."""

from collections.abc import Callable

import pytest

from app.services.billing import InvalidWebhookSignature
from app.services.stripe_checkout import StripeCheckout

SECRET = "whsec_test_0123456789abcdef"  # STRIPE_WEBHOOK_SECRET in conftest
StripeEvent = Callable[..., tuple[bytes, str]]


@pytest.fixture
def stripe() -> StripeCheckout:
    return StripeCheckout("sk_test_not_used")


def test_a_paid_checkout_is_read(
    stripe: StripeCheckout, stripe_event: StripeEvent
) -> None:
    payload, signature = stripe_event()

    checkout = stripe.checkout_from_webhook(payload, signature, SECRET)

    assert checkout is not None
    assert checkout.id == "cs_test_a1B2c3"
    assert checkout.payment_status == "paid"
    assert checkout.amount_total == 2_990_000
    assert checkout.currency == "kzt"
    assert checkout.metadata == {
        "plan": "start",
        "period": "month",
        "cameras": "3",
        "organization": "KBTU",
    }
    # What the buyer typed on Stripe's page wins over the form's address.
    assert checkout.email == "buyer@example.kz"
    assert checkout.payment_intent_id == "pi_test_1"


def test_the_form_email_is_used_when_stripe_has_none(
    stripe: StripeCheckout, stripe_event: StripeEvent
) -> None:
    payload, signature = stripe_event(customer_details=None)

    checkout = stripe.checkout_from_webhook(payload, signature, SECRET)

    assert checkout is not None
    assert checkout.email == "form@example.kz"


def test_an_expanded_payment_intent_gives_no_id(
    stripe: StripeCheckout, stripe_event: StripeEvent
) -> None:
    payload, signature = stripe_event(payment_intent={"id": "pi_x"})

    checkout = stripe.checkout_from_webhook(payload, signature, SECRET)

    assert checkout is not None
    assert checkout.payment_intent_id is None


def test_async_payment_success_counts(
    stripe: StripeCheckout, stripe_event: StripeEvent
) -> None:
    payload, signature = stripe_event("checkout.session.async_payment_succeeded")

    assert stripe.checkout_from_webhook(payload, signature, SECRET) is not None


def test_other_events_are_ignored(
    stripe: StripeCheckout, stripe_event: StripeEvent
) -> None:
    payload, signature = stripe_event("checkout.session.expired")

    assert stripe.checkout_from_webhook(payload, signature, SECRET) is None


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(lambda p, s: (p, s.replace("v1=", "v1=0")), id="bad-signature"),
        pytest.param(lambda p, s: (p + b" ", s), id="changed-payload"),
        pytest.param(lambda p, s: (p, None), id="no-header"),
    ],
)
def test_an_unsigned_or_changed_event_is_refused(
    stripe: StripeCheckout,
    stripe_event: StripeEvent,
    tamper: Callable[[bytes, str], tuple[bytes, str | None]],
) -> None:
    payload, signature = tamper(*stripe_event())

    with pytest.raises(InvalidWebhookSignature):
        stripe.checkout_from_webhook(payload, signature, SECRET)


def test_an_event_signed_with_another_secret_is_refused(
    stripe: StripeCheckout, stripe_event: StripeEvent
) -> None:
    payload, signature = stripe_event(secret="whsec_someone_else")

    with pytest.raises(InvalidWebhookSignature):
        stripe.checkout_from_webhook(payload, signature, SECRET)
