"""Stripe as the PaymentProvider of services/billing.py.

Only translation lives here: Stripe objects and errors in, BE's types out.
The Stripe client is synchronous, so its network calls run in a thread and
do not block the event loop.
"""

import asyncio
from typing import Any

import stripe

from app.services.billing import (
    PAID_EVENT_TYPES,
    CheckoutNotFound,
    CheckoutSession,
    InvalidWebhookSignature,
    PaymentProviderError,
)


class StripeCheckout:
    def __init__(self, api_key: str) -> None:
        self._client = stripe.StripeClient(api_key)

    async def create_checkout(self, params: dict[str, Any]) -> str:
        try:
            session = await asyncio.to_thread(
                self._client.v1.checkout.sessions.create,
                params,  # type: ignore[arg-type]  # a plain dict of the documented fields
            )
        except stripe.StripeError as error:
            raise PaymentProviderError(_describe(error)) from error
        if session.url is None:
            raise PaymentProviderError(f"checkout {session.id} has no payment page")
        return session.url

    async def get_checkout(self, checkout_id: str) -> CheckoutSession:
        try:
            session = await asyncio.to_thread(
                self._client.v1.checkout.sessions.retrieve, checkout_id
            )
        except stripe.InvalidRequestError as error:
            raise CheckoutNotFound(checkout_id) from error
        except stripe.StripeError as error:
            raise PaymentProviderError(_describe(error)) from error
        return _checkout(session)

    def checkout_from_webhook(
        self, payload: bytes, signature: str | None, secret: str
    ) -> CheckoutSession | None:
        try:
            event = self._client.construct_event(payload, signature, secret)
        except (ValueError, stripe.SignatureVerificationError) as error:
            raise InvalidWebhookSignature from error
        if event.type not in PAID_EVENT_TYPES:
            return None
        session: stripe.checkout.Session = event.data.object  # type: ignore[assignment]
        return _checkout(session)


def _checkout(session: stripe.checkout.Session) -> CheckoutSession:
    details = session.customer_details
    intent = session.payment_intent
    metadata = session.metadata.to_dict() if session.metadata is not None else {}
    return CheckoutSession(
        id=session.id,
        status=session.status,
        payment_status=session.payment_status,
        metadata={str(key): str(value) for key, value in metadata.items()},
        amount_total=session.amount_total,
        currency=session.currency,
        email=(details.email if details is not None else None)
        or session.customer_email,
        # An id unless the request asked Stripe to expand it into an object.
        payment_intent_id=intent if isinstance(intent, str) else None,
    )


def _describe(error: stripe.StripeError) -> str:
    # Stripe's own text and request id: no keys, no card data.
    return f"{type(error).__name__}: {error.user_message or error} ({error.request_id})"
