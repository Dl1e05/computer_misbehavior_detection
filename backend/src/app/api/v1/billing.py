"""Landing payments (landing/BILLING.md): public, no login.

The pricing page is public, so are these endpoints; none of them reads
anything of the monitoring system. A purchase is recorded only from Stripe's
signed webhook.
"""

import logging
import re
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, EmailStr, Field, field_validator

from app.api.deps import SessionDep, SettingsDep
from app.api.errors import ApiError, not_found, validation_error
from app.domain.billing import Period, Plan, cameras_fit
from app.services.billing import (
    CheckoutNotFound,
    InvalidWebhookSignature,
    Order,
    PaymentProvider,
    PaymentProviderError,
    checkout_params,
    checkout_status,
    paid_order,
    record_payment,
)
from app.services.stripe_checkout import StripeCheckout

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/billing", tags=["billing"])

# Stripe's Checkout Session ids; anything else is not looked up.
CHECKOUT_ID = re.compile(r"^cs_(test|live)_[A-Za-z0-9]+$")


@lru_cache(maxsize=1)
def _stripe(api_key: str) -> StripeCheckout:
    # One client per key: it keeps its connections between requests.
    return StripeCheckout(api_key)


def payment_provider(settings: SettingsDep) -> PaymentProvider:
    if settings.stripe_secret_key is None:
        raise ApiError(503, "BILLING_NOT_CONFIGURED", "Payments are not configured.")
    return _stripe(settings.stripe_secret_key.get_secret_value())


ProviderDep = Annotated[PaymentProvider, Depends(payment_provider)]


class CheckoutIn(BaseModel):
    plan: Plan
    period: Period
    cameras: int = Field(ge=1)
    organization: str = Field(max_length=120)
    email: EmailStr = Field(max_length=254)

    @field_validator("organization")
    @classmethod
    def _organization_not_blank(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("organization is blank")
        return value


class CheckoutOut(BaseModel):
    # Stripe's payment page; the browser goes there.
    url: str


class CheckoutStatusOut(BaseModel):
    # Stripe's values: open, complete or expired; paid, unpaid or
    # no_payment_required.
    status: str | None
    payment_status: str | None
    plan: str | None
    period: Period | None
    amount: int | None  # whole tenge
    currency: str | None


class WebhookOut(BaseModel):
    received: Literal[True] = True


def _provider_failed(error: PaymentProviderError) -> ApiError:
    logger.warning("payment provider failed: %s", error)
    return ApiError(
        502, "PAYMENT_PROVIDER_ERROR", "The payment provider did not answer."
    )


@router.post("/checkout")
async def create_checkout(
    body: CheckoutIn, request: Request, settings: SettingsDep, provider: ProviderDep
) -> CheckoutOut:
    if not cameras_fit(body.plan, body.cameras):
        raise validation_error(["body.cameras"])
    base = (
        str(settings.public_base_url)
        if settings.public_base_url is not None
        else str(request.base_url)
    ).rstrip("/")
    order = Order(
        plan=body.plan,
        period=body.period,
        cameras=body.cameras,
        organization=body.organization,
        email=str(body.email),
    )
    params = checkout_params(
        order,
        # {CHECKOUT_SESSION_ID} is filled in by Stripe.
        success_url=(
            f"{base}/pricing.html?checkout=success&session_id={{CHECKOUT_SESSION_ID}}"
        ),
        cancel_url=f"{base}/pricing.html?checkout=cancel",
    )
    try:
        url = await provider.create_checkout(params)
    except PaymentProviderError as error:
        raise _provider_failed(error) from error
    return CheckoutOut(url=url)


@router.get("/checkout/{checkout_id}")
async def get_checkout(checkout_id: str, provider: ProviderDep) -> CheckoutStatusOut:
    """Informational only: access is granted by the webhook, not by this."""
    if not CHECKOUT_ID.match(checkout_id):
        raise not_found("Payment")
    try:
        checkout = await provider.get_checkout(checkout_id)
    except CheckoutNotFound as error:
        raise not_found("Payment") from error
    except PaymentProviderError as error:
        raise _provider_failed(error) from error
    status = checkout_status(checkout)
    return CheckoutStatusOut(
        status=status.status,
        payment_status=status.payment_status,
        plan=status.plan,
        period=status.period,
        amount=status.amount_kzt,
        currency=status.currency,
    )


@router.post("/stripe/webhook")
async def stripe_webhook(
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    provider: ProviderDep,
) -> WebhookOut:
    if settings.stripe_webhook_secret is None:
        raise ApiError(503, "BILLING_NOT_CONFIGURED", "Payments are not configured.")
    try:
        checkout = provider.checkout_from_webhook(
            await request.body(),
            request.headers.get("stripe-signature"),
            settings.stripe_webhook_secret.get_secret_value(),
        )
    except InvalidWebhookSignature as error:
        raise ApiError(
            400, "INVALID_SIGNATURE", "Webhook signature is invalid."
        ) from error
    if checkout is not None:
        payment = paid_order(checkout)
        if payment is not None and await record_payment(session, payment):
            await session.commit()
    return WebhookOut()
