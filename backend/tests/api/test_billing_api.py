"""Landing payments API. Stripe's network calls are replaced by a fake; the
webhook runs the real Stripe signature check (see stripe_event in conftest).
"""

from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.billing import payment_provider
from app.config import get_settings
from app.db.models import Payment
from app.db.session import get_session
from app.main import create_app
from app.services.billing import (
    CheckoutNotFound,
    CheckoutSession,
    PaymentProviderError,
)

StripeEvent = Callable[..., tuple[bytes, str]]
WEBHOOK_SECRET = "whsec_test_0123456789abcdef"  # STRIPE_WEBHOOK_SECRET in conftest

ORDER = {
    "plan": "campus",
    "period": "month",
    "cameras": 10,
    "organization": "  Kazakh-British   University ",
    "email": "buyer@example.kz",
}


class FakeStripe:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.sessions: dict[str, CheckoutSession] = {}
        self.looked_up: list[str] = []
        self.fail = False

    async def create_checkout(self, params: dict[str, Any]) -> str:
        if self.fail:
            raise PaymentProviderError("APIConnectionError: down (req_1)")
        self.created.append(params)
        return "https://checkout.stripe.com/c/pay/cs_test_new"

    async def get_checkout(self, checkout_id: str) -> CheckoutSession:
        self.looked_up.append(checkout_id)
        if self.fail:
            raise PaymentProviderError("APIConnectionError: down (req_1)")
        if checkout_id not in self.sessions:
            raise CheckoutNotFound(checkout_id)
        return self.sessions[checkout_id]

    def checkout_from_webhook(
        self, payload: bytes, signature: str | None, secret: str
    ) -> CheckoutSession | None:
        raise AssertionError("webhook tests use the real Stripe adapter")


@pytest.fixture
def fake() -> FakeStripe:
    return FakeStripe()


@pytest.fixture
async def billing_client(
    db_session: AsyncSession, fake: FakeStripe
) -> AsyncIterator[AsyncClient]:
    app = create_app()

    async def test_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = test_session
    app.dependency_overrides[payment_provider] = lambda: fake
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://shop.test"
    ) as client:
        yield client


@pytest.fixture
def stripe_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_not_used")
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", WEBHOOK_SECRET)
    get_settings.cache_clear()


# Checkout


async def test_checkout_gives_stripes_payment_page(
    billing_client: AsyncClient, fake: FakeStripe
) -> None:
    response = await billing_client.post("/api/v1/billing/checkout", json=ORDER)

    assert response.status_code == 200
    assert response.json() == {"url": "https://checkout.stripe.com/c/pay/cs_test_new"}
    (params,) = fake.created
    assert params["line_items"][0]["price_data"]["unit_amount"] == 9_990_000
    # Spaces in the organization are tidied before Stripe sees it.
    assert params["metadata"]["organization"] == "Kazakh-British University"
    assert params["success_url"] == (
        "http://shop.test/pricing.html?checkout=success"
        "&session_id={CHECKOUT_SESSION_ID}"
    )
    assert params["cancel_url"] == "http://shop.test/pricing.html?checkout=cancel"


async def test_the_public_address_is_used_when_set(
    billing_client: AsyncClient, fake: FakeStripe, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://crimetor.example/")
    get_settings.cache_clear()

    await billing_client.post("/api/v1/billing/checkout", json=ORDER)

    assert fake.created[0]["cancel_url"] == (
        "https://crimetor.example/pricing.html?checkout=cancel"
    )


async def test_the_browser_cannot_set_the_amount(
    billing_client: AsyncClient, fake: FakeStripe
) -> None:
    response = await billing_client.post(
        "/api/v1/billing/checkout", json=ORDER | {"amount": 1}
    )

    assert response.status_code == 200
    assert fake.created[0]["line_items"][0]["price_data"]["unit_amount"] == 9_990_000


@pytest.mark.parametrize(
    ("change", "field"),
    [
        pytest.param({"cameras": 17}, "body.cameras", id="over-plan-limit"),
        pytest.param({"cameras": 0}, "body.cameras", id="no-cameras"),
        pytest.param({"plan": "gold"}, "body.plan", id="unknown-plan"),
        pytest.param({"period": "week"}, "body.period", id="unknown-period"),
        pytest.param({"email": "not-an-email"}, "body.email", id="bad-email"),
        pytest.param({"organization": "   "}, "body.organization", id="blank-org"),
        pytest.param({"organization": "x" * 121}, "body.organization", id="long-org"),
    ],
)
async def test_a_bad_order_is_refused_without_calling_stripe(
    billing_client: AsyncClient,
    fake: FakeStripe,
    change: dict[str, object],
    field: str,
) -> None:
    response = await billing_client.post(
        "/api/v1/billing/checkout", json=ORDER | change
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["details"]["fields"] == [field]
    assert fake.created == []


async def test_stripe_failing_gives_502(
    billing_client: AsyncClient, fake: FakeStripe
) -> None:
    fake.fail = True

    response = await billing_client.post("/api/v1/billing/checkout", json=ORDER)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "PAYMENT_PROVIDER_ERROR"


async def test_without_a_stripe_key_payments_are_off(client: AsyncClient) -> None:
    # The plain client: the real provider dependency, no STRIPE_SECRET_KEY.
    response = await client.post("/api/v1/billing/checkout", json=ORDER)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "BILLING_NOT_CONFIGURED"


# Status after Stripe sends the buyer back


async def test_the_status_of_a_paid_checkout(
    billing_client: AsyncClient, fake: FakeStripe
) -> None:
    fake.sessions["cs_test_paid1"] = CheckoutSession(
        id="cs_test_paid1",
        status="complete",
        payment_status="paid",
        metadata={"plan": "start", "period": "year"},
        amount_total=30_498_000,
        currency="kzt",
        email=None,
        payment_intent_id=None,
    )

    response = await billing_client.get("/api/v1/billing/checkout/cs_test_paid1")

    assert response.status_code == 200
    assert response.json() == {
        "status": "complete",
        "payment_status": "paid",
        "plan": "Start",
        "period": "year",
        "amount": 304_980,
        "currency": "kzt",
    }


async def test_an_unknown_checkout_is_404(billing_client: AsyncClient) -> None:
    response = await billing_client.get("/api/v1/billing/checkout/cs_test_unknown")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


@pytest.mark.parametrize(
    "checkout_id",
    [
        pytest.param("pi_test_1", id="not-a-checkout-id"),
        pytest.param("cs_test_a-b", id="bad-characters"),
        pytest.param("cs_other_abc", id="bad-mode"),
    ],
)
async def test_what_is_not_a_checkout_id_is_not_sent_to_stripe(
    billing_client: AsyncClient, fake: FakeStripe, checkout_id: str
) -> None:
    response = await billing_client.get(f"/api/v1/billing/checkout/{checkout_id}")

    assert response.status_code == 404
    assert fake.looked_up == []


async def test_the_status_when_stripe_fails_is_502(
    billing_client: AsyncClient, fake: FakeStripe
) -> None:
    fake.fail = True

    response = await billing_client.get("/api/v1/billing/checkout/cs_test_x1")

    assert response.status_code == 502


# Webhook: the real Stripe adapter and signature check


async def payments(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(Payment)) or 0


async def post_event(client: AsyncClient, payload: bytes, signature: str | None) -> Any:
    headers = {"Content-Type": "application/json"}
    if signature is not None:
        headers["Stripe-Signature"] = signature
    return await client.post(
        "/api/v1/billing/stripe/webhook", content=payload, headers=headers
    )


@pytest.mark.usefixtures("stripe_configured")
async def test_a_paid_checkout_is_recorded_once(
    client: AsyncClient, db_session: AsyncSession, stripe_event: StripeEvent
) -> None:
    payload, signature = stripe_event()

    first = await post_event(client, payload, signature)
    again = await post_event(client, payload, signature)

    assert (first.status_code, again.status_code) == (200, 200)
    assert first.json() == {"received": True}
    assert await payments(db_session) == 1
    saved = await db_session.scalar(select(Payment))
    assert saved is not None
    assert saved.checkout_session_id == "cs_test_a1B2c3"
    assert saved.organization == "KBTU"


@pytest.mark.usefixtures("stripe_configured")
@pytest.mark.parametrize(
    ("event_type", "change"),
    [
        pytest.param("checkout.session.completed", {"payment_status": "unpaid"}),
        pytest.param("checkout.session.completed", {"amount_total": 100}),
        pytest.param("checkout.session.expired", {}),
    ],
    ids=["not-paid", "wrong-amount", "other-event"],
)
async def test_an_event_that_must_not_count_is_acknowledged_only(
    client: AsyncClient,
    db_session: AsyncSession,
    stripe_event: StripeEvent,
    event_type: str,
    change: dict[str, object],
) -> None:
    # 200 all the same: Stripe would otherwise resend it for days.
    response = await post_event(client, *stripe_event(event_type, **change))

    assert response.status_code == 200
    assert await payments(db_session) == 0


@pytest.mark.usefixtures("stripe_configured")
async def test_a_forged_event_is_refused(
    client: AsyncClient, db_session: AsyncSession, stripe_event: StripeEvent
) -> None:
    payload, _ = stripe_event()
    _, forged = stripe_event(secret="whsec_attacker")

    for signature in (forged, None):
        response = await post_event(client, payload, signature)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "INVALID_SIGNATURE"
    assert await payments(db_session) == 0


async def test_without_a_webhook_secret_the_webhook_is_off(
    client: AsyncClient, stripe_event: StripeEvent, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_not_used")
    get_settings.cache_clear()

    response = await post_event(client, *stripe_event())

    assert response.status_code == 503
