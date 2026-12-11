from datetime import datetime

from sqlalchemy import CheckConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin
from app.domain.billing import Period, Plan


class Payment(Base, IdMixin):
    """A landing purchase Stripe confirmed as paid (landing/BILLING.md).

    Written only from the signed webhook, never from the buyer's return to
    the page. One row per Checkout Session: Stripe may deliver the same
    event more than once.
    """

    __tablename__ = "payments"
    __table_args__ = (
        CheckConstraint("cameras > 0", name="cameras_positive"),
        CheckConstraint("amount_minor > 0", name="amount_positive"),
    )

    checkout_session_id: Mapped[str] = mapped_column(unique=True)
    plan: Mapped[Plan]
    period: Mapped[Period]
    cameras: Mapped[int]
    organization: Mapped[str]
    # The address the buyer gave Stripe; Stripe may not return one.
    email: Mapped[str | None]
    # In the currency's minor unit (tiyn), as Stripe reports it.
    amount_minor: Mapped[int]
    currency: Mapped[str]
    payment_intent_id: Mapped[str | None]
    # When BE recorded the webhook, BE's clock.
    recorded_at: Mapped[datetime] = mapped_column(server_default=func.now())
