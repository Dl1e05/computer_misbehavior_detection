import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Payment
from app.domain.billing import Period, Plan


def payment(**overrides: object) -> Payment:
    values: dict[str, object] = {
        "checkout_session_id": "cs_test_1",
        "plan": Plan.START,
        "period": Period.MONTH,
        "cameras": 2,
        "organization": "KBTU",
        "amount_minor": 2_990_000,
        "currency": "kzt",
    } | overrides
    return Payment(**values)


async def test_a_checkout_session_is_recorded_once(db_session: AsyncSession) -> None:
    db_session.add(payment())
    await db_session.flush()

    db_session.add(payment())
    with pytest.raises(IntegrityError, match="uq_payments_checkout_session_id"):
        await db_session.flush()


@pytest.mark.parametrize(
    ("field", "value", "constraint"),
    [
        ("cameras", 0, "ck_payments_cameras_positive"),
        ("amount_minor", 0, "ck_payments_amount_positive"),
    ],
)
async def test_counts_must_be_positive(
    db_session: AsyncSession, field: str, value: int, constraint: str
) -> None:
    db_session.add(payment(**{field: value}))
    with pytest.raises(IntegrityError, match=constraint):
        await db_session.flush()


async def test_app_cannot_edit_a_payment(db_session: AsyncSession) -> None:
    # A payment is a fact Stripe reported; the database refuses an edit.
    db_session.add(payment())
    await db_session.flush()
    with pytest.raises(DBAPIError, match="permission denied for table payments"):
        await db_session.execute(text("UPDATE payments SET cameras = 3"))
