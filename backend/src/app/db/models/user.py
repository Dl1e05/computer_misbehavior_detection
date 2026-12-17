import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, ForeignKey, text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, EntityMixin
from app.domain.incident import Role


class User(EntityMixin, Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("failed_logins >= 0", name="failed_logins_not_negative"),
    )

    login: Mapped[str] = mapped_column(unique=True)
    password_hash: Mapped[str]
    role: Mapped[Role]
    active: Mapped[bool] = mapped_column(server_default=text("true"))
    # Failed logins in a row; reset by a successful login (SRS §14.1).
    failed_logins: Mapped[int] = mapped_column(server_default=text("0"))
    # Set after LOGIN_MAX_FAILURES failures; login is refused until then.
    locked_until: Mapped[datetime | None]


# The session token's HMAC-SHA256, as lowercase hex.
_HMAC_HEX = "token_hash ~ '^[0-9a-f]{64}$'"


class AuthSession(EntityMixin, Base):
    """One login: the client holds the token, the database only its HMAC."""

    __tablename__ = "auth_sessions"
    __table_args__ = (
        CheckConstraint(_HMAC_HEX, name="token_hash_sha256"),
        CheckConstraint("expires_at > created_at", name="expires_after_created"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    token_hash: Mapped[str] = mapped_column(unique=True)
    # Indexed for retention cleanup (OQ-17): a session is deleted some days
    # after it ended, by expiry or by logout.
    expires_at: Mapped[datetime] = mapped_column(index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(index=True)
