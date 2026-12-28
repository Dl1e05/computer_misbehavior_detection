from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

from app.domain.face import EMBEDDING_DIM

STAND_PREFIX = "stand_"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="forbid",
        # Never echo rejected values (e.g. a too-short key) into error messages.
        hide_input_in_errors=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _skip_stand_keys(cls, data: Any) -> Any:
        # The stand's compose file (compose.yaml) reads its own STAND_* keys
        # from the same .env; they are not the app's. Any other unknown key
        # still stops the app (extra="forbid"), so a typo is never ignored;
        # and a real setting named stand_* would still be read.
        if isinstance(data, dict):
            return {
                key: value
                for key, value in data.items()
                if str(key).lower() in cls.model_fields
                or not str(key).lower().startswith(STAND_PREFIX)
            }
        return data

    # Timers, in seconds
    timer_suspicion_seconds: PositiveInt = 10
    timer_escalation_seconds: PositiveInt = 30
    # BE-FR-35 (OQ-09): escalate again while the incident is still NEW and
    # no Head of Security acknowledged it. 0 = off, the spec's default: one
    # escalation per incident.
    escalation_repeat_seconds: int = Field(default=0, ge=0)
    # Levels in all, the first one included; the last one is not repeated.
    escalation_max_level: int = Field(default=3, ge=1, le=10)
    repeat_window_seconds: PositiveInt = 60
    clip_pre_roll_seconds: int = Field(default=5, ge=0)
    clip_post_roll_seconds: int = Field(default=5, ge=0)
    clock_skew_warn_seconds: int = Field(default=2, ge=0)
    # V9: an event further in the future than this is rejected; smaller skew
    # is only a warning (V10). Proposed value, the SRS sets none.
    event_max_future_seconds: PositiveInt = 60
    signed_link_ttl_seconds: PositiveInt = 60
    # An ML node with no heartbeat for longer than this is lost (SRS §15 F1).
    # ML sends one every 5 s; at least two of them may be missed before
    # analytics shows as lost, since QoS 0 heartbeats can be dropped.
    ml_heartbeat_timeout_seconds: int = Field(default=15, ge=10)

    # Identification
    # Persons compared per search (§11.2, proposed K = 5). At least 2: with
    # one, two close matches (R3) could never be seen.
    ident_top_k: int = Field(default=5, ge=2, le=50)
    # Similarity (1 - cosine distance) a person needs to be a match, and how
    # far ahead of the next one a single match must be (§11.4). Placeholders
    # until OQ-06 is measured on FAR/FRR (ТЗ §15.2).
    ident_match_threshold: float = Field(default=0.5, gt=0, le=1)
    ident_margin: float = Field(default=0.05, ge=0, le=1)
    # Length of a face embedding (InsightFace: 512, ML contract). Must match
    # the face_embeddings column (see _embedding_dim_matches_schema).
    embedding_dim: PositiveInt = EMBEDDING_DIM
    # The face model the Face DB vectors were made with (§11.6). A vector of
    # another model is refused: comparing across models is meaningless, and
    # switching needs the migration procedure (OQ-20).
    face_db_model_version: str = Field(
        default="insightface-buffalo_l-1.0", min_length=1, pattern=r"\S"
    )
    # How long a face message waits for its event (ML contract: 30-60 s).
    # It is biometric data, so it is kept no longer than that.
    face_hold_seconds: int = Field(default=60, ge=1, le=300)

    # Event processing
    event_ack_mode: Literal["after_commit"] = "after_commit"

    # Retention, in days (OQ-17): demo periods until the legal review sets
    # real ones (ТЗ §13.3). The timer worker deletes older rows. Audit
    # entries and incidents are never deleted (OQ-24).
    # A processed event id must outlive any redelivery of its event (SRS
    # §6.4). The broker keeps queued events for as long as the event worker
    # is down, so this is also the longest outage after which a redelivered
    # event is still known.
    retention_processed_events_days: PositiveInt = 7
    retention_dead_letters_days: PositiveInt = 30
    # At least the day diagnostics shows (BE-FR-29): PositiveInt is enough.
    retention_clock_skew_days: PositiveInt = 7
    retention_notifications_days: PositiveInt = 30
    # Counted from the session's end: its expiry, or its logout.
    retention_sessions_days: PositiveInt = 7
    # Participants' face vectors (biometric, SRS §14.6). Never deleted while
    # their identification search may still run; the result stays.
    retention_participant_embeddings_days: PositiveInt = 7
    # Clips, counted from the end of their window; false alarms too (their
    # use for retraining has no export yet, BE-FR-56). The archive worker
    # deletes the file and keeps the record as deleted (§13.10).
    retention_clips_days: PositiveInt = 30

    # Database connection. DB_USER is the limited app login (member of the
    # app_runtime role); it must not own the schema (BE-FR-75).
    db_host: str
    db_port: int = Field(ge=1, le=65535)
    db_user: str
    db_name: str
    db_password: SecretStr
    # Schema owner, used only by Alembic (migrations/env.py). Optional: the
    # running app does not need, and should not get, the owner password.
    db_migration_user: str | None = None
    db_migration_password: SecretStr | None = None

    # MQTT connection
    mqtt_host: str
    mqtt_port: int = Field(ge=1, le=65535)
    mqtt_username: str
    mqtt_password: SecretStr
    # Fixed, so the broker keeps this subscriber's persistent session (and
    # its messages) while the event worker is down. Only one worker may use it:
    # a second connection with the same id disconnects the first.
    mqtt_client_id: str = Field(default="be-events", min_length=1)

    # Media server (MediaMTX, OQ-18). It records every camera path (the path
    # is the camera code) into a short ring buffer; the archive worker copies
    # clips out of it through the playback API, and asks the control API
    # whether it runs. One login for both.
    media_server_host: str
    media_playback_port: int = Field(ge=1, le=65535)
    media_api_port: int = Field(ge=1, le=65535)
    media_server_user: str
    media_server_password: SecretStr

    # Clip storage (MinIO, OQ-15): one private bucket. The app's login may
    # only read, write and delete in it (minio/clips-policy.json).
    clip_storage_host: str
    clip_storage_port: int = Field(ge=1, le=65535)
    clip_storage_access_key: str = Field(min_length=3)
    # MinIO refuses shorter secret keys.
    clip_storage_secret_key: SecretStr = Field(min_length=8)
    # MinIO's root login: compose creates the bucket and the app's login
    # with it. Optional, like the schema owner: the app never uses it.
    clip_storage_admin_user: str | None = None
    clip_storage_admin_password: SecretStr | None = None

    # Login sessions (SRS §14.1). Proposed values: one shift, and a short
    # lock after repeated failed logins.
    session_ttl_seconds: PositiveInt = 8 * 60 * 60
    login_max_failures: PositiveInt = 5
    login_lock_seconds: PositiveInt = 15 * 60

    # Rate limits, requests a minute (SRS §14.8, proposed values). Kept in
    # the API process's memory (app.api.rate_limits).
    # Logins from one address: a shift starting behind one office address
    # must still get in.
    rate_limit_login_per_address: PositiveInt = 30
    # Logins to one name, from anywhere: guessing spread over addresses.
    # The lock after failed logins (above) still applies.
    rate_limit_login_per_name: PositiveInt = 10
    # Identification calls of one user: views and decisions together.
    rate_limit_identification_per_user: PositiveInt = 60
    # Refused clip links from one address: each refusal is audited, so a
    # flood of bad links would flood the audit. Valid playback is not
    # counted (a player asks many times for one link).
    rate_limit_clip_refusals_per_address: PositiveInt = 30

    # Independent signing secrets (SRS §14.4): long enough for HMAC-SHA256
    # and never the same, so a clip link can't pass as a session token.
    session_signing_key: SecretStr = Field(min_length=32)
    clip_link_signing_key: SecretStr = Field(min_length=32)
    # The ML service's login for its read endpoint (SRS §8.3, SVC-ML): not a
    # user, so not a session; one shared secret, sent as a Bearer token.
    ml_service_token: SecretStr = Field(min_length=32)

    @model_validator(mode="after")
    def _secrets_differ(self) -> Self:
        # One leaked secret must not open what another one guards.
        secrets = [
            self.session_signing_key.get_secret_value(),
            self.clip_link_signing_key.get_secret_value(),
            self.ml_service_token.get_secret_value(),
        ]
        if len(set(secrets)) != len(secrets):
            raise ValueError(
                "SESSION_SIGNING_KEY, CLIP_LINK_SIGNING_KEY and ML_SERVICE_TOKEN "
                "must differ"
            )
        return self

    @model_validator(mode="after")
    def _app_is_not_schema_owner(self) -> Self:
        # An owner ignores GRANT/REVOKE, so the append-only audit would
        # silently stop being append-only.
        if (
            self.db_migration_user is not None
            and self.db_user == self.db_migration_user
        ):
            raise ValueError(
                "DB_USER must differ from DB_MIGRATION_USER: the app must not "
                "connect as the schema owner"
            )
        return self

    @model_validator(mode="after")
    def _app_is_not_storage_admin(self) -> Self:
        # The root login may make the bucket public; the app must not be able
        # to (SRS §13.6).
        if (
            self.clip_storage_admin_user is not None
            and self.clip_storage_access_key == self.clip_storage_admin_user
        ):
            raise ValueError(
                "CLIP_STORAGE_ACCESS_KEY must differ from CLIP_STORAGE_ADMIN_USER: "
                "the app must not use the storage's root login"
            )
        return self

    @model_validator(mode="after")
    def _future_limit_above_warning(self) -> Self:
        # Skew up to the warning threshold is only a warning (V10), so the
        # rejection threshold (V9) must not be below it.
        if self.event_max_future_seconds < self.clock_skew_warn_seconds:
            raise ValueError(
                "EVENT_MAX_FUTURE_SECONDS must be >= CLOCK_SKEW_WARN_SECONDS"
            )
        return self

    @model_validator(mode="after")
    def _clip_window_not_empty(self) -> Self:
        # The clips table requires end_at > start_at. An empty window would
        # make every alarm fail to save, so its event would come back forever.
        if self.clip_pre_roll_seconds + self.clip_post_roll_seconds == 0:
            raise ValueError(
                "CLIP_PRE_ROLL_SECONDS + CLIP_POST_ROLL_SECONDS must be > 0"
            )
        return self

    @model_validator(mode="after")
    def _embedding_dim_matches_schema(self) -> Self:
        # The column has a fixed length: another value would make every
        # vector fail to save. Changing it needs a migration.
        if self.embedding_dim != EMBEDDING_DIM:
            raise ValueError(
                f"EMBEDDING_DIM must be {EMBEDDING_DIM}, the length of the "
                "face_embeddings column; changing it needs a migration"
            )
        return self

    @property
    def database_url(self) -> URL:
        return self._url(self.db_user, self.db_password)

    @property
    def migration_database_url(self) -> URL:
        if self.db_migration_user is None or self.db_migration_password is None:
            raise RuntimeError(
                "DB_MIGRATION_USER and DB_MIGRATION_PASSWORD are required "
                "to run migrations"
            )
        return self._url(self.db_migration_user, self.db_migration_password)

    def _url(self, user: str, password: SecretStr) -> URL:
        return URL.create(
            drivername="postgresql+asyncpg",
            username=user,
            password=password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
