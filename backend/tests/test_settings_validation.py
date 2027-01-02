import os
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.config import Settings

LONG_KEY_A = "a" * 32
LONG_KEY_B = "b" * 32
LONG_KEY_C = "c" * 32


def make_settings(
    session_key: str = LONG_KEY_A, clip_key: str = LONG_KEY_B, **overrides: Any
) -> Settings:
    values: dict[str, Any] = {
        "db_host": "localhost",
        "db_port": 5432,
        "db_user": "app",
        "db_name": "testdb",
        "db_password": "test",
        "mqtt_host": "localhost",
        "mqtt_port": 1883,
        "mqtt_username": "test",
        "mqtt_password": "test",
        "media_server_host": "localhost",
        "media_playback_port": 9996,
        "media_api_port": 9997,
        "media_server_user": "test",
        "media_server_password": "test",
        "clip_storage_host": "localhost",
        "clip_storage_port": 9000,
        "clip_storage_access_key": "test-app",
        "clip_storage_secret_key": "test-app-secret",
        "session_signing_key": session_key,
        "clip_link_signing_key": clip_key,
        "ml_service_token": LONG_KEY_C,
    }
    return Settings(**(values | overrides))


def test_valid_signing_keys_are_accepted() -> None:
    settings = make_settings(LONG_KEY_A, LONG_KEY_B)
    assert settings.session_signing_key.get_secret_value() == LONG_KEY_A


def test_short_signing_key_is_rejected_without_echoing_it() -> None:
    with pytest.raises(ValidationError) as error:
        make_settings("short-secret", LONG_KEY_B)

    assert "session_signing_key" in str(error.value)
    assert "short-secret" not in str(error.value)


def test_signing_keys_must_differ() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        make_settings(LONG_KEY_A, LONG_KEY_A)


@pytest.mark.parametrize("same_as", [LONG_KEY_A, LONG_KEY_B])
def test_ml_token_must_differ_from_the_signing_keys(same_as: str) -> None:
    with pytest.raises(ValidationError, match="must differ"):
        make_settings(ml_service_token=same_as)


def test_short_ml_token_is_rejected_without_echoing_it() -> None:
    with pytest.raises(ValidationError) as error:
        make_settings(ml_service_token="short-token")

    assert "ml_service_token" in str(error.value)
    assert "short-token" not in str(error.value)


def test_shell_leftovers_are_removed_from_environment() -> None:
    # The autouse fixture deletes every Settings variable that tests do not
    # set explicitly, so values exported in the developer's shell (e.g. after
    # `source .env`) cannot change test results.
    leftovers = [
        name.upper()
        for name, field in Settings.model_fields.items()
        if not field.is_required() and name.upper() in os.environ
    ]
    assert leftovers == []


def test_app_user_must_not_be_the_schema_owner() -> None:
    # An owner ignores GRANT/REVOKE, so the audit would not be append-only.
    with pytest.raises(ValidationError, match="must not connect as the schema owner"):
        make_settings(
            db_user="owner",
            db_migration_user="owner",
            db_migration_password="test",
        )


def test_future_limit_must_not_be_below_skew_warning() -> None:
    # Skew up to the warning is only a warning (V10); rejecting it (V9)
    # would contradict that.
    with pytest.raises(ValidationError, match="EVENT_MAX_FUTURE_SECONDS"):
        make_settings(clock_skew_warn_seconds=120, event_max_future_seconds=60)


def test_clip_window_must_not_be_empty() -> None:
    # The clips table refuses an empty window, so no alarm could be saved.
    with pytest.raises(ValidationError, match="CLIP_PRE_ROLL_SECONDS"):
        make_settings(clip_pre_roll_seconds=0, clip_post_roll_seconds=0)


@pytest.mark.parametrize(("pre", "post"), [(0, 5), (5, 0)])
def test_clip_window_may_be_one_sided(pre: int, post: int) -> None:
    settings = make_settings(clip_pre_roll_seconds=pre, clip_post_roll_seconds=post)
    assert settings.clip_pre_roll_seconds == pre
    assert settings.clip_post_roll_seconds == post


def test_ml_heartbeat_timeout_defaults_to_three_heartbeats() -> None:
    # ML sends one every 5 s and calls a node lost after 15 s.
    assert make_settings().ml_heartbeat_timeout_seconds == 15


@pytest.mark.parametrize("seconds", [10, 60])
def test_ml_heartbeat_timeout_can_be_set(seconds: int) -> None:
    assert (
        make_settings(ml_heartbeat_timeout_seconds=seconds).ml_heartbeat_timeout_seconds
        == seconds
    )


@pytest.mark.parametrize("seconds", [0, 5, 9])
def test_ml_heartbeat_timeout_allows_a_missed_heartbeat(seconds: int) -> None:
    # Shorter would show analytics lost after one dropped QoS 0 heartbeat.
    with pytest.raises(ValidationError, match="ml_heartbeat_timeout_seconds"):
        make_settings(ml_heartbeat_timeout_seconds=seconds)


@pytest.mark.parametrize("dim", [128, 513])
def test_embedding_dim_must_match_the_column(dim: int) -> None:
    # face_embeddings.vector has a fixed length; another value would make
    # every vector fail to save.
    with pytest.raises(ValidationError, match="EMBEDDING_DIM must be 512"):
        make_settings(embedding_dim=dim)


def test_embedding_dim_default_matches_the_column() -> None:
    assert make_settings().embedding_dim == 512


def test_face_db_model_version_default() -> None:
    assert make_settings().face_db_model_version == "insightface-buffalo_l-1.0"


@pytest.mark.parametrize("version", ["", "   "])
def test_face_db_model_version_must_not_be_blank(version: str) -> None:
    # A blank version would match a blank one from a broken batch.
    with pytest.raises(ValidationError, match="face_db_model_version"):
        make_settings(face_db_model_version=version)


def test_face_hold_default() -> None:
    # ML contract: a face message may wait 30-60 s for its event.
    assert make_settings().face_hold_seconds == 60


@pytest.mark.parametrize("seconds", [0, 301])
def test_face_hold_is_short(seconds: int) -> None:
    # Biometric data: kept only for the grace period.
    with pytest.raises(ValidationError, match="face_hold_seconds"):
        make_settings(face_hold_seconds=seconds)


def test_identification_placeholders() -> None:
    # OQ-06: placeholders until FAR/FRR are measured.
    settings = make_settings()
    assert (
        settings.ident_top_k,
        settings.ident_match_threshold,
        settings.ident_margin,
    ) == (5, 0.5, 0.05)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ident_top_k", 1),
        ("ident_top_k", 51),
        ("ident_match_threshold", 0),
        ("ident_match_threshold", 1.1),
        ("ident_margin", -0.1),
        ("ident_margin", 1.1),
    ],
)
@pytest.mark.acceptance("T-CFG-01")
def test_identification_settings_are_checked(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        overrides: dict[str, Any] = {field: value}
        make_settings(**overrides)


def test_repeat_escalation_is_off_by_default() -> None:
    # OQ-09: one escalation per incident unless the stand turns repeats on.
    settings = make_settings()
    assert (settings.escalation_repeat_seconds, settings.escalation_max_level) == (
        0,
        3,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("escalation_repeat_seconds", -1),
        ("escalation_max_level", 0),
        ("escalation_max_level", 11),
    ],
)
def test_repeat_escalation_settings_are_checked(field: str, value: int) -> None:
    with pytest.raises(ValidationError, match=field):
        overrides: dict[str, Any] = {field: value}
        make_settings(**overrides)


def test_app_must_not_use_the_storage_root_login() -> None:
    # The root login could make the clips bucket public (SRS §13.6).
    with pytest.raises(ValidationError, match="root login"):
        make_settings(
            clip_storage_access_key="minio-admin",
            clip_storage_admin_user="minio-admin",
            clip_storage_admin_password="admin-password",
        )


def test_storage_root_login_is_optional() -> None:
    # Compose uses it; the app does not need it.
    settings = make_settings()

    assert settings.clip_storage_admin_user is None
    assert settings.clip_storage_admin_password is None


def test_short_storage_secret_is_rejected_without_echoing_it() -> None:
    # MinIO refuses secret keys under 8 characters.
    with pytest.raises(ValidationError) as error:
        make_settings(clip_storage_secret_key="Zq7xK2p")

    assert "clip_storage_secret_key" in str(error.value)
    assert "Zq7xK2p" not in str(error.value)


ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def env_example_keys() -> set[str]:
    keys = set()
    for line in ENV_EXAMPLE.read_text().splitlines():
        # Commented-out optional keys count too: they are there to be set.
        line = line.removeprefix("# ").strip()
        if re.fullmatch(r"[A-Z][A-Z0-9_]*=.*", line):
            keys.add(line.split("=", 1)[0])
    return keys


def test_env_example_names_only_settings() -> None:
    # An unknown key in .env stops the app (extra="forbid"): a key copied
    # from the example must never do that. STAND_* keys are the stand
    # compose file's, which the app skips.
    fields = {name.upper() for name in Settings.model_fields}
    unknown = env_example_keys() - fields

    assert {key for key in unknown if not key.startswith("STAND_")} == set()
    assert "STAND_HOST" in unknown


def write_env(tmp_path: Path, extra: str) -> Path:
    # Every required setting, as an .env file, plus the given lines.
    lines = [
        "DB_HOST=localhost",
        "DB_PORT=5432",
        "DB_USER=app",
        "DB_NAME=testdb",
        "DB_PASSWORD=test",
        "MQTT_HOST=localhost",
        "MQTT_PORT=1883",
        "MQTT_USERNAME=test",
        "MQTT_PASSWORD=test",
        "MEDIA_SERVER_HOST=localhost",
        "MEDIA_PLAYBACK_PORT=9996",
        "MEDIA_API_PORT=9997",
        "MEDIA_SERVER_USER=test",
        "MEDIA_SERVER_PASSWORD=test",
        "CLIP_STORAGE_HOST=localhost",
        "CLIP_STORAGE_PORT=9000",
        "CLIP_STORAGE_ACCESS_KEY=test-app",
        "CLIP_STORAGE_SECRET_KEY=test-app-secret",
        f"SESSION_SIGNING_KEY={LONG_KEY_A}",
        f"CLIP_LINK_SIGNING_KEY={LONG_KEY_B}",
        f"ML_SERVICE_TOKEN={LONG_KEY_C}",
        extra,
    ]
    path = tmp_path / ".env"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_stands_keys_in_env_do_not_stop_the_app(tmp_path: Path) -> None:
    env = write_env(tmp_path, "STAND_HOST=stand.example\nSTAND_HTTPS_PORT=443")

    settings = Settings(_env_file=env)

    assert settings.db_host == "localhost"


def test_the_stands_keys_are_skipped_in_any_case() -> None:
    settings = make_settings(STAND_HOST="stand.example", stand_tls="internal")

    assert not hasattr(settings, "stand_host")


def test_a_real_setting_named_stand_is_still_read(tmp_path: Path) -> None:
    # Only unknown STAND_* keys are skipped, never a setting of the app.
    class WithStandSetting(Settings):
        stand_mode: str = "off"

    env = write_env(tmp_path, "STAND_MODE=on\nSTAND_HOST=stand.example")

    assert WithStandSetting(_env_file=env).stand_mode == "on"


@pytest.mark.acceptance("T-CFG-01")
def test_an_unknown_key_in_env_still_stops_the_app(tmp_path: Path) -> None:
    # Only the STAND_ prefix is skipped: a typo of a real key is not.
    env = write_env(tmp_path, "STAND_HOST=stand.example\nSTANDHOST=x")

    with pytest.raises(ValidationError, match="standhost"):
        Settings(_env_file=env)


def test_env_example_has_every_required_setting() -> None:
    required = {
        name.upper()
        for name, field in Settings.model_fields.items()
        if field.is_required()
    }

    assert required - env_example_keys() == set()


RETENTION_FIELDS = [
    "retention_processed_events_days",
    "retention_dead_letters_days",
    "retention_clock_skew_days",
    "retention_notifications_days",
    "retention_sessions_days",
    "retention_participant_embeddings_days",
    "retention_clips_days",
]


def test_retention_demo_defaults() -> None:
    settings = make_settings()

    periods = [getattr(settings, field) for field in RETENTION_FIELDS]
    assert periods == [7, 30, 7, 30, 7, 7, 30]


@pytest.mark.parametrize("field", RETENTION_FIELDS)
def test_retention_periods_must_be_positive(field: str) -> None:
    # Zero days would delete a processed event id while the broker may
    # still redeliver its event.
    with pytest.raises(ValidationError, match=field):
        make_settings(LONG_KEY_A, LONG_KEY_B, **{field: 0})


RATE_LIMIT_FIELDS = [
    "rate_limit_login_per_address",
    "rate_limit_login_per_name",
    "rate_limit_identification_per_user",
    "rate_limit_clip_refusals_per_address",
]


def test_rate_limit_defaults() -> None:
    settings = make_settings()

    assert [getattr(settings, field) for field in RATE_LIMIT_FIELDS] == [30, 10, 60, 30]


@pytest.mark.parametrize("field", RATE_LIMIT_FIELDS)
def test_rate_limits_must_be_positive(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        make_settings(LONG_KEY_A, LONG_KEY_B, **{field: 0})
