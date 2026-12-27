"""The stand's compose file and image keep their promises (SRS §18, §14).

Nothing here starts containers; these read the files. README.md, "Stand",
has the check of the running stand.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.config import Settings
from app.domain.camera import secret_ref_valid

ROOT = Path(__file__).resolve().parents[1]
APP_SERVICES = ["api", "events-worker", "timers-worker", "archive-worker"]
WORKERS = ["events-worker", "timers-worker", "archive-worker"]
# Logins with more rights than the app's: never in the app's containers.
OWNER_LOGINS = {"DB_MIGRATION_USER", "DB_MIGRATION_PASSWORD"}
STORAGE_ADMIN = {"CLIP_STORAGE_ADMIN_USER", "CLIP_STORAGE_ADMIN_PASSWORD"}
CAMERA_LOGINS = [{"path": "stand/cameras.env", "required": False}]


@pytest.fixture(scope="module")
def stand() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((ROOT / "compose.yaml").read_text())
    return loaded


def services(stand: dict[str, Any]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = stand["services"]
    return found


def environment(stand: dict[str, Any], service: str) -> dict[str, Any]:
    env: dict[str, Any] = services(stand)[service].get("environment", {})
    return env


@pytest.mark.parametrize("service", APP_SERVICES)
def test_every_app_setting_reaches_the_app(stand: dict[str, Any], service: str) -> None:
    # A setting missing here would silently keep its default on the stand.
    wanted = {name.upper() for name in Settings.model_fields} - OWNER_LOGINS
    wanted -= STORAGE_ADMIN

    assert wanted <= set(environment(stand, service))


@pytest.mark.parametrize("service", APP_SERVICES)
def test_stronger_logins_never_reach_the_app(
    stand: dict[str, Any], service: str
) -> None:
    config = services(stand)[service]

    assert not (OWNER_LOGINS | STORAGE_ADMIN) & set(environment(stand, service))
    # The whole .env would bring them; only the camera logins file may come.
    assert config.get("env_file", CAMERA_LOGINS) == CAMERA_LOGINS


def test_only_the_migration_job_and_the_backup_get_the_schema_owner(
    stand: dict[str, Any],
) -> None:
    # By name or passed on under another (the database creates it, the
    # backup reads every table with it).
    owners = [
        name
        for name, service in services(stand).items()
        if any(
            login in f"{key}={value}"
            for key, value in service.get("environment", {}).items()
            for login in OWNER_LOGINS
        )
    ]

    assert sorted(owners) == ["database", "db-backup", "migrate"]


def test_only_the_storage_services_get_the_storage_admin(
    stand: dict[str, Any],
) -> None:
    # The storage itself and its setup job use the admin login (MINIO_ROOT_*).
    admins = [
        name
        for name, config in services(stand).items()
        if any(
            "CLIP_STORAGE_ADMIN" in str(v)
            for v in config.get("environment", {}).values()
        )
    ]
    named = [
        name
        for name in services(stand)
        if STORAGE_ADMIN & set(environment(stand, name))
    ]

    assert admins == ["clip-storage", "clip-storage-setup"]
    assert named == []


def test_only_the_camera_syncing_services_get_the_camera_logins(
    stand: dict[str, Any],
) -> None:
    # The API and the archive worker sync the media server's paths; no
    # service reads the whole .env.
    with_files = {
        n: s["env_file"] for n, s in services(stand).items() if "env_file" in s
    }

    assert with_files == {"api": CAMERA_LOGINS, "archive-worker": CAMERA_LOGINS}


def test_the_camera_logins_example_names_only_cameras() -> None:
    example = (ROOT / "stand" / "cameras.env.example").read_text()
    keys = re.findall(r"^#? ?([A-Z][A-Z0-9_]*)=", example, flags=re.MULTILINE)
    ignored = (ROOT / ".gitignore").read_text().splitlines()

    assert keys and all(secret_ref_valid(key) for key in keys)
    assert "/stand/cameras.env" in ignored


def published(stand: dict[str, Any]) -> dict[str, list[str]]:
    return {n: s["ports"] for n, s in services(stand).items() if "ports" in s}


def test_only_the_proxy_broker_tls_and_webrtc_are_published(
    stand: dict[str, Any],
) -> None:
    ports = published(stand)

    assert set(ports) == {"proxy", "mqtt", "media-server"}
    # The broker: the TLS listener only, never the plain one.
    assert [p.split(":")[-1] for p in ports["mqtt"]] == ["8883"]
    # WebRTC: the same port outside and inside, where the media server
    # listens (MTX_WEBRTCLOCAL*ADDRESS) and which it tells browsers.
    webrtc = "${STAND_WEBRTC_PORT:-8189}"
    assert sorted(ports["media-server"]) == [
        f"{webrtc}:{webrtc}/tcp",
        f"{webrtc}:{webrtc}/udp",
    ]
    env = environment(stand, "media-server")
    assert env["MTX_WEBRTCLOCALUDPADDRESS"] == f":{webrtc}"
    assert env["MTX_WEBRTCLOCALTCPADDRESS"] == f":{webrtc}"


def test_the_internal_services_are_on_the_internal_network_only(
    stand: dict[str, Any],
) -> None:
    assert stand["networks"]["backend"]["internal"] is True
    for name in ["database", "clip-storage", "migrate", "db-backup", *WORKERS]:
        assert services(stand)[name]["networks"] == ["backend"], name


def test_the_api_trusts_client_addresses_only_from_the_edge(
    stand: dict[str, Any],
) -> None:
    edge = stand["networks"]["edge"]["ipam"]["config"][0]["subnet"]

    assert environment(stand, "api")["FORWARDED_ALLOW_IPS"] == edge
    # The edge holds the proxy, the frontend and the API, nothing else.
    on_edge = [n for n, s in services(stand).items() if "edge" in s.get("networks", [])]
    assert sorted(on_edge) == ["api", "frontend", "proxy"]


def test_the_media_server_asks_the_backend_about_everything(
    stand: dict[str, Any],
) -> None:
    config = yaml.safe_load((ROOT / "stand" / "mediamtx.yml").read_text())

    assert config["authMethod"] == "http"
    assert config["authHTTPAddress"] == "http://api:8000/internal/media/auth"
    # Nothing left out of the check, the control API included.
    assert config["authHTTPExclude"] == []
    # No logins of its own, so no viewer without a session.
    assert "authInternalUsers" not in config
    assert not [k for k in environment(stand, "media-server") if "AUTH" in k]


def test_the_media_server_reaches_the_api_and_the_frontend_reaches_it(
    stand: dict[str, Any],
) -> None:
    on_media = [
        n for n, s in services(stand).items() if "media" in s.get("networks", [])
    ]

    assert sorted(on_media) == ["frontend", "media-server"]
    assert "backend" in services(stand)["media-server"]["networks"]
    assert "backend" in services(stand)["api"]["networks"]


def test_the_media_servers_health_does_not_need_the_api(
    stand: dict[str, Any],
) -> None:
    # The API starts after the media server; asking the control API would
    # ask the API about it.
    check = services(stand)["media-server"]["healthcheck"]["test"]

    assert "9997" not in " ".join(check)


def test_file_cameras_videos_are_read_only(stand: dict[str, Any]) -> None:
    assert "./stand/videos:/videos:ro" in services(stand)["media-server"]["volumes"]


@pytest.mark.parametrize("service", APP_SERVICES)
def test_the_app_starts_after_its_dependencies(
    stand: dict[str, Any], service: str
) -> None:
    # SRS §18.2: migrations, broker, media server and storage come first;
    # the archive worker also after the API, which the media server asks.
    expected = {
        "migrate": {"condition": "service_completed_successfully"},
        "mqtt": {"condition": "service_healthy"},
        "media-server": {"condition": "service_healthy"},
        "clip-storage-setup": {"condition": "service_completed_successfully"},
    }
    if service == "archive-worker":
        expected["api"] = {"condition": "service_healthy"}
    assert services(stand)[service]["depends_on"] == expected


def test_the_frontend_can_always_resolve_the_ml_live_view(
    stand: dict[str, Any],
) -> None:
    # Nginx does not start with an upstream it cannot look up, so the
    # default (an ML node on this host) must resolve even with no node.
    live = environment(stand, "frontend")["LIVE_UPSTREAM"]
    assert live == "${STAND_ML_LIVE_URL:-http://host.docker.internal:8090}"
    assert services(stand)["frontend"]["extra_hosts"] == [
        "host.docker.internal:host-gateway"
    ]


def test_the_frontend_waits_for_a_healthy_api(stand: dict[str, Any]) -> None:
    assert services(stand)["frontend"]["depends_on"] == {
        "api": {"condition": "service_healthy"}
    }


@pytest.mark.acceptance("T-SEC-03")
def test_plain_http_only_redirects() -> None:
    # T-SEC-03: the one plain HTTP site only redirects to HTTPS.
    caddyfile = (ROOT / "stand" / "Caddyfile").read_text()
    sites = [line for line in caddyfile.splitlines() if line.endswith("{")]
    http_site = caddyfile.split("http:// {\n", 1)[1].split("\n}", 1)[0]
    body = [line.strip() for line in http_site.splitlines()]

    assert [s for s in sites if "http://" in s] == ["http:// {"]
    assert body == [
        "redir https://{$STAND_HOST}:{$STAND_HTTPS_PORT:443}{uri} permanent"
    ]
    assert "Strict-Transport-Security" in caddyfile


def test_the_image_hides_query_strings_and_trusts_the_proxy() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()

    assert '"--no-access-log"' in dockerfile
    assert '"--proxy-headers"' in dockerfile
    assert "\nUSER app\n" in dockerfile


def test_secrets_and_the_spec_stay_out_of_the_image() -> None:
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]

    # Everything is left out, then only what the build needs is let in.
    assert rules[0] == "*"
    allowed = {rule[1:].rstrip("/") for rule in rules if rule.startswith("!")}
    assert allowed == {
        "pyproject.toml",
        "README.md",
        "uv.lock",
        "src",
        "alembic.ini",
        "migrations",
    }


def test_the_backup_runs_the_databases_own_image(stand: dict[str, Any]) -> None:
    # pg_dump must match the server's version.
    backup = services(stand)["db-backup"]

    assert backup["image"] == services(stand)["database"]["image"]
    assert backup["command"] == ["loop"]
    # "stop" reaches the backup halfway too (test_backup_script.py).
    assert backup["init"] is True
    assert backup["environment"]["TINI_KILL_PROCESS_GROUP"] == "1"
    assert "./stand/backup.sh:/usr/local/bin/backup.sh:ro" in backup["volumes"]
    assert "./backups:/backups" in backup["volumes"]
    assert backup["depends_on"] == {
        "migrate": {"condition": "service_completed_successfully"}
    }


def test_the_backup_does_not_run_as_root(stand: dict[str, Any]) -> None:
    assert services(stand)["db-backup"]["user"] == "${STAND_BACKUP_OWNER:-1000:1000}"


def test_backups_stay_out_of_git_and_the_image() -> None:
    assert "/backups/" in (ROOT / ".gitignore").read_text().splitlines()
    # The image takes only what .dockerignore lets in, never backups.
    assert "backups" not in (ROOT / ".dockerignore").read_text()


@pytest.mark.parametrize("service", [*APP_SERVICES, "migrate"])
def test_the_image_knows_the_commit_it_was_built_from(
    stand: dict[str, Any], service: str
) -> None:
    # The acceptance record's "BE build" (§17.3); unknown, not missing, when
    # nobody passed it.
    build = services(stand)[service]["build"]
    assert build == {"context": ".", "args": {"BE_BUILD": "${BE_BUILD:-unknown}"}}
    dockerfile = (ROOT / "Dockerfile").read_text()
    final = dockerfile[dockerfile.rindex("\nFROM ") :]
    assert "ARG BE_BUILD=unknown" in final
    assert "ENV BE_BUILD=$BE_BUILD" in final
