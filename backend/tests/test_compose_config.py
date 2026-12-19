"""docker compose itself accepts the stand's and dev's compose files (task
24): interpolation, schema and references, which reading them as YAML
(test_stand_compose.py) does not check. Values are dummies; nothing starts."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
FILES = ["compose.yaml", "compose.dev.yaml"]
# Names with digits too (CAM1_URL), as compose takes them.
REQUIRED = re.compile(r"\$\{([A-Z][A-Z0-9_]*):\?")


def required(name: str) -> list[str]:
    """The variables the file refuses to run without (${X:?...})."""
    return sorted(set(REQUIRED.findall((BACKEND / name).read_text())))


def dummy(key: str) -> str:
    return "15432" if key.endswith("_PORT") else f"ci-{key.lower().replace('_', '-')}"


def config(
    name: str, env: dict[str, str], tmp_path: Path
) -> subprocess.CompletedProcess[str]:
    env_file = tmp_path / "ci.env"
    env_file.write_text("".join(f"{key}={value}\n" for key, value in env.items()))
    # Only what docker needs: the tests' own settings are in os.environ,
    # and compose takes the environment over the env file.
    clean = {
        k: v
        for k, v in os.environ.items()
        if k in ("PATH", "HOME") or k.startswith("DOCKER_")
    }
    docker = shutil.which("docker")
    assert docker is not None, "the tests need Docker"
    return subprocess.run(  # noqa: S603 - docker, fixed arguments
        [
            docker,
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            name,
            "config",
            "--quiet",
        ],
        cwd=BACKEND,
        env=clean,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("name", FILES)
def test_compose_accepts_the_file(name: str, tmp_path: Path) -> None:
    keys = required(name)
    assert keys, "no required variables: the check would prove nothing"

    result = config(name, {key: dummy(key) for key in keys}, tmp_path)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", FILES)
def test_a_missing_value_is_refused_by_name(name: str, tmp_path: Path) -> None:
    # The ${X:?...} guards work: no stand starts with a setting left out.
    keys = required(name)
    left_out = keys[0]

    result = config(
        name, {key: dummy(key) for key in keys if key != left_out}, tmp_path
    )

    assert result.returncode != 0
    assert f"{left_out} is required in .env" in result.stderr


def test_required_names_with_digits_are_found() -> None:
    text = "${CAM1_URL:?x} ${MQTT_TLS_V2_CA:?y} ${OPTIONAL:-z} ${DB_NAME:?w}"
    assert sorted(REQUIRED.findall(text)) == ["CAM1_URL", "DB_NAME", "MQTT_TLS_V2_CA"]
