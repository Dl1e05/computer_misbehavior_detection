"""The CI workflows (task 24), the backend's and the secret scan, run what
the README promises, and run nothing that could change under them."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

BACKEND = Path(__file__).resolve().parents[1]
WORKFLOWS = BACKEND.parent / ".github" / "workflows"
PINNED = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")
IMAGE_PINNED = re.compile(r"^[\w./-]+@sha256:[0-9a-f]{64}$")


def load(name: str) -> dict[str, Any]:
    loaded = yaml.safe_load((WORKFLOWS / name).read_text())
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    return load("backend.yml")


@pytest.fixture(scope="module")
def scan() -> dict[str, Any]:
    return load("secret-scan.yml")


@pytest.fixture(params=["backend.yml", "secret-scan.yml"])
def each(request: pytest.FixtureRequest) -> dict[str, Any]:
    return load(request.param)


def steps(workflow: dict[str, Any], job: str) -> list[dict[str, Any]]:
    found = workflow["jobs"][job]["steps"]
    assert isinstance(found, list)
    return found


def commands(workflow: dict[str, Any], job: str) -> list[str]:
    return [step["run"] for step in steps(workflow, job) if "run" in step]


def triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # YAML 1.1 reads a bare "on" as True.
    found = next(value for key, value in workflow.items() if key in ("on", True))
    assert isinstance(found, dict)
    return found


def test_it_runs_for_backend_changes_into_dev_and_main(
    workflow: dict[str, Any],
) -> None:
    for event in ("pull_request", "push"):
        trigger = triggers(workflow)[event]
        assert trigger["branches"] == ["dev", "main"]
        # The secret scan's file too: its guard tests are here.
        assert trigger["paths"] == [
            "backend/**",
            ".github/workflows/backend.yml",
            ".github/workflows/secret-scan.yml",
        ]


def test_it_may_only_read_the_repository(each: dict[str, Any]) -> None:
    assert each["permissions"] == {"contents": "read"}
    for job in each["jobs"].values():
        assert "permissions" not in job


def test_every_action_is_pinned_to_a_commit(each: dict[str, Any]) -> None:
    for name in each["jobs"]:
        for step in steps(each, name):
            if "uses" in step:
                assert PINNED.match(step["uses"]), step["uses"]


def test_the_checkout_keeps_no_token(each: dict[str, Any]) -> None:
    for name in each["jobs"]:
        checkouts = [
            s
            for s in steps(each, name)
            if s.get("uses", "").startswith("actions/checkout@")
        ]
        assert [s["with"]["persist-credentials"] for s in checkouts] == [False]


def test_a_new_push_stops_only_a_pull_requests_old_run(each: dict[str, Any]) -> None:
    assert each["concurrency"]["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )


def test_every_commit_on_dev_and_main_gets_its_own_run(each: dict[str, Any]) -> None:
    # One group per pull request, one per pushed commit: in a shared group
    # GitHub cancels a run still waiting when the next one comes.
    group = each["concurrency"]["group"]
    assert group.endswith(
        "-${{ github.event_name == 'pull_request' && github.ref || github.sha }}"
    )


def test_lint_and_types_run_as_locally(workflow: dict[str, Any]) -> None:
    assert commands(workflow, "checks") == [
        "uv sync --locked",
        "uv run --no-sync ruff check .",
        "uv run --no-sync ruff format --check .",
        "uv run --no-sync mypy",
    ]


def test_the_whole_suite_runs(workflow: dict[str, Any]) -> None:
    # No path or -k/-m: every test, the container-backed ones too.
    assert commands(workflow, "tests") == [
        "uv sync --locked",
        "uv run --no-sync pytest -q --durations=10",
    ]


def test_uv_is_pinned_and_cached_by_the_lock_file(workflow: dict[str, Any]) -> None:
    # One uv everywhere; the cache is rebuilt when the lock file changes.
    assert re.fullmatch(r"\d+\.\d+\.\d+", workflow["env"]["UV_VERSION"])
    for name in ("checks", "tests"):
        [setup] = [
            s
            for s in steps(workflow, name)
            if s.get("uses", "").startswith("astral-sh/setup-uv@")
        ]
        assert setup["with"]["version"] == "${{ env.UV_VERSION }}"
        assert setup["with"]["cache-dependency-glob"] == "backend/uv.lock"


def test_the_secret_scan_covers_every_change_into_dev_and_main(
    scan: dict[str, Any],
) -> None:
    # The whole repository: no paths filter, unlike the backend's checks.
    for event in ("pull_request", "push"):
        assert triggers(scan)[event] == {"branches": ["dev", "main"]}


def test_the_secret_scan_reads_the_whole_history(scan: dict[str, Any]) -> None:
    # A secret removed again is still in the history.
    [checkout] = [s for s in steps(scan, "gitleaks") if "uses" in s]
    assert checkout["with"]["fetch-depth"] == 0


def test_the_secret_scan_runs_a_pinned_gitleaks_and_never_prints_a_secret(
    scan: dict[str, Any],
) -> None:
    assert IMAGE_PINNED.match(scan["env"]["GITLEAKS_IMAGE"].split(" #")[0])
    [command] = commands(scan, "gitleaks")
    assert command == (
        'docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/repo:ro" "$GITLEAKS_IMAGE" '
        "git /repo --log-opts=HEAD --redact --verbose --no-banner"
    )
    # Its exit code is the step's: any finding fails it.
    assert "--exit-code" not in command


def test_the_readme_runs_the_same_scan(scan: dict[str, Any]) -> None:
    readme = (BACKEND / "README.md").read_text()
    assert scan["env"]["GITLEAKS_IMAGE"] in readme
    assert "git /repo --log-opts=HEAD --redact --verbose --no-banner" in readme


def test_the_image_is_built_and_looked_at(workflow: dict[str, Any]) -> None:
    run = commands(workflow, "image")
    assert run[0] == "docker build -t cmd-backend:ci ."
    assert 'test "$(docker run --rm cmd-backend:ci id -u)" = 10001' in run
    imports = next(c for c in run if "python -c" in c)
    imported = set(re.findall(r"app(?:\.\w+)+", imports))
    # The API, every worker and every ops command: a new one is not forgotten.
    expected = {"app.main"} | {
        f"app.{package}.{path.stem}"
        for package in ("workers", "ops")
        for path in (BACKEND / "src" / "app" / package).glob("*.py")
        if path.stem != "__init__"
    }
    assert imported == expected
    # Exactly one head, not "a head": two make the migration job fail.
    heads = "docker run --rm cmd-backend:ci alembic heads | grep -c '(head)'"
    assert f'test "$({heads})" = 1' in run
    assert "test ! -e /app/.env" in run[-1]


def test_the_image_runs_the_dockerfiles_own_user(workflow: dict[str, Any]) -> None:
    dockerfile = (BACKEND / "Dockerfile").read_text()
    assert "useradd --system --uid 10001" in dockerfile
    assert "USER app" in dockerfile


def test_the_readme_names_the_checks_as_github_shows_them(
    workflow: dict[str, Any], scan: dict[str, Any]
) -> None:
    # Required checks are picked by these names in the branch settings.
    readme = (BACKEND / "README.md").read_text()
    names = [job["name"] for job in workflow["jobs"].values()]
    names += [job["name"] for job in scan["jobs"].values()]
    assert names == ["Lint and types", "Tests", "Image", "Gitleaks"]
    for name in names:
        assert f"**{name}**" in readme
