"""The backend's CI workflow (task 24) runs what the README promises, and
runs nothing that could change under it."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

BACKEND = Path(__file__).resolve().parents[1]
WORKFLOW = BACKEND.parent / ".github" / "workflows" / "backend.yml"
PINNED = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")


@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    loaded = yaml.safe_load(WORKFLOW.read_text())
    assert isinstance(loaded, dict)
    return loaded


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
        assert trigger["paths"] == ["backend/**", ".github/workflows/backend.yml"]


def test_it_may_only_read_the_repository(workflow: dict[str, Any]) -> None:
    assert workflow["permissions"] == {"contents": "read"}
    for job in workflow["jobs"].values():
        assert "permissions" not in job


def test_every_action_is_pinned_to_a_commit(workflow: dict[str, Any]) -> None:
    for name in workflow["jobs"]:
        for step in steps(workflow, name):
            if "uses" in step:
                assert PINNED.match(step["uses"]), step["uses"]


def test_the_checkout_keeps_no_token(workflow: dict[str, Any]) -> None:
    for name in workflow["jobs"]:
        checkouts = [
            s
            for s in steps(workflow, name)
            if s.get("uses", "").startswith("actions/checkout@")
        ]
        assert [s["with"]["persist-credentials"] for s in checkouts] == [False]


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
    for name in workflow["jobs"]:
        [setup] = [
            s
            for s in steps(workflow, name)
            if s.get("uses", "").startswith("astral-sh/setup-uv@")
        ]
        assert setup["with"]["version"] == "${{ env.UV_VERSION }}"
        assert setup["with"]["cache-dependency-glob"] == "backend/uv.lock"
