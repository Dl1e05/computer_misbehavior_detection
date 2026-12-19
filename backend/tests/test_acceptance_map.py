"""Every acceptance case of SRS §17.2 has its tests (task 25).

The tags are read from the test files' source, so the map holds whatever
part of the suite a run selects. Where BE_SRS.md is at hand (it is kept out
of git), the case list is also checked against it.
"""

import ast
import re
from collections import defaultdict
from pathlib import Path

import pytest
from tests.acceptance_cases import CASES, ON_THE_STAND

TESTS = Path(__file__).resolve().parent
SRS = TESTS.parent / "BE_SRS.md"
CASE_ID = re.compile(r"^T-[A-Z]+-\d{2}$")


def is_acceptance(node: ast.expr) -> bool:
    # pytest.mark.acceptance(...)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "acceptance"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "mark"
    )


def tags_in(source: str) -> list[tuple[str, list[object]]]:
    """(test name, case IDs) of every tagged test in one file."""
    found: list[tuple[str, list[object]]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for decorator in node.decorator_list:
                if is_acceptance(decorator):
                    assert isinstance(decorator, ast.Call)
                    found.append(
                        (
                            node.name,
                            [
                                arg.value if isinstance(arg, ast.Constant) else arg
                                for arg in decorator.args
                            ],
                        )
                    )
    return found


def tagged() -> dict[str, list[str]]:
    """Case ID -> the tests tagged with it."""
    tests: dict[str, list[str]] = defaultdict(list)
    for path in sorted(TESTS.rglob("test_*.py")):
        for name, ids in tags_in(path.read_text()):
            for case in ids:
                tests[str(case)].append(f"{path.relative_to(TESTS)}::{name}")
    return tests


def test_case_ids_are_well_formed() -> None:
    assert [case for case in CASES if not CASE_ID.match(case)] == []
    assert set(ON_THE_STAND) <= set(CASES)
    assert all(reason.strip() for reason in ON_THE_STAND.values())


def test_every_case_has_a_test_or_is_checked_on_the_stand() -> None:
    covered = set(tagged())
    missing = sorted(set(CASES) - covered - set(ON_THE_STAND))
    assert missing == [], f"cases without a tagged test: {missing}"


def test_a_case_with_a_test_is_not_also_left_to_the_stand() -> None:
    # Once a test covers it, the stand list must say no more than the truth.
    assert sorted(set(ON_THE_STAND) & set(tagged())) == []


def test_tags_name_only_known_cases() -> None:
    # A misspelt ID would cover nothing while looking fine.
    unknown = {case: tests for case, tests in tagged().items() if case not in CASES}
    assert unknown == {}


def test_tags_are_plain_case_ids() -> None:
    # Only literal IDs: a variable here could not be read without running it.
    for path in TESTS.rglob("test_*.py"):
        for name, ids in tags_in(path.read_text()):
            assert ids, f"{path.name}::{name} names no case"
            assert all(isinstance(case, str) for case in ids), f"{path.name}::{name}"


def test_the_tag_reader_sees_every_form() -> None:
    source = (
        "import pytest\n"
        "@pytest.mark.acceptance('T-AA-01')\n"
        "def test_a(): ...\n"
        "@pytest.mark.parametrize('x', [1])\n"
        "@pytest.mark.acceptance('T-AA-02', 'T-AA-03')\n"
        "async def test_b(x): ...\n"
        "def test_c(): ...\n"
    )
    assert tags_in(source) == [
        ("test_a", ["T-AA-01"]),
        ("test_b", ["T-AA-02", "T-AA-03"]),
    ]


def srs_cases() -> set[str]:
    text = SRS.read_text()
    section = text[text.index("### 17.2") : text.index("### 17.3")]
    return set(re.findall(r"^\| (T-[A-Z]+-\d{2}) \|", section, re.MULTILINE))


@pytest.mark.skipif(not SRS.exists(), reason="BE_SRS.md is kept out of git")
def test_the_case_list_is_the_srss() -> None:
    assert set(CASES) == srs_cases()
