import pytest

from app.domain.analytics import node_id_valid


@pytest.mark.parametrize(
    "value",
    ["ml-node-1", "ml-node-1-20261121T050112Z-7f3a", "a", "node.A:2_b-c", "x" * 128],
)
def test_ids_in_mls_format_are_valid(value: str) -> None:
    assert node_id_valid(value)


@pytest.mark.parametrize(
    "value",
    ["", "x" * 129, "ml node", "ml-node-1\n", "ml/node", "+", "узел", "ml#1"],
    ids=repr,
)
def test_other_ids_are_not(value: str) -> None:
    assert not node_id_valid(value)
