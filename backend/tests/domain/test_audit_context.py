from app.domain.audit import audit_context


def test_request_id_and_values_are_kept() -> None:
    assert audit_context("req-1", path="/x") == {"request_id": "req-1", "path": "/x"}


def test_missing_values_are_left_out_not_null() -> None:
    # Every entry has the same shape whether or not a value was known.
    assert audit_context(None) == {}
    assert audit_context(None, path="/x", reason=None) == {"path": "/x"}
