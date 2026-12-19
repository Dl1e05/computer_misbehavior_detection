"""Which errors are an outage, for the workers and for the API."""

import socket

import pytest
from sqlalchemy.exc import DBAPIError, IntegrityError, InterfaceError, OperationalError

from app.db.errors import is_connection_lost, is_database_unavailable


class Orig(Exception):
    def __init__(self, sqlstate: str | None) -> None:
        super().__init__("detail")
        self.sqlstate = sqlstate


def sql_error(sqlstate: str | None, kind: type[DBAPIError] = DBAPIError) -> DBAPIError:
    return kind("SELECT 1", {}, Orig(sqlstate))


@pytest.mark.parametrize(
    "error",
    [
        ConnectionRefusedError(),
        ConnectionResetError(),
        socket.gaierror(),
        TimeoutError(),
        sql_error("08006"),  # connection_failure
        sql_error("53300"),  # too_many_connections
        sql_error("57P01"),  # admin_shutdown
        sql_error("57P03"),  # cannot_connect_now
        sql_error(None, OperationalError),
        InterfaceError("SELECT 1", {}, Orig(None), connection_invalidated=True),
    ],
    ids=repr,
)
def test_an_outage_is_a_503(error: Exception) -> None:
    assert is_connection_lost(error)
    assert is_database_unavailable(error)  # and the workers retry it


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(),
        PermissionError(),
        sql_error("57014"),  # query_canceled: the request's statement_timeout
        sql_error("57014", OperationalError),
        sql_error("23505", IntegrityError),
        InterfaceError("SELECT 1", {}, Orig(None)),
        RuntimeError(),
    ],
    ids=repr,
)
def test_a_bug_is_not_a_503(error: Exception) -> None:
    assert not is_connection_lost(error)
