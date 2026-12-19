"""Telling a database outage apart from a bad message (used by both workers)."""

import socket

from sqlalchemy.exc import DBAPIError, OperationalError

# SQLSTATE classes that say nothing about the message: connection exception,
# insufficient resources (e.g. too many connections), operator intervention
# (e.g. the database is starting up or shutting down).
_UNAVAILABLE_SQLSTATE_CLASSES = frozenset({"08", "53", "57"})


def is_database_unavailable(error: Exception) -> bool:
    """True if the database failed, not the message: retry without limit."""
    # A refused connection arrives as a plain OSError, not wrapped by
    # SQLAlchemy.
    if isinstance(error, OSError):
        return True
    if not isinstance(error, DBAPIError):
        return False
    # A connection lost during a query; asyncpg reports it as InterfaceError.
    # An InterfaceError without this is a bug and is counted.
    if error.connection_invalidated or isinstance(error, OperationalError):
        return True
    sqlstate = getattr(error.orig, "sqlstate", None)
    return isinstance(sqlstate, str) and sqlstate[:2] in _UNAVAILABLE_SQLSTATE_CLASSES


# For the API: connection exception, insufficient resources, and of operator
# intervention only the server going away or starting (57P01-57P03), not a
# cancelled statement (57014), which is the request's own doing.
_LOST_SQLSTATE_CLASSES = frozenset({"08", "53"})
_LOST_SQLSTATES = frozenset({"57P01", "57P02", "57P03"})


def is_connection_lost(error: Exception) -> bool:
    """True if a service could not be reached, for the API's 503.

    Narrower than is_database_unavailable: a worker retries anything that may
    be an outage, but the API must not hide a bug (a missing file, a timed-out
    statement) behind "try again".
    """
    # Refused or reset, a host name that does not resolve, or a connection
    # that never answers.
    if isinstance(error, (ConnectionError, socket.gaierror, TimeoutError)):
        return True
    if not isinstance(error, DBAPIError):
        return False
    if error.connection_invalidated:
        return True
    sqlstate = getattr(error.orig, "sqlstate", None)
    if isinstance(sqlstate, str):
        return sqlstate[:2] in _LOST_SQLSTATE_CLASSES or sqlstate in _LOST_SQLSTATES
    return isinstance(error, OperationalError)


def describe(error: Exception) -> str:
    """Class names only: an SQL error's message holds its parameters."""
    if isinstance(error, DBAPIError):
        sqlstate = getattr(error.orig, "sqlstate", None)
        return f"{type(error).__name__}: {type(error.orig).__name__} {sqlstate or ''}"
    return type(error).__name__
