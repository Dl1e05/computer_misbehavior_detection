"""The database schema version this code was written for (SRS §18.6).

The health check compares it with the version recorded in the database: a
database not migrated yet, or migrated further by newer code, is not ready.
A constant, not read from migrations/: the running app does not need that
folder. tests/db/test_schema_revision.py fails when a new migration is
added and this is not updated.
"""

SCHEMA_REVISION = "624a6b1a9ce3"
