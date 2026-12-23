import sqlite3

import pytest

from nbagent.db import DatabaseNotFoundError, ReadOnlyDatabase


def test_connection_is_read_only_even_without_guard(db):
    with pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM users")


def test_row_cap_and_truncation_flag(db_path):
    small = ReadOnlyDatabase(db_path, max_rows=10)
    res = small.execute("SELECT user_id FROM users")
    assert res.row_count == 10 and res.truncated


def test_missing_database_is_explicit(tmp_path):
    with pytest.raises(DatabaseNotFoundError):
        ReadOnlyDatabase(tmp_path / "nope.db")


def test_long_queries_are_interrupted(db_path):
    fast_timeout = ReadOnlyDatabase(db_path, timeout_s=0.05)
    with pytest.raises(sqlite3.OperationalError, match="interrupt"):
        fast_timeout.execute("SELECT COUNT(*) FROM transactions a, transactions b, transactions c")
