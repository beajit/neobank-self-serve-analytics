"""Read-only SQLite access with a query timeout and row cap."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from .schemas import QueryResult


class DatabaseNotFoundError(FileNotFoundError):
    pass


class ReadOnlyDatabase:
    def __init__(self, db_path: str | Path, timeout_s: float = 5.0, max_rows: int = 500) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise DatabaseNotFoundError(
                f"{self.db_path} not found. Run `nbagent generate-data` first."
            )
        self.timeout_s = timeout_s
        self.max_rows = max_rows

    def _connect(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        deadline = time.monotonic() + self.timeout_s
        # abort long-running queries: returning non-zero from the handler interrupts sqlite
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        return conn

    def execute(self, sql: str) -> QueryResult:
        with self._connect() as conn:
            cur = conn.execute(sql)
            columns = [d[0] for d in (cur.description or [])]
            rows = cur.fetchmany(self.max_rows + 1)
        truncated = len(rows) > self.max_rows
        rows = [list(r) for r in rows[: self.max_rows]]
        return QueryResult(columns=columns, rows=rows, row_count=len(rows), truncated=truncated)

    def table_info(self, table: str) -> list[dict]:
        with self._connect() as conn:
            cur = conn.execute(f"PRAGMA table_info({table})")  # table name is allow-listed upstream
            return [{"name": r[1], "type": r[2], "nullable": not r[3]} for r in cur.fetchall()]
