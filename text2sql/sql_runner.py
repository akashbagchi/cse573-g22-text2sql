"""Run untrusted SQL against a Spider database without being able to harm it.

    result = run_query(db_path("concert_singer"), "SELECT count(*) FROM singer")
    if result.ok:
        print(result.rows)
    else:
        print(result.status, result.error)

run_query never raises for a bad query. Model output is expected to be wrong, so
every failure comes back as a QueryResult with status "error" or "timeout".

Protection is layered: the file is opened read-only, and an SQLite authorizer
allows only reading (no writes, ATTACH, PRAGMA or extension loading). The timeout
is checked between SQLite VM instructions, so a single long internal operation,
such as the final merge of a large sort, can overrun it slightly.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_ROWS = 100_000

_PROGRESS_INTERVAL = 1_000  # VM instructions between timeout checks
_MAX_VALUE_BYTES = 100_000_000
_FETCH_BATCH = 1_000

_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, _SQLITE_RECURSIVE}
_BLOCKED_FUNCTIONS = {"load_extension", "randomblob", "zeroblob"}


@dataclass(frozen=True)
class QueryResult:
    status: str  # "ok", "error" or "timeout"
    rows: list[tuple[Any, ...]] | None = None
    columns: list[str] | None = None
    error: str | None = None
    # True if the result had more than max_rows rows and was cut off. The query
    # still counts as having run. Gold queries all fit under the default cap, so
    # a truncated prediction can never compare equal to a gold result.
    truncated: bool = False
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _authorize(action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None) -> int:
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _connect(path: Path) -> sqlite3.Connection:
    # immutable=1 stops SQLite creating journal or lock files beside the database.
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True, isolation_level=None)
    # Spider has some text that is not valid UTF-8; the default decoder would raise.
    connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    if hasattr(connection, "setlimit"):  # Python 3.11+
        connection.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_VALUE_BYTES)
    connection.set_authorizer(_authorize)
    return connection


def run_query(
    db: Path | str,
    sql: str | None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> QueryResult:
    """Execute one read-only statement and return its rows or an error message."""
    start = time.monotonic()

    def finish(**fields: Any) -> QueryResult:
        return QueryResult(elapsed_ms=(time.monotonic() - start) * 1000, **fields)

    if not isinstance(sql, str) or not sql.strip():
        return finish(status="error", error="empty query")
    path = Path(db)
    if not path.is_file():
        return finish(status="error", error=f"database not found: {path}")

    deadline = start + timeout_s
    timed_out = False

    def check_deadline() -> int:
        nonlocal timed_out
        timed_out = time.monotonic() > deadline
        return 1 if timed_out else 0

    connection = None
    try:
        connection = _connect(path)
        connection.set_progress_handler(check_deadline, _PROGRESS_INTERVAL)
        cursor = connection.execute(sql)
        if cursor.description is None:  # e.g. a query that is only a comment
            return finish(status="error", error="statement returned no result set")

        columns = [column[0] for column in cursor.description]
        rows: list[tuple[Any, ...]] = []
        while len(rows) <= max_rows:
            batch = cursor.fetchmany(_FETCH_BATCH)
            if not batch:
                break
            rows.extend(batch)
        truncated = len(rows) > max_rows
        return finish(status="ok", rows=rows[:max_rows], columns=columns, truncated=truncated)
    except (sqlite3.Error, sqlite3.Warning, ValueError, MemoryError) as exc:
        if timed_out:
            return finish(status="timeout", error=f"timed out after {timeout_s:g}s")
        return finish(status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if connection is not None:
            connection.close()
