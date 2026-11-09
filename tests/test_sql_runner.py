import hashlib
import sqlite3
import time

import pytest

from text2sql.sql_runner import run_query


@pytest.fixture
def db(tmp_path):
    # The awkward directory name checks that the path is quoted correctly in the URI.
    folder = tmp_path / "a b#c?d"
    folder.mkdir()
    path = folder / "t.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
    connection.executemany("INSERT INTO t VALUES (?, ?)", [(i, f"n{i}") for i in range(2000)])
    connection.execute("CREATE TABLE raw (v TEXT)")
    connection.execute("INSERT INTO raw VALUES (CAST(x'ff41' AS TEXT))")
    connection.commit()
    connection.close()
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_returns_rows_and_columns(db):
    result = run_query(db, "SELECT id, name FROM t WHERE id < 2 ORDER BY id;")
    assert result.ok
    assert result.columns == ["id", "name"]
    assert result.rows == [(0, "n0"), (1, "n1")]
    assert result.error is None and not result.truncated


@pytest.mark.parametrize(
    "sql",
    [
        "SELEC 1",
        "SELECT nope FROM t",
        "SELECT * FROM missing",
        "SELECT 1; SELECT 2",
        "",
        "   ",
        None,
        "-- only a comment",
        "SELECT '\x00'",
        "SELECT '\ud800'",
    ],
)
def test_bad_queries_return_errors(db, sql):
    result = run_query(db, sql)
    assert result.status == "error"
    assert result.error
    assert result.rows is None


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE t",
        "DELETE FROM t",
        "UPDATE t SET name = 'x'",
        "INSERT INTO t VALUES (99999, 'x')",
        "CREATE TABLE z (a)",
        "CREATE TEMP TABLE z (a)",
        "ALTER TABLE t RENAME TO u",
        "VACUUM",
        "BEGIN",
        "PRAGMA writable_schema = 1",
        "PRAGMA table_info(t)",
        "SELECT load_extension('x')",
        "SELECT randomblob(1000000000)",
        "SELECT zeroblob(1000000000)",
    ],
)
def test_non_read_statements_are_rejected_and_db_is_unchanged(db, sql):
    before = digest(db)
    result = run_query(db, sql)
    assert result.status == "error"
    assert digest(db) == before


def test_attach_cannot_create_a_file(db, tmp_path):
    target = tmp_path / "created.sqlite"
    result = run_query(db, f"ATTACH DATABASE '{target}' AS other")
    assert result.status == "error"
    assert not target.exists()


def test_no_sidecar_files_are_created(db):
    run_query(db, "SELECT count(*) FROM t")
    assert [p.name for p in db.parent.iterdir()] == ["t.sqlite"]


@pytest.mark.parametrize(
    "sql",
    [
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c",
        "SELECT count(*) FROM t a, t b, t c, t d",
        "SELECT a.id FROM t a, t b, t c, t d ORDER BY a.name DESC, b.name, c.name",
    ],
)
def test_runaway_queries_time_out_promptly(db, sql):
    start = time.monotonic()
    result = run_query(db, sql, timeout_s=0.3)
    assert result.status == "timeout"
    assert result.error
    assert time.monotonic() - start < 3


def test_recursive_cte_is_allowed(db):
    result = run_query(db, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 3) SELECT x FROM c")
    assert result.rows == [(1,), (2,), (3,)]


def test_row_cap_truncates_and_flags(db):
    result = run_query(db, "SELECT id FROM t", max_rows=1500)
    assert result.ok and result.truncated
    assert len(result.rows) == 1500


def test_result_exactly_at_cap_is_not_truncated(db):
    result = run_query(db, "SELECT id FROM t", max_rows=2000)
    assert result.ok and not result.truncated
    assert len(result.rows) == 2000


def test_invalid_utf8_does_not_raise(db):
    result = run_query(db, "SELECT v FROM raw")
    assert result.ok
    assert result.rows == [("�A",)]


def test_missing_database_is_an_error(tmp_path):
    result = run_query(tmp_path / "nope.sqlite", "SELECT 1")
    assert result.status == "error"
    assert "not found" in result.error
    assert not (tmp_path / "nope.sqlite").exists()
