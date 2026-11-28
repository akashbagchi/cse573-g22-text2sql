import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from text2sql.evaluation import (
    PredictionFileError,
    SpiderEvaluator,
    clean_sql,
    format_metrics_table,
    load_predictions,
    summarize,
)
from text2sql.sanity_runs import BROKEN_CASES, broken_sql, make_sanity_runs
from text2sql.spider import data_root, load_examples

REPO = Path(__file__).resolve().parent.parent

GOLD = [
    ("shop", "SELECT count(*) FROM orders"),
    ("shop", "SELECT T2.name FROM orders AS T1 JOIN customer AS T2 ON T1.cid = T2.id WHERE T1.amount > 10"),
    ("shop", "SELECT name FROM customer ORDER BY name DESC"),
]


@pytest.fixture
def root(tmp_path):
    """A one-database Spider lookalike."""
    (tmp_path / "dev.json").write_text(
        json.dumps([{"db_id": db, "question": f"q{i}", "query": sql, "sql": {}} for i, (db, sql) in enumerate(GOLD)])
    )
    (tmp_path / "tables.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "shop",
                    "table_names_original": ["orders", "customer"],
                    "table_names": ["orders", "customer"],
                    "column_names_original": [[-1, "*"], [0, "oid"], [0, "cid"], [0, "amount"], [1, "id"], [1, "name"]],
                    "column_names": [[-1, "*"], [0, "oid"], [0, "cid"], [0, "amount"], [1, "id"], [1, "name"]],
                    "column_types": ["text", "number", "number", "number", "number", "text"],
                    "primary_keys": [1, 4],
                    "foreign_keys": [[2, 4]],
                }
            ]
        )
    )
    folder = tmp_path / "database" / "shop"
    folder.mkdir(parents=True)
    connection = sqlite3.connect(folder / "shop.sqlite")
    connection.execute("CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT)")
    connection.execute("CREATE TABLE orders (oid INTEGER PRIMARY KEY, cid INTEGER, amount REAL)")
    connection.executemany("INSERT INTO customer VALUES (?, ?)", [(1, "ann"), (2, "bob"), (3, "cy")])
    connection.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(1, 1, 5), (2, 2, 20), (3, 3, 30), (4, 2, 40)])
    connection.commit()
    connection.close()
    return tmp_path


def line(example, pred_sql, status=None, **overrides):
    record = {
        "id": example.id,
        "db_id": example.db_id,
        "question": example.question,
        "system": "flant5",
        "run_id": "flant5_2026-11-16_a",
        "status": status or ("ok" if pred_sql is not None else "no_sql"),
        "pred_sql": pred_sql,
        "raw_output": pred_sql or "",
        "intermediate": None,
        "attempts": 1,
        "latency_ms": 10,
    }
    record.update(overrides)
    return record


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# ------------------------------------------------------------------ file checks


def test_valid_file_loads_in_official_order(root, tmp_path):
    examples = load_examples("dev", root)
    path = write(tmp_path / "p.jsonl", [line(e, e.gold_sql) for e in reversed(examples)])
    records, warnings = load_predictions(path, examples)
    assert [r["id"] for r in records] == ["dev_0000", "dev_0001", "dev_0002"]
    assert any("order" in w for w in warnings)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda rs: rs[:2], "have no prediction"),
        (lambda rs: rs + [rs[0]], "duplicate id dev_0000"),
        (lambda rs: rs + [{**rs[0], "id": "dev_9999"}], "unknown id"),
        (lambda rs: [{**rs[0], "id": "train_0000"}] + rs[1:], "unknown id"),
        (lambda rs: [{k: v for k, v in rs[0].items() if k != "id"}] + rs[1:], "missing field 'id'"),
        (lambda rs: [{**rs[0], "pred_sql": ""}] + rs[1:], "empty string"),
        (lambda rs: [{**rs[0], "status": "great"}] + rs[1:], "status 'great'"),
        (lambda rs: [{**rs[0], "pred_sql": None}] + rs[1:], 'status is "ok" but pred_sql is null'),
        (lambda rs: [{**rs[0], "db_id": "pets_1"}] + rs[1:], "does not match"),
        (lambda rs: [{**rs[0], "attempts": "1"}] + rs[1:], "'attempts' should be int"),
        (lambda rs: [{**rs[0], "run_id": "other"}] + rs[1:], "disagree on run_id"),
    ],
)
def test_bad_files_are_rejected(root, tmp_path, mutate, message):
    examples = load_examples("dev", root)
    path = write(tmp_path / "p.jsonl", mutate([line(e, e.gold_sql) for e in examples]))
    with pytest.raises(PredictionFileError) as error:
        load_predictions(path, examples)
    assert any(message in problem for problem in error.value.problems), error.value.problems


def test_invalid_json_is_rejected(root, tmp_path):
    examples = load_examples("dev", root)
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": "dev_0000",\n', encoding="utf-8")
    with pytest.raises(PredictionFileError, match="not valid JSON"):
        load_predictions(path, examples)


def test_partial_allows_missing_but_not_duplicates(root, tmp_path):
    examples = load_examples("dev", root)
    path = write(tmp_path / "p.jsonl", [line(examples[1], examples[1].gold_sql)])
    records, warnings = load_predictions(path, examples, partial=True)
    assert [r["id"] for r in records] == ["dev_0001"]
    assert any("partial" in w for w in warnings)

    path = write(tmp_path / "p.jsonl", [line(examples[1], "SELECT 1")] * 2)
    with pytest.raises(PredictionFileError, match="duplicate"):
        load_predictions(path, examples, partial=True)


# ------------------------------------------------------------------ cleanup


@pytest.mark.parametrize(
    "raw, cleaned",
    [
        ("SELECT  a\n FROM\tt ;", "SELECT a FROM t"),
        ("SELECT a FROM t;;", "SELECT a FROM t"),
        ("SELECT a FROM t WHERE b = 'x  \n y'", "SELECT a FROM t WHERE b = 'x  \n y'"),
        ("SELECT a FROM t WHERE b = 'it''s  ok'  ", "SELECT a FROM t WHERE b = 'it''s  ok'"),
        (" ; ", None),
        (None, None),
    ],
)
def test_clean_sql(raw, cleaned):
    assert clean_sql(raw) == cleaned


# ------------------------------------------------------------------ scoring


@pytest.fixture
def scored(root):
    evaluator = SpiderEvaluator(root=root)
    examples = load_examples("dev", root)

    def score(index, pred_sql, status=None):
        return evaluator.score(examples[index], line(examples[index], pred_sql, status))

    return score


def test_gold_scores_full_marks(scored):
    for i in range(len(GOLD)):
        s = scored(i, GOLD[i][1])
        assert (s.em, s.ex, s.val, s.parse_ok) == (1, 1, 1, True)


def test_hardness_comes_from_official_rules(scored):
    assert [scored(i, GOLD[i][1]).hardness for i in range(3)] == ["easy", "medium", "easy"]


def test_equivalent_query_passes_em_and_ex(scored):
    s = scored(1, "select customer.name from customer join orders on orders.cid = customer.id where orders.amount > 10")
    assert (s.em, s.ex, s.val) == (1, 1, 1)


def test_ex_without_em(scored):
    # Same rows, different structure.
    s = scored(0, "SELECT count(oid) FROM orders WHERE oid > 0")
    assert (s.em, s.ex, s.val) == (0, 1, 1)


def test_em_ignores_values_but_ex_does_not(scored):
    s = scored(1, GOLD[1][1].replace("> 10", "> 25"))
    assert (s.em, s.ex, s.val) == (1, 0, 1)


def test_row_order_matters_only_with_order_by(scored):
    assert scored(2, "SELECT name FROM customer ORDER BY name ASC").ex == 0
    s = scored(1, GOLD[1][1] + " ORDER BY T2.name DESC")  # gold has no ORDER BY
    assert s.ex == 1


def test_failures_score_zero(scored):
    for pred, status in [(None, "no_sql"), (None, "gate_failed"), ("SELEC name FROM customer", None)]:
        s = scored(0, pred, status)
        assert (s.em, s.ex, s.val) == (0, 0, 0)
    s = scored(0, "SELECT nope FROM orders")
    assert (s.em, s.ex, s.val, s.exec_status) == (0, 0, 0, "error")
    assert "nope" in s.exec_error


def test_writes_are_blocked_and_database_is_untouched(root, scored):
    db = root / "database" / "shop" / "shop.sqlite"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    for sql in ["DROP TABLE orders", "DELETE FROM orders", "UPDATE customer SET name = 'x'"]:
        s = scored(0, sql)
        assert (s.ex, s.val) == (0, 0)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert scored(0, GOLD[0][1]).ex == 1


def test_ex_checks_every_database_in_the_folder(root, scored):
    # A test-suite style extra database where count(*) and count(oid) differ.
    extra = root / "database" / "shop" / "shop_variant.sqlite"
    connection = sqlite3.connect(extra)
    connection.execute("CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT)")
    connection.execute("CREATE TABLE orders (oid INTEGER, cid INTEGER, amount REAL)")
    connection.execute("INSERT INTO orders VALUES (NULL, 1, 1)")
    connection.commit()
    connection.close()
    assert scored(0, "SELECT count(oid) FROM orders").ex == 0
    assert scored(0, GOLD[0][1]).ex == 1


def test_summary_and_table(scored):
    scores = [
        scored(0, GOLD[0][1]),
        scored(1, None),
        scored(2, "SELECT 'x'"),
    ]

    metrics = summarize(scores)
    overall = metrics["levels"]["all"]

    # Verify evaluation metrics.
    assert overall["count"] == 3
    assert overall["em"] == pytest.approx(1 / 3)
    assert overall["val"] == pytest.approx(2 / 3)

    assert metrics["levels"]["hard"] == {
        "count": 0,
        "em": None,
        "ex": None,
        "val": None,
    }

    assert metrics["status_counts"] == {
        "ok": 2,
        "no_sql": 1,
    }

    # Verify formatted table content.
    table = format_metrics_table(metrics)

    overall_row = next(
        line
        for line in table.splitlines()
        if line.startswith("| Overall")
    )

    cells = [
        cell.strip()
        for cell in overall_row.strip("|").split("|")
    ]

    assert cells == [
        "Overall",
        "3",
        "33.3",
        "33.3",
        "66.7",
    ]


def test_broken_sql_cases_keep_literals():
    gold = "SELECT name FROM singer WHERE country = 'New  York'"
    assert "'New  York'" in broken_sql(gold, "reformatted")
    assert broken_sql(gold, "syntax_error").startswith("SELEC name")
    assert "FROM no_such_table" in broken_sql(gold, "unknown_table")
    assert broken_sql(gold, "no_sql") is None


def test_cli_end_to_end(root, tmp_path):
    examples = load_examples("dev", root)
    gold_dir, broken_dir = make_sanity_runs(examples, tmp_path / "runs", "dev")
    env = {**__import__("os").environ, "SPIDER_DIR": str(root)}
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "evaluate.py"), str(gold_dir), str(broken_dir), "--quiet"],
        capture_output=True, text=True, env=env, cwd=REPO,
    )
    assert done.returncode == 0, done.stderr
    assert "## Comparison" in done.stdout
    metrics = json.loads((gold_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metrics"]["levels"]["all"]["ex"] == 1.0
    assert len((gold_dir / "eval" / "per_example.jsonl").read_text(encoding="utf-8").splitlines()) == 3

    # A rejected file makes the exit code 1.
    predictions = gold_dir / "predictions.jsonl"
    predictions.write_text(predictions.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "evaluate.py"), str(gold_dir), "--quiet"],
        capture_output=True, text=True, env=env, cwd=REPO,
    )
    assert done.returncode == 1
    assert "REJECTED" in done.stderr


# ------------------------------------------------------------------ real Spider


@pytest.mark.skipif(not (data_root() / "dev.json").exists(), reason="Spider not downloaded")
def test_real_dev_gold_and_broken_runs(tmp_path):
    examples = load_examples("dev")
    evaluator = SpiderEvaluator()
    gold_dir, broken_dir = make_sanity_runs(examples, tmp_path, "dev")

    gold_records, _ = load_predictions(gold_dir / "predictions.jsonl", examples)
    gold_scores = [evaluator.score(e, r) for e, r in zip(examples, gold_records)]
    gold = summarize(gold_scores)["levels"]
    assert gold["all"] == {"count": 1034, "em": 1.0, "ex": 1.0, "val": 1.0}
    # Official dev hardness split.
    assert [gold[lvl]["count"] for lvl in ("easy", "medium", "hard", "extra")] == [248, 446, 174, 166]

    broken_records, _ = load_predictions(broken_dir / "predictions.jsonl", examples)
    for example, record in zip(examples, broken_records):
        s = evaluator.score(example, record)
        assert (s.em, s.ex, s.val) == BROKEN_CASES[record["sanity_case"]], (example.id, record["sanity_case"])
