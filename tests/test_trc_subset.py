import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from text2sql.spider import load_examples
from text2sql.trc_subset import SubsetFileError, check_scope, ids_digest, load_subset, select_subset

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM singer WHERE age > 30",
        "SELECT * FROM singer",
        "SELECT DISTINCT T1.name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id = T2.singer_id"
        " WHERE T1.country = 'France' OR T1.age < 20",
        "SELECT T1.a FROM x AS T1 JOIN y AS T2 ON T1.id = T2.id JOIN z AS T3 ON T2.k = T3.k WHERE T3.v = 1",
        "SELECT name FROM singer WHERE singer_id IN (SELECT singer_id FROM singer_in_concert)",
        "SELECT name FROM singer WHERE EXISTS (SELECT * FROM c WHERE c.id = singer.id)",
        "SELECT x FROM a WHERE y BETWEEN 1 AND 5 AND z LIKE '%a%' AND w IN (1, 2)",
        "SELECT x FROM a WHERE NOT y = 3",
        "SELECT a.x FROM a, b WHERE a.id = b.id",
        "SELECT name AS n FROM singer",
    ],
)
def test_in_scope(sql):
    result = check_scope(sql)
    assert result.in_scope, result.reasons
    assert result.reasons == ()


@pytest.mark.parametrize(
    "sql, reason",
    [
        ("SELECT count(*) FROM singer", "aggregation"),
        ("SELECT name FROM singer WHERE age > (SELECT avg(age) FROM singer)", "aggregation"),
        ("SELECT country FROM singer GROUP BY country", "group_by"),
        ("SELECT country FROM singer GROUP BY country HAVING count(*) > 1", "having"),
        ("SELECT name FROM singer ORDER BY age", "order_by"),
        ("SELECT name FROM singer LIMIT 3", "limit"),
        ("SELECT name FROM a UNION SELECT name FROM b", "set_operation"),
        ("SELECT name FROM a INTERSECT SELECT name FROM b", "set_operation"),
        ("SELECT name FROM a EXCEPT SELECT name FROM b", "set_operation"),
        ("SELECT x FROM a WHERE id IN (SELECT id FROM b WHERE k IN (SELECT k FROM c))", "nesting_too_deep"),
        ("SELECT name FROM singer WHERE id NOT IN (SELECT id FROM c)", "negated_subquery"),
        ("SELECT name FROM singer WHERE NOT EXISTS (SELECT * FROM c WHERE c.id = singer.id)", "negated_subquery"),
        ("SELECT x FROM a WHERE y = (SELECT y FROM b WHERE z = 1)", "unsupported_subquery"),
        ("SELECT x FROM (SELECT x FROM a)", "unsupported_subquery"),
        ("SELECT a.x FROM a LEFT JOIN b ON a.id = b.id", "outer_join"),
        ("SELECT x + 1 FROM a", "computed_projection"),
        ("SELECT 'yes' FROM a", "computed_projection"),
        ("SELECT x FROM a WHERE y * 2 > 4", "arithmetic"),
        ("SELECT x FROM a WHERE lower(name) = 'bo'", "function_call"),
        ("SELECT x FROM a WHERE y IS NULL", "null_test"),
        ("SELECT x FROM a WHERE y IS NOT NULL", "null_test"),
        ("SELEC x FRM", "unparseable"),
    ],
)
def test_out_of_scope(sql, reason):
    result = check_scope(sql)
    assert not result.in_scope
    assert reason in result.reasons, result.reasons


def test_union_is_not_also_an_unsupported_subquery():
    assert check_scope("SELECT name FROM a UNION SELECT name FROM b").reasons == ("set_operation",)


def test_distinct_is_recorded():
    assert check_scope("SELECT DISTINCT name FROM singer").has_distinct
    assert not check_scope("SELECT name FROM singer").has_distinct


# ------------------------------------------------------------------ whole subset

GOLD = [
    "SELECT name FROM customer WHERE id > 1",
    "SELECT count(*) FROM orders",
    "SELECT T2.name FROM orders AS T1 JOIN customer AS T2 ON T1.cid = T2.id WHERE T1.amount > 10",
    "SELECT name FROM customer ORDER BY name DESC",
    "SELECT name FROM customer WHERE id IN (SELECT cid FROM orders)",
    "SELECT name FROM customer WHERE id NOT IN (SELECT cid FROM orders)",
]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "dev.json").write_text(
        json.dumps([{"db_id": "shop", "question": f"q{i}", "query": sql, "sql": {}} for i, sql in enumerate(GOLD)])
    )
    return tmp_path


def test_select_subset(root):
    examples = load_examples("dev", root)
    subset = select_subset(examples)
    assert subset.ids == ["dev_0000", "dev_0002", "dev_0004"]
    assert subset.excluded == {
        "dev_0001": ["aggregation", "computed_projection"],
        "dev_0003": ["order_by"],
        "dev_0005": ["negated_subquery"],
    }
    data = subset.to_json(created="2026-11-28", git_commit=None)
    assert data["counts"]["in_scope"] == 3 and data["counts"]["split_examples"] == 6
    assert data["counts"]["by_structure"] == {"simple": 1, "join": 1, "nested_query": 1}
    assert data["ids_sha256"] == ids_digest(subset.ids)


def test_load_subset_detects_edits(root, tmp_path):
    examples = load_examples("dev", root)
    data = select_subset(examples).to_json(created="2026-11-28", git_commit=None)
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(data))
    assert load_subset(path, examples)["ids"] == ["dev_0000", "dev_0002", "dev_0004"]

    path.write_text(json.dumps({**data, "ids": data["ids"][:2]}))
    with pytest.raises(SubsetFileError, match="changed by hand"):
        load_subset(path, examples)

    changed = [dict(e, gold_sql="SELECT 1") if e["id"] == "dev_0000" else e for e in data["examples"]]
    path.write_text(json.dumps({**data, "examples": changed}))
    with pytest.raises(SubsetFileError, match="differs from Spider"):
        load_subset(path, examples)


def test_script_writes_then_freezes(root, tmp_path):
    out = tmp_path / "subset.json"
    env = {**os.environ, "SPIDER_DIR": str(root)}
    cmd = [sys.executable, str(REPO / "scripts" / "select_trc_subset.py"), "--out", str(out)]

    first = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert json.loads(out.read_text())["ids"] == ["dev_0000", "dev_0002", "dev_0004"]

    again = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert again.returncode == 0 and "up to date" in again.stdout

    # The gold data changes so the ids would change: refused without --force.
    (root / "dev.json").write_text(
        json.dumps([{"db_id": "shop", "question": f"q{i}", "query": sql, "sql": {}} for i, sql in enumerate(GOLD[:3])])
    )
    changed = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert changed.returncode == 1
    assert json.loads(out.read_text())["ids"] == ["dev_0000", "dev_0002", "dev_0004"]
