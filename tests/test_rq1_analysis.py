import pytest

from text2sql.rq1_analysis import (
    CATEGORIES,
    PRIMARY_ORDER,
    analyze_runs,
    categorize,
    compare_content,
    error_kind,
    format_tables,
    sample_for_review,
)
from text2sql.sql_tagger import tag_sql

GOLD_JOIN = "SELECT T2.name FROM singer_in_concert AS T1 JOIN singer AS T2 ON T1.singer_id = T2.singer_id WHERE T1.year = 2014"
DB_COLUMNS = {"singer_id", "name", "country", "age", "year", "concert_id"}


def row(pred, gold="SELECT name FROM singer WHERE age > 20", ex=0, exec_status="ok", exec_error=None, id_="dev_0000"):
    return {"id": id_, "db_id": "concert_singer", "question": "q", "gold_sql": gold, "pred_sql": pred,
            "ex": ex, "exec_status": exec_status if pred else None, "exec_error": exec_error}


def test_order_lists_hold_the_same_categories():
    assert set(CATEGORIES) == set(PRIMARY_ORDER)


@pytest.mark.parametrize(
    "pred, kwargs, primary",
    [
        (None, {}, "syntax_execution"),
        ("SELEC name FRM singer", {"exec_status": "error", "exec_error": 'near "SELEC": syntax error'}, "syntax_execution"),
        ("SELECT nme FROM singer", {"exec_status": "error", "exec_error": "no such column: nme"}, "schema_hallucination"),
        ("SELECT name FROM singers", {"exec_status": "error", "exec_error": "no such table: singers"}, "schema_hallucination"),
        ("SELECT country FROM singer WHERE age > 20", {}, "schema_linking"),
        ("SELECT name FROM singer WHERE age > 30", {}, "condition"),
        ("SELECT name FROM singer WHERE age < 20", {}, "condition"),
        ("SELECT DISTINCT name FROM singer WHERE age > 20", {}, "other_structure"),
        ("SELECT count(*) FROM singer WHERE age > 20", {}, "aggregation_grouping"),
        ("SELECT name FROM singer WHERE age > 20 UNION SELECT name FROM singer", {}, "nested_query"),
    ],
)
def test_primary_category(pred, kwargs, primary):
    assert categorize(row(pred, **kwargs), DB_COLUMNS)["primary"] == primary


def test_real_column_on_the_wrong_table_is_schema_linking():
    # `year` exists in the database (in concert), just not in singer_in_concert
    r = row("SELECT T2.name FROM singer AS T2 JOIN singer_in_concert AS T1 ON T1.singer_id = T2.singer_id WHERE T1.year = 2014",
            gold=GOLD_JOIN, exec_status="error", exec_error="no such column: T1.year")
    result = categorize(r, DB_COLUMNS)
    assert result["primary"] == "schema_linking"
    assert "schema_hallucination" not in result["categories"] and "syntax_execution" not in result["categories"]
    # without the schema it falls back to the labeler's hallucination label
    assert categorize(r)["primary"] == "schema_hallucination"


def test_missing_join_is_a_join_failure_not_schema_linking():
    result = categorize(row("SELECT name FROM singer WHERE year = 2014", gold=GOLD_JOIN), DB_COLUMNS)
    assert result["primary"] == "join"
    assert "schema_linking" not in result["categories"]


def test_wrong_table_at_same_join_count_is_schema_linking_even_with_structure():
    found = compare_content("SELECT count(*) FROM singer", "SELECT count(*) FROM concert", structural=True)
    assert found == ["schema_linking"]


def test_double_quoted_strings_are_values_not_columns():
    assert compare_content('SELECT name FROM singer WHERE country = "France"',
                           "SELECT name FROM singer WHERE country = 'France'") == []
    assert compare_content('SELECT name FROM singer WHERE country = "France"',
                           "SELECT name FROM singer WHERE country = 'Spain'") == ["condition"]


def test_error_kind():
    assert error_kind(row("SELECT a", exec_status="error", exec_error="OperationalError: ambiguous column name: id")) \
        == "ambiguous column name"
    assert error_kind(row("SELECT", exec_status="error", exec_error='OperationalError: near "FROM": syntax error')) \
        == "syntax error"
    assert error_kind(row(None)) == "no SQL"


def test_analyze_runs_and_tables():
    gold_rows = [
        row("SELECT name FROM singer WHERE age > 20", ex=1, id_="dev_0000"),
        row("SELECT name FROM singer WHERE year = 2014", gold=GOLD_JOIN, id_="dev_0001"),
        row("SELECT country FROM singer WHERE age > 20", id_="dev_0002"),
    ]
    tags = {r["id"]: tag_sql(r["gold_sql"]) for r in gold_rows}
    analysis = analyze_runs({"a": gold_rows, "b": gold_rows}, tags, {"concert_singer": DB_COLUMNS})
    a = analysis["a"]
    assert a["failed"] == 2 and a["ex"] == pytest.approx(1 / 3)
    assert a["category_primary"]["join"] == 1 and a["category_primary"]["schema_linking"] == 1
    assert a["by_structure"]["join"]["failed"] == 1 and a["by_structure"]["simple"]["failed"] == 1
    assert a["ex_by_structure"]["simple"] == {"count": 2, "ex": 0.5}
    text = format_tables(analysis)
    assert "failure category × gold SQL structure" in text and "| JOIN | 1 |" in text
    sample = sample_for_review(analysis, per_cell=5)
    assert len(sample) == 4 and {s["system"] for s in sample} == {"a", "b"}


def test_missing_projected_column_is_schema_linking():
    # the dropped column still appears in WHERE, so only the SELECT list shows it
    assert compare_content("SELECT role_code, city FROM professionals WHERE city LIKE '%West%'",
                           "SELECT role_code FROM professionals WHERE city LIKE '%West%'") == ["schema_linking"]


def test_literal_case_matters_and_group_keys_are_compared():
    assert compare_content("SELECT d FROM courses WHERE name = 'math'",
                           'SELECT d FROM courses WHERE name = "Math"') == ["condition"]
    assert "aggregation_grouping" in compare_content(
        "SELECT T1.name FROM c AS T1 JOIN o AS T2 ON T1.id = T2.cid GROUP BY T2.cid ORDER BY count(*) DESC LIMIT 1",
        "SELECT T1.name FROM c AS T1 JOIN o AS T2 ON T1.id = T2.cid GROUP BY T1.name ORDER BY count(*) DESC LIMIT 1")


def test_wrong_join_keys_and_limit_values():
    gold = "SELECT T1.pid FROM p AS T1 JOIN d AS T2 ON T1.document_id = T2.document_id WHERE T2.name = 'x'"
    pred = "SELECT T1.pid FROM p AS T1 JOIN d AS T2 ON T1.pid = T2.document_id WHERE T2.name = 'x'"
    assert "join" in compare_content(gold, pred)
    assert compare_content("SELECT name FROM c ORDER BY pop DESC LIMIT 3",
                           "SELECT name FROM c ORDER BY pop DESC LIMIT 1") == ["other_structure"]


def test_and_instead_of_or_is_a_condition_error():
    assert compare_content("SELECT sum(a) FROM c WHERE k = 'Asia' OR k = 'Europe'",
                           "SELECT sum(a) FROM c WHERE k = 'Asia' AND k = 'Europe'") == ["condition"]


def test_order_by_other_column():
    assert compare_content("SELECT name, b FROM people ORDER BY name ASC",
                           "SELECT name, b FROM people ORDER BY b") == ["other_structure"]
