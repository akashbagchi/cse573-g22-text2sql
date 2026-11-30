import pytest

from text2sql.rq2_analysis import compare_runs, format_tables, transitions
from text2sql.sql_tagger import tag_sql

GOLD = "SELECT name FROM singer WHERE age > 20"
JOIN_GOLD = "SELECT T2.name FROM concert AS T1 JOIN singer AS T2 ON T1.sid = T2.sid WHERE T1.year = 2014"
COLUMNS = {"concert_singer": {"name", "age", "sid", "year", "country"}}


def row(i, pred, ex, gold=GOLD, hardness="easy", exec_status="ok", exec_error=None):
    return {"id": i, "db_id": "concert_singer", "question": "q", "gold_sql": gold, "pred_sql": pred, "ex": ex,
            "em": ex, "val": int(exec_status == "ok"), "exec_status": exec_status, "exec_error": exec_error,
            "hardness": hardness}


def test_transitions():
    t = transitions([1, 1, 0, 0, 0], [1, 0, 1, 1, 0])
    assert (t["both_right"], t["fixed"], t["broken"], t["both_wrong"]) == (1, 2, 1, 1)
    assert t["base_ex"] == 0.4 and t["qlora_ex"] == 0.6


def test_compare_runs():
    base = [
        row("a", GOLD, 1),
        row("b", "SELECT country FROM singer WHERE age > 20", 0),                      # schema linking
        row("c", "SELECT nme FROM singer", 0, exec_status="error", exec_error="no such column: nme"),
        row("d", "SELECT name FROM singer WHERE year = 2014", 0, gold=JOIN_GOLD, hardness="medium"),  # join
    ]
    qlora = [
        row("a", "SELECT name FROM singer WHERE age > 30", 0),                         # broken: condition
        row("b", GOLD, 1),
        row("c", GOLD, 1),
        row("d", "SELECT name FROM singer WHERE year = 2014", 0, gold=JOIN_GOLD, hardness="medium"),
    ]
    tags = {r["id"]: tag_sql(r["gold_sql"]) for r in base}
    r = compare_runs(base, qlora, tags, COLUMNS)

    assert r["transitions"]["fixed"] == 2 and r["transitions"]["broken"] == 1
    assert r["fix_by_base_category"]["schema_linking"]["fix_rate"] == 1.0
    assert r["fix_by_base_category"]["join"] == {
        "base_failures": 1, "fixed": 0, "fix_rate": 0.0, "still_same_category": 1, "still_other_category": 0}
    assert r["qlora_failures"] == {"broken": {"condition": 1}, "still_wrong": {"join": 1}}
    assert r["by_structure"]["join"]["n"] == 1 and r["by_hardness"]["medium"]["fixed"] == 0
    text = format_tables(r, ("base", "qlora"))
    assert "Which base failures QLoRA fixes" in text and "| Join | 1 | 0 | 0.0 |" in text

    with pytest.raises(ValueError):
        compare_runs(base, qlora[:3], tags, COLUMNS)
