import pytest

from text2sql.rq3_analysis import GATE_ERROR_TYPES, classify_gate_error, compare, format_tables, mcnemar_exact, paired


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) is None
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2 ** 10)
    assert mcnemar_exact(22, 13) == pytest.approx(0.175, abs=0.001)


def test_paired_counts():
    p = paired([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert (p["both"], p["only_trc"], p["only_direct"], p["neither"]) == (1, 2, 1, 1)


@pytest.mark.parametrize(
    "gate, error, trc, expected",
    [
        ("parse", "G1 parse check failed: col 23: expected '}' to close the query but found ','",
         "{ p.a | r(x), s(p) }", "comma_for_and"),
        ("parse", "G1 parse check failed: col 63: expected var.attribute, a number or a string but found '('",
         "{ s.a | s(s) AND s.b = (SELECT b FROM t) }", "sql_in_trc"),
        ("parse", "G1 parse check failed: col 44: expected a comparison operator (=, !=) but found 'NOT'",
         "{ p.a | p(p) AND p.id NOT EXISTS q (q(q)) }", "sql_in_trc"),
        ("parse", "G1 parse check failed: col 158: expected ')' to close the quantifier body but found '}'",
         "{ b.id | battle(b) AND EXISTS s (ship(s) AND s.x = 1 }", "unclosed"),
        ("parse", "G1 parse check failed: col 89: expected a comparison operator but found '.'",
         "{ p.a | p(p) AND p.b > 1.c }", "other_parse"),
        ("schema", "G2 schema check failed: relation 'cars_data' (variable c) has no attribute 'Make'; its attributes are: Id",
         "{ c.a | cars_data(c) AND c.Make = 'x' }", "misattributed_attribute"),
        ("schema", "G2 schema check failed: relation 'model_list' (variable m) has no attribute 'Model_year'",
         "{ m.a | model_list(m) }", "hallucinated_attribute"),
        ("schema", "G2 schema check failed: unknown relation 'student'; relations are: Students", "{ s.a | student(s) }",
         "unknown_relation"),
        ("schema", "G2 schema check failed: relation atom T(T) cannot appear inside OR or NOT; bind 'T' ...",
         "{ T.a | T(T) AND T.b = 1 OR T.b = 2 }", "binding_in_or"),
        ("schema", "G2 schema check failed: tuple variable 'x' is not bound; add a conjunct like relation(x)",
         "{ s.a | s(s) AND x.b = 1 }", "variable_binding"),
        ("scope", "G3 scope check failed: aggregation", "{ count(s) | s(s) }", "scope"),
    ],
)
def test_classify_gate_error(gate, error, trc, expected):
    assert classify_gate_error(gate, error, trc, {"make", "id", "a", "b"}) == expected
    assert expected in GATE_ERROR_TYPES


def _row(i, ex, passed=True, failure=None, first=None, attempts=1, sql="SELECT name FROM singer"):
    return {"id": i, "db_id": "concert_singer", "question": "q", "gold_sql": "SELECT name FROM singer",
            "pred_sql": sql if passed else None, "ex": ex, "em": ex, "val": int(passed), "exec_status": "ok",
            "exec_error": None, "passed_gates": passed, "failure": failure, "first_failure": first,
            "attempts": attempts, "repaired": passed and attempts > 1, "hardness": "easy"}


def test_compare_on_toy_runs():
    trc = [_row("a", 1), _row("b", 0, False, "parse", "parse", 2), _row("c", 1, attempts=2, first="schema"),
           _row("d", 0, sql="SELECT age FROM singer")]
    direct = [_row(i, ex) for i, ex in zip("abcd", [1, 1, 0, 0])]
    records = {r["id"]: {"id": r["id"], "db_id": "concert_singer", "question": "q",
                         "intermediate": {"tries": [{"trc": "{ s.name | singer(s), x }",
                                                     "gate_failed": "parse",
                                                     "error": "G1 parse check failed: expected '}' but found ','"}]}}
               for r in trc}
    r = compare(trc, direct, records, {"concert_singer": {"name", "age"}})
    assert r["headline"]["trc"]["cov"] == 0.75 and r["headline"]["direct"]["ex"] == 0.5
    assert r["paired_ex"]["only_trc"] == 1 and r["paired_ex"]["only_direct"] == 1
    assert r["paired_ex_on_passed"]["n"] == 3
    assert r["repair"]["retried"] == 2 and r["repair"]["succeeded"] == 1
    assert r["gate_error_types"] == {"comma_for_and": 1}
    assert r["primary_categories"]["trc"] == {"gate:parse": 1, "schema_linking": 1}
    assert r["only_trc_right"] == ["c"] and r["only_direct_right"] == ["b"]
    # "c" was repaired, so without repair only "a" is right; with fallback "b" takes direct SQL's answer
    assert r["secondary"]["without_repair"]["ex"] == 0.25 and r["secondary"]["cov_first_try"] == 0.5
    assert r["secondary"]["fallback"]["ex"] == 0.75
    full = format_tables(r, ("trc_run", "direct_run"), "Held-out ids (4)")
    assert "Held-out ids (4)" in full and "Paired comparison" in full and "By gold SQL structure" in full
    compact = format_tables(r, ("trc_run", "direct_run"), "Development ids", compact=True)
    assert "Paired comparison" in compact and "By gold SQL structure" not in compact

    with pytest.raises(ValueError):
        compare(trc, direct[:3], records)


def test_specific_parse_problem_beats_the_comma_message():
    # same order as scripts/analyze_trc_run.py: a two-argument binding is named before the comma
    error = "G1 parse check failed: col 30: expected '}' to close the query but found ','"
    assert classify_gate_error("parse", error, "{ p.a | Has_Pet(x, y), Student(s) }") == "malformed_binding"
    assert classify_gate_error("parse", error, "{ p.a | Has_Pet(x), Student(s), p.b = 1 }") == "comma_for_and"
