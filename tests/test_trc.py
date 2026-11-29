import json
from pathlib import Path

import pytest

from text2sql.spider import Column, ForeignKey, Schema, Table, data_root
from text2sql.trc import TRCParseError, compile_trc, extract_trc, parse_trc
from text2sql.trc.ast import Between, Membership, Quantifier

SPEC = Path(__file__).resolve().parent.parent / "text2sql" / "trc" / "spec_examples.json"


def _col(name, type_="text", pk=False):
    return Column(name=name, display_name=name.lower(), type=type_, is_primary_key=pk)


SCHEMA = Schema(
    db_id="toy",
    tables=(
        Table("singer", "singer", (_col("Singer_ID", "number", True), _col("Name"), _col("Country"), _col("Age", "number"))),
        Table("concert", "concert", (_col("concert_ID", "number", True), _col("concert_Name"), _col("Year"))),
        Table("singer_in_concert", "singer in concert", (_col("concert_ID", "number"), _col("Singer_ID", "text"))),
    ),
    foreign_keys=(
        ForeignKey("singer_in_concert", "Singer_ID", "singer", "Singer_ID"),
        ForeignKey("singer_in_concert", "concert_ID", "concert", "concert_ID"),
    ),
)


def ok(trc, **kw):
    r = compile_trc(trc, SCHEMA, **kw)
    assert r.ok, r.error_message()
    return r.sql


def fails(trc):
    r = compile_trc(trc, SCHEMA)
    assert not r.ok
    return r


# ------------------------------------------------------------------ G1 parse


def test_parse_ascii_and_unicode_agree():
    a = parse_trc("{ s.name | singer(s) AND EXISTS c (concert(c) AND c.year = 2014) }")
    b = parse_trc("{ s.name | singer(s) ∧ ∃ c (concert(c) ∧ c.year = 2014) }")
    assert a == b
    assert isinstance(a.body.parts[1], Quantifier)


def test_exists_in_is_desugared_to_membership():
    q = parse_trc("{ s.name | singer(s) AND EXISTS c IN concert (c.year = 2014) }")
    inner = q.body.parts[1]
    assert inner.body.parts[0] == Membership("concert", "c")


def test_between_and_not_equal_spellings():
    q = parse_trc("{ s.name | singer(s) AND s.age BETWEEN 20 AND 30 AND s.country <> 'France' AND s.age ≠ 3 }")
    assert isinstance(q.body.parts[1], Between)
    assert q.body.parts[2].op == "!=" and q.body.parts[3].op == "!="


@pytest.mark.parametrize(
    "text",
    [
        "s.name | singer(s)",  # no braces
        "{ s.name singer(s) }",  # no bar
        "{ s.name | singer(s) AND }",
        "{ s.name | singer(s) AND s.age > }",
        "{ s.name | singer(s) AND name = 'x' }",  # attribute without a variable
        "{ s.name | singer(s) } trailing",
        "",
    ],
)
def test_parse_errors_are_g1(text):
    r = compile_trc(text, SCHEMA, extract=False)
    assert (r.gate, r.category) == ("G1", "parse")
    with pytest.raises(TRCParseError):
        parse_trc(text)


def test_extract_trc_from_model_output():
    raw = "Here is the TRC:\n```trc\n{ s.name | singer(s) AND s.name = 'a}b' }\n```\nDone."
    assert extract_trc(raw) == "{ s.name | singer(s) AND s.name = 'a}b' }"
    assert extract_trc("no query here") is None
    assert compile_trc("no query here", SCHEMA).gate == "G1"


# ------------------------------------------------------------------ G2 schema


@pytest.mark.parametrize(
    "trc, needle",
    [
        ("{ s.name | singers(s) }", "unknown relation 'singers'"),
        ("{ s.nme | singer(s) }", "has no attribute 'nme'"),
        ("{ s.name | singer(s) AND c.year = 2014 }", "'c' is not bound"),
        ("{ s.name | singer(s) AND singer(s) }", "bound more than once"),
        ("{ s.name | singer(s) AND EXISTS c (c.year = 1) }", "never given a relation"),
        ("{ s.name | singer(s) AND (concert(c) OR s.age > 3) }", "cannot appear inside OR"),
        ("{ c.year | singer(s) AND EXISTS c (concert(c)) }", "must be bound at the top level"),
        ("{ s.name | singer(s) AND EXISTS c (concert(c)) AND c.year = 1 }", "outside the EXISTS"),
        ("{ s.name | singer(s) AND s.age = 'old' }", "is a number but is compared with the string"),
        ("{ s.name | singer(s) AND concert(c) AND s.age = c.concert_name }", "different types"),
        ("{ s.name | singer(s) AND s.name LIKE s.country }", "LIKE needs a string pattern"),
    ],
)
def test_schema_errors_are_g2(trc, needle):
    r = fails(trc)
    assert (r.gate, r.category) == ("G2", "schema")
    assert needle in r.error_message()


def test_g2_lists_valid_names_for_repair():
    msg = fails("{ s.nme | singer(s) }").error_message()
    assert "Singer_ID, Name, Country, Age" in msg


def test_g2_allows_quoted_numbers_and_fk_type_mismatch():
    ok("{ s.name | singer(s) AND s.age = '30' }")
    # singer_in_concert.Singer_ID is text, singer.Singer_ID a number, but they are a foreign key
    ok("{ s.name | singer(s) AND singer_in_concert(sc) AND sc.singer_id = s.singer_id }")


def test_names_are_case_insensitive_and_canonicalised():
    assert ok("{ S.NAME | SINGER(S) }") == "SELECT T1.Name FROM singer AS T1"


# ------------------------------------------------------------------ G3 scope / nesting


@pytest.mark.parametrize(
    "trc, needle",
    [
        ("{ count(s.name) | singer(s) }", "no aggregation"),
        ("{ s.name | singer(s) AND NOT s.age > 3 }", "negation"),
        ("{ s.name | singer(s) AND NOT EXISTS c (concert(c)) }", "negation"),
        ("{ s.name | singer(s) AND s.name NOT LIKE '%a%' }", "negation"),
        ("{ s.name | singer(s) AND FORALL c (concert(c)) }", "FORALL"),
    ],
)
def test_scope_errors_are_g3(trc, needle):
    r = fails(trc)
    assert (r.gate, r.category) == ("G3", "scope")
    assert needle in r.error_message()


def test_exists_depth_limit():
    two = "{ s.name | singer(s) AND EXISTS sc (singer_in_concert(sc) AND sc.singer_id = s.singer_id AND EXISTS c (concert(c) AND c.concert_id = sc.concert_id)) }"
    ok(two)
    three = "{ s.name | singer(s) AND EXISTS a (singer(a) AND EXISTS b (singer(b) AND EXISTS d (singer(d)))) }"
    r = fails(three)
    assert (r.gate, r.category) == ("G3", "nesting")


# ------------------------------------------------------------------ translator


def test_selection_projection_distinct():
    assert ok("{ DISTINCT s.country | singer(s) AND s.age > 20 }") == (
        "SELECT DISTINCT T1.Country FROM singer AS T1 WHERE T1.Age > 20"
    )


def test_whole_tuple_projection():
    assert ok("{ s | singer(s) }") == "SELECT * FROM singer AS T1"
    assert ok("{ s.* | singer(s) }") == "SELECT * FROM singer AS T1"


def test_joins_follow_links_not_binding_order():
    sql = ok("{ s.name | singer(s) AND concert(c) AND singer_in_concert(sc) AND sc.singer_id = s.singer_id AND sc.concert_id = c.concert_id AND c.year = '2014' }")
    assert sql == (
        "SELECT T1.Name FROM singer AS T1 JOIN singer_in_concert AS T3 ON T3.Singer_ID = T1.Singer_ID "
        "JOIN concert AS T2 ON T3.concert_ID = T2.concert_ID WHERE T2.Year = '2014'"
    )


def test_unlinked_variables_cross_join():
    assert ok("{ s.name, c.year | singer(s) AND concert(c) }") == (
        "SELECT T1.Name, T2.Year FROM singer AS T1 JOIN concert AS T2"
    )


def test_or_inside_and_keeps_parentheses():
    assert ok("{ s.name | singer(s) AND s.age > 3 AND (s.country = 'a' OR s.country = 'b') }") == (
        "SELECT T1.Name FROM singer AS T1 WHERE T1.Age > 3 AND (T1.Country = 'a' OR T1.Country = 'b')"
    )


def test_exists_join_mode_unnests():
    trc = "{ s.name | singer(s) AND EXISTS sc (singer_in_concert(sc) AND sc.singer_id = s.singer_id) }"
    assert ok(trc) == "SELECT T1.Name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T2.Singer_ID = T1.Singer_ID"


def test_exists_subquery_mode():
    trc = "{ s.name | singer(s) AND EXISTS sc (singer_in_concert(sc) AND sc.singer_id = s.singer_id AND sc.concert_id = 1) }"
    assert ok(trc, exists_mode="subquery") == (
        "SELECT T1.Name FROM singer AS T1 WHERE T1.Singer_ID IN "
        "(SELECT T2.Singer_ID FROM singer_in_concert AS T2 WHERE T2.concert_ID = 1)"
    )
    uncorrelated = "{ s.name | singer(s) AND EXISTS c (concert(c) AND c.year = '2014') }"
    assert ok(uncorrelated, exists_mode="subquery") == (
        "SELECT T1.Name FROM singer AS T1 WHERE EXISTS (SELECT * FROM concert AS T2 WHERE T2.Year = '2014')"
    )


def test_exists_under_or_is_always_a_subquery():
    sql = ok("{ s.name | singer(s) AND (s.age > 60 OR EXISTS sc (singer_in_concert(sc) AND sc.singer_id = s.singer_id)) }")
    assert sql == (
        "SELECT T1.Name FROM singer AS T1 WHERE T1.Age > 60 OR T1.Singer_ID IN "
        "(SELECT T2.Singer_ID FROM singer_in_concert AS T2)"
    )


def test_string_escaping():
    assert ok("{ s.name | singer(s) AND s.name = 'O''Brien' }").endswith("WHERE T1.Name = 'O''Brien'")
    assert ok('{ s.name | singer(s) AND s.name = "JetBlue" }').endswith("WHERE T1.Name = 'JetBlue'")


# ------------------------------------------------------------------ against Spider


@pytest.mark.skipif(not (data_root() / "dev.json").exists(), reason="Spider not downloaded")
def test_spec_examples_match_gold():
    from text2sql.evaluation import SpiderEvaluator
    from text2sql.spider import load_examples, load_schemas

    dev = {e.id: e for e in load_examples("dev")}
    schemas = load_schemas()
    evaluator = SpiderEvaluator()
    for item in json.loads(SPEC.read_text(encoding="utf-8")):
        example = dev[item["id"]]
        result = compile_trc(item["trc"], schemas[example.db_id])
        assert result.ok, (item["id"], result.error_message())
        assert evaluator.execution_match(example, result.sql) == 1, (item["id"], result.sql)
        assert evaluator.exact_match(example, result.sql)[0] == 1, (item["id"], result.sql)
