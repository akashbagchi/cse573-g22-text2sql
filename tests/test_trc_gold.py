import json
from pathlib import Path

import pytest

from text2sql.spider import data_root
from text2sql.trc import parse_trc
from text2sql.trc_gold import GOLD_PATH, fewshot_pool, gold_sql_key, load_gold_trc, trc_features

REPO = Path(__file__).resolve().parent.parent
FIELDS = {"id", "covers", "db_id", "question", "gold_sql", "trc", "fewshot_ok", "note", "features"}


def test_gold_sql_key_keeps_literal_case():
    assert gold_sql_key("SELECT  a FROM t WHERE b = 'X';") == gold_sql_key("select a from T where B = 'X'")
    assert gold_sql_key("SELECT a FROM t WHERE b = 'X'") != gold_sql_key("SELECT a FROM t WHERE b = 'x'")
    assert gold_sql_key('SELECT a FROM t WHERE b = "Asia"') != gold_sql_key('SELECT a FROM t WHERE b = "asia"')


def test_trc_features():
    f = trc_features("{ DISTINCT st.lname | student(st) AND EXISTS hp (has_pet(hp) AND hp.stuid = st.stuid "
                     "AND EXISTS p (pets(p) AND p.petid = hp.petid AND (p.pettype = 'cat' OR p.name LIKE 'a%'))) }")
    assert f["relations"] == 3 and f["exists_depth"] == 2
    assert f["distinct"] and f["or"] and f["like"] and not f["between"] and f["projected"] == 1
    assert trc_features("{ s.a | s(s) AND s.x != s.y }")["attr_vs_attr"]


def test_gold_file_is_well_formed():
    gold = load_gold_trc()
    assert 50 <= len(gold)
    ids = [i for g in gold for i in g["covers"]]
    assert len(ids) == len(set(ids)), "an id is covered twice"
    subset = json.loads((REPO / "reports" / "trc_subset" / "dev_trc_subset.json").read_text(encoding="utf-8"))
    assert sorted(ids) == sorted(subset["ids"])
    for g in gold:
        assert set(g) == FIELDS, g["id"]
        assert g["id"] == g["covers"][0]
        parse_trc(g["trc"])  # raises on a syntax error
        assert g["features"] == trc_features(g["trc"]), g["id"]
        if not g["fewshot_ok"]:
            assert g["note"], f"{g['id']}: say why it is not a good few-shot example"


def test_fewshot_pool_excludes_database_and_bad_examples():
    gold = load_gold_trc()
    pool = fewshot_pool(gold, exclude_db="pets_1")
    assert pool and all(g["fewshot_ok"] and g["db_id"] != "pets_1" for g in pool)
    assert len(fewshot_pool(gold)) == sum(g["fewshot_ok"] for g in gold)


@pytest.mark.skipif(not (data_root() / "dev.json").exists(), reason="Spider not downloaded")
def test_gold_trc_matches_gold_sql():
    from text2sql.evaluation import SpiderEvaluator
    from text2sql.spider import load_examples, load_schemas
    from text2sql.trc_gold import check_gold_trc
    from text2sql.trc_subset import load_subset

    examples = load_examples("dev")
    subset = load_subset(REPO / "reports" / "trc_subset" / "dev_trc_subset.json", examples)
    report = check_gold_trc(load_gold_trc(GOLD_PATH), subset, examples, load_schemas(), SpiderEvaluator())
    assert report["ok"], report["problems"][:5]
    assert report["counts"]["ex"] == report["counts"]["em"] == len(subset["ids"])
