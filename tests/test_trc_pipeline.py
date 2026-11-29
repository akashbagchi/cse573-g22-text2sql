"""Tests for text2sql.trc_pipeline. No Ollama, no GPU, no network, no Spider download.

Every model reply below is a hand-written FIXTURE, and so are the tiny database and
schema. None of it is real model output or a real result.
"""

import json
import sqlite3

import pytest

from text2sql.evaluation import load_predictions
from text2sql.spider import Column, Example, Schema, Table
from text2sql.trc_evaluation import trc_outcome
from text2sql.trc_gold import fewshot_pool, load_gold_trc
from text2sql.trc_pipeline import build_repair_prompt, build_trc_prompt, run_trc_example, select_shots

# --------------------------------------------------------------------------- FIXTURE data

# FIXTURE: the schema lists a column "ghost" that the database file does not have, so a
# query can pass the TRC checks and still fail to execute.
SCHEMA = Schema(
    db_id="tiny",
    tables=(
        Table(
            name="singer",
            display_name="singer",
            columns=(
                Column(name="name", display_name="name", type="text", is_primary_key=False),
                Column(name="age", display_name="age", type="number", is_primary_key=False),
                Column(name="ghost", display_name="ghost", type="text", is_primary_key=False),
            ),
        ),
    ),
    foreign_keys=(),
)

ENTRY = {
    "db_id": "tiny",
    "table_names_original": ["singer"],
    "column_names_original": [[-1, "*"], [0, "name"], [0, "age"], [0, "ghost"]],
    "column_types": ["text", "text", "number", "text"],
    "primary_keys": [],
    "foreign_keys": [],
}

EXAMPLE = Example(
    id="dev_0000",
    split="dev",
    index=0,
    source_file="dev.json",
    db_id="tiny",
    question="Which singers are older than 30?",
    gold_sql="SELECT name FROM singer WHERE age > 30",
    spider_sql={},
)

GOOD = "{ s.name | singer(s) AND s.age > 30 }"  # FIXTURE reply that passes every gate
BAD_PARSE = "I think the answer is a list of singers."  # FIXTURE: no { ... }
BAD_SCHEMA = "{ s.nickname | singer(s) }"  # FIXTURE: unknown attribute
BAD_SCOPE = "{ s.name | singer(s) AND NOT s.age > 30 }"  # FIXTURE: NOT is out of scope
BAD_EXECUTE = "{ s.ghost | singer(s) }"  # FIXTURE: compiles, but the column is not in the file


class FakeBackend:
    """FIXTURE backend: returns the scripted replies in order; an exception is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture(scope="module")
def gold():
    return load_gold_trc()


@pytest.fixture()
def database(tmp_path):
    path = tmp_path / "tiny.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE singer (name TEXT, age INTEGER)")
    connection.execute("INSERT INTO singer VALUES ('Ann', 41), ('Bo', 22)")
    connection.commit()
    connection.close()
    return path


def run(backend, database, gold, tmp_path):
    """Run the loop and check the line against both validators the real files go through."""
    line = run_trc_example(EXAMPLE, SCHEMA, ENTRY, backend, gold, database, run_id="mistral7b-trc_fixture_a")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    records, warnings = load_predictions(predictions, [EXAMPLE], partial=True)  # raises if malformed
    assert records == [line] and warnings == []
    outcome = trc_outcome(line)  # raises if the line contradicts itself
    assert set(line) == {
        "id", "db_id", "question", "system", "run_id", "status", "pred_sql", "raw_output",
        "intermediate", "attempts", "latency_ms", "fewshot_ids",
    }
    assert line["system"] == "mistral7b-trc" and len(line["fewshot_ids"]) == 6
    assert len(line["intermediate"]["tries"]) == line["attempts"] == len(backend.prompts)
    return line, outcome


# --------------------------------------------------------------------------- the loop


def test_passes_on_the_first_try(database, gold, tmp_path):
    line, outcome = run(FakeBackend(GOOD), database, gold, tmp_path)
    assert line["status"] == "ok" and line["attempts"] == 1
    assert line["pred_sql"].startswith("SELECT") and line["raw_output"] == GOOD
    assert line["intermediate"]["trc"] == GOOD and line["intermediate"]["gate_failed"] is None
    assert outcome.passed and not outcome.repaired


def test_schema_failure_then_repaired(database, gold, tmp_path):
    backend = FakeBackend(BAD_SCHEMA, GOOD)
    line, outcome = run(backend, database, gold, tmp_path)
    assert line["status"] == "ok" and line["attempts"] == 2
    assert outcome.repaired and outcome.first_failure == "schema"
    first, second = line["intermediate"]["tries"]
    assert first["gate_failed"] == "schema" and "nickname" in first["error"]
    assert second == {"trc": GOOD, "gate_failed": None, "error": None}
    # the repair prompt is the first prompt, then the rejected answer, then the error
    first_prompt, repair_prompt = backend.prompts
    assert repair_prompt.startswith(first_prompt)
    assert repair_prompt.index(BAD_SCHEMA) < repair_prompt.index(first["error"])
    assert repair_prompt.endswith("Write a corrected TRC query. Reply with the TRC query only.")


def test_fails_twice(database, gold, tmp_path):
    line, outcome = run(FakeBackend(BAD_PARSE, BAD_SCOPE), database, gold, tmp_path)
    assert line["status"] == "gate_failed" and line["pred_sql"] is None and line["attempts"] == 2
    assert line["intermediate"]["gate_failed"] == "scope" and line["raw_output"] == BAD_SCOPE
    assert outcome.first_failure == "parse" and outcome.failure == "scope" and not outcome.passed


@pytest.mark.parametrize("empty", ["", "   \n "])
def test_empty_both_times_is_no_sql(database, gold, tmp_path, empty):
    line, outcome = run(FakeBackend(empty, empty), database, gold, tmp_path)
    assert line["status"] == "no_sql" and line["pred_sql"] is None and line["attempts"] == 2
    assert line["intermediate"]["gate_failed"] is None and line["intermediate"]["trc"] is None
    assert outcome.failure == "no_output"


def test_empty_then_good_is_repaired(database, gold, tmp_path):
    line, outcome = run(FakeBackend("", GOOD), database, gold, tmp_path)
    assert line["status"] == "ok" and outcome.repaired and outcome.first_failure == "parse"


def test_gate_failure_then_empty_is_no_sql(database, gold, tmp_path):
    line, outcome = run(FakeBackend(BAD_SCHEMA, ""), database, gold, tmp_path)
    assert line["status"] == "no_sql" and line["raw_output"] == ""
    assert outcome.first_failure == "schema" and outcome.failure == "no_output"


def test_empty_then_gate_failure_is_gate_failed(database, gold, tmp_path):
    line, outcome = run(FakeBackend("", BAD_SCHEMA), database, gold, tmp_path)
    assert line["status"] == "gate_failed" and outcome.failure == "schema"


def test_execute_failure_then_repaired(database, gold, tmp_path):
    backend = FakeBackend(BAD_EXECUTE, GOOD)
    line, outcome = run(backend, database, gold, tmp_path)
    assert line["status"] == "ok" and outcome.repaired and outcome.first_failure == "execute"
    error = line["intermediate"]["tries"][0]["error"]
    assert "ghost" in error and error in backend.prompts[1]


def test_execute_failure_twice_has_no_sql_and_no_fallback(database, gold, tmp_path):
    line, outcome = run(FakeBackend(BAD_EXECUTE, BAD_EXECUTE), database, gold, tmp_path)
    assert line["status"] == "gate_failed" and line["pred_sql"] is None
    assert line["intermediate"]["gate_failed"] == "execute" and outcome.failure == "execute"


def test_direct_sql_reply_is_not_used(database, gold, tmp_path):
    sql = "SELECT name FROM singer"  # FIXTURE: the model answers in SQL instead of TRC
    line, _ = run(FakeBackend(sql, sql), database, gold, tmp_path)
    assert line["status"] == "gate_failed" and line["pred_sql"] is None


def test_timeout_on_the_first_try_is_not_retried(database, gold, tmp_path):
    line, outcome = run(FakeBackend(TimeoutError("fixture timeout")), database, gold, tmp_path)
    assert line["status"] == "timeout" and line["attempts"] == 1 and line["pred_sql"] is None
    assert "fixture timeout" in line["raw_output"] and outcome.failure == "timeout"


def test_model_error_on_the_retry(database, gold, tmp_path):
    line, outcome = run(FakeBackend(BAD_SCHEMA, RuntimeError("fixture crash")), database, gold, tmp_path)
    assert line["status"] == "error" and line["attempts"] == 2
    assert line["intermediate"]["gate_failed"] is None and "fixture crash" in line["raw_output"]
    assert outcome.first_failure == "schema" and outcome.failure == "error"


def test_never_raises_when_the_pipeline_itself_breaks(database):
    line = run_trc_example(EXAMPLE, SCHEMA, ENTRY, FakeBackend(GOOD), [{"broken": True}], database, run_id="x")
    assert line["status"] == "error" and line["attempts"] == 1 and "KeyError" in line["raw_output"]
    trc_outcome(line)


# --------------------------------------------------------------------------- prompts and shots


def test_prompt_order():
    shots = [{"question": "Fixture shot question?", "trc": "{ x.a | t(x) }"}]
    prompt = build_trc_prompt(ENTRY, EXAMPLE.question, shots)
    positions = [
        prompt.index(text)
        for text in ("TRC rules:", "Database: tiny", "Question: Fixture shot question?\nTRC: { x.a | t(x) }")
    ]
    assert positions == sorted(positions)
    assert prompt.endswith(f"Question: {EXAMPLE.question}\nTRC:")
    assert build_repair_prompt(prompt, " { bad } ", "why").startswith(prompt)


def test_select_shots_never_uses_the_same_database_and_is_deterministic(gold):
    assert len({line["db_id"] for line in gold}) > 1
    for line in gold:
        shots = select_shots(line["question"], line["db_id"], gold)
        ids = [shot["id"] for shot in shots]
        assert len(shots) == 6 and len(set(ids)) == 6
        assert all(shot["db_id"] != line["db_id"] and shot["fewshot_ok"] for shot in shots)
        assert ids == [s["id"] for s in select_shots(line["question"], line["db_id"], gold)]
        assert ids == [s["id"] for s in select_shots(line["question"], line["db_id"], gold[::-1])]


def test_select_shots_ranks_by_word_overlap_then_id():
    def entry(i, db, question, ok=True):  # FIXTURE gold line
        return {"id": i, "db_id": db, "question": question, "trc": "{ x.a | t(x) }", "fewshot_ok": ok}

    pool = [
        entry("dev_0005", "other", "list the names of singers"),
        entry("dev_0002", "other", "totally unrelated words here"),
        entry("dev_0001", "other", "totally unrelated words there"),
        entry("dev_0003", "mine", "List the names of all singers"),  # same database: excluded
        entry("dev_0004", "other", "List the names of all singers", ok=False),  # not fit to show
    ]
    shots = select_shots("List the names of all singers", "mine", pool, k=3)
    assert [s["id"] for s in shots] == ["dev_0005", "dev_0001", "dev_0002"]
    assert len(fewshot_pool(pool, exclude_db="mine")) == 3
