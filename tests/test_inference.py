"""Tests for text2sql.inference.

Every model reply below is a hand-written FIXTURE that imitates the shapes models
tend to produce. None of them is real model output or a real result.
"""

import json

import pytest

from text2sql.evaluation import load_predictions, load_run_info
from text2sql.inference import (
    build_flant5_prompt,
    build_mistral_prompt,
    extract_sql,
    flant5_schema_text,
    load_schema_entries,
    parse_ollama_ps,
    run_inference,
)
from text2sql.spider import data_root, load_examples

needs_spider = pytest.mark.skipif(not (data_root() / "dev.json").is_file(), reason="Spider is not downloaded")

# (FIXTURE reply, expected extracted SQL)
EXTRACT_CASES = [
    # plain SQL, nothing around it
    ("SELECT count(*) FROM singer", "SELECT count(*) FROM singer"),
    # trailing semicolon is dropped, case is kept as written
    ("select name from singer;", "select name from singer"),
    # fenced with a language tag
    ("```sql\nSELECT name FROM singer\n```", "SELECT name FROM singer"),
    # fenced without a tag, with chatter around it
    ("Here is the query:\n```\nSELECT a FROM t;\n```\nHope this helps!", "SELECT a FROM t"),
    # prose before, SQL on its own line, prose after a blank line
    (
        "Sure! The answer is:\n\nSELECT a\nFROM t\nWHERE b = 1\n\nThis query selects a.",
        "SELECT a\nFROM t\nWHERE b = 1",
    ),
    # two statements: only the first is kept
    ("SELECT a FROM t; SELECT b FROM u;", "SELECT a FROM t"),
    # a ';' inside a string literal does not end the query
    ("SELECT a FROM t WHERE b = 'x;y'", "SELECT a FROM t WHERE b = 'x;y'"),
    # a blank line inside a literal does not end the query
    ("SELECT a FROM t WHERE b = 'x\n\ny'", "SELECT a FROM t WHERE b = 'x\n\ny'"),
    # WITH queries
    ("WITH c AS (SELECT 1) SELECT * FROM c", "WITH c AS (SELECT 1) SELECT * FROM c"),
    # SQL after an inline lead-in on the same line
    ("The query is: SELECT a FROM t", "SELECT a FROM t"),
    # a fence that holds no SQL is skipped; the SQL later is found
    ("```text\nno query here\n```\nSELECT a FROM t", "SELECT a FROM t"),
    # the word "with" in ordinary English is not SQL
    ("I cannot help with that.", None),
    # nothing usable
    ("", None),
    ("   \n  ", None),
    (None, None),
    ("Sorry, I do not know.", None),
]


@pytest.mark.parametrize("reply, expected", EXTRACT_CASES)
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected


def test_never_returns_empty_string():
    for reply, _ in EXTRACT_CASES:
        assert extract_sql(reply) != ""


# --------------------------------------------------------------------------- prompts

# FIXTURE schema entry (hand-written, same shape as one tables.json entry)
TINY_SCHEMA = {
    "db_id": "tiny",
    "table_names_original": ["singer", "concert"],
    "column_names_original": [[-1, "*"], [0, "id"], [0, "name"], [1, "singer_id"]],
    "column_types": ["text", "number", "text", "number"],
    "primary_keys": [1],
    "foreign_keys": [[3, 1]],
}


def test_flant5_schema_text_matches_model_card_format():
    assert flant5_schema_text(TINY_SCHEMA) == "singer(id,name), concert(singer_id)"
    assert build_flant5_prompt(TINY_SCHEMA, "How many singers?") == (
        "convert question and table into SQL query. tables: singer(id,name), concert(singer_id). "
        "question: How many singers?"
    )


def test_mistral_prompt_uses_serialize_schema():
    prompt = build_mistral_prompt(TINY_SCHEMA, "How many singers?")
    assert "Database: tiny" in prompt and "FK -> singer.id" in prompt
    assert prompt.endswith("Question: How many singers?\nSQL:")


def test_parse_ollama_ps():
    # FIXTURE: hand-written text in the shape `ollama ps` prints
    output = (
        "NAME              ID              SIZE      PROCESSOR    CONTEXT    UNTIL\n"
        "mistral:latest    6577803aa9a0    5.6 GB    100% GPU     4096       4 minutes from now\n"
    )
    assert parse_ollama_ps(output, "mistral") == "100% GPU"
    assert parse_ollama_ps("", "mistral") is None


# --------------------------------------------------------------------------- run writer


class FakeBackend:
    """FIXTURE backend: replays hand-written replies; the last examples fail on purpose."""

    prompt_version = "fake_v0"
    schema_format_version = "fake_schema_v0"
    decoding = {"fake": True}

    def __init__(self):
        self.calls = 0

    def build_prompt(self, entry, question):
        return question

    def generate(self, prompt):
        self.calls += 1
        if self.calls == 2:
            return "I am not able to answer that."  # -> no_sql
        if self.calls == 3:
            raise TimeoutError("fixture timeout")  # -> timeout
        if self.calls == 4:
            raise RuntimeError("fixture crash")  # -> error
        return "```sql\nSELECT count(*) FROM singer;\n```"

    def model_string(self):
        return "fake-model"

    def notes(self):
        return "fixture backend"


@needs_spider
def test_run_writer_output_is_accepted_by_the_evaluator(tmp_path):
    result = run_inference("flant5", FakeBackend(), "dev", limit=5, runs_dir=tmp_path, progress=False)
    run_dir = result["run_dir"]
    examples = load_examples("dev")
    records, _ = load_predictions(run_dir / "predictions.jsonl", examples, partial=True)  # raises if the format is wrong

    assert [r["id"] for r in records] == [f"dev_{i:04d}" for i in range(5)]  # dev order, one line each
    assert [r["status"] for r in records] == ["ok", "no_sql", "timeout", "error", "ok"]
    assert records[0]["pred_sql"] == "SELECT count(*) FROM singer"
    assert records[1]["pred_sql"] is None and records[2]["pred_sql"] is None  # null, never ""
    assert "fixture crash" in records[3]["raw_output"]
    assert all(isinstance(r["raw_output"], str) and r["attempts"] == 1 and r["intermediate"] is None for r in records)

    info = load_run_info(run_dir)
    assert info["run_id"] == result["run_id"] == records[0]["run_id"] and info["split"] == "dev"
    assert set(info) >= {
        "run_id", "system", "model", "split", "prompt_version", "schema_format_version",
        "decoding", "git_commit", "created", "notes",
    }


@needs_spider
def test_run_writer_refuses_to_overwrite(tmp_path):
    run_inference("flant5", FakeBackend(), "dev", limit=1, runs_dir=tmp_path, progress=False)
    with pytest.raises(FileExistsError):
        run_inference("flant5", FakeBackend(), "dev", limit=1, runs_dir=tmp_path, progress=False)


@needs_spider
def test_flant5_prompt_builds_for_every_dev_database():
    entries = load_schema_entries()
    for example in load_examples("dev"):
        prompt = build_flant5_prompt(entries[example.db_id], example.question)
        assert prompt.startswith("convert question and table into SQL query. tables: ")
