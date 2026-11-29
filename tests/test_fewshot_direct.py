"""Tests for text2sql.fewshot_direct. No Ollama, no GPU, no network, no Spider download.

Every example, schema, prediction line and model reply below is a hand-written FIXTURE.
None of it is real model output or a real result.
"""

import json

import pytest

from text2sql.evaluation import SYSTEMS, load_predictions
from text2sql.fewshot_direct import (
    EXAMPLES_HEADER,
    FEWSHOT_K,
    PROMPT_VERSION,
    SYSTEM,
    build_fewshot_prompt,
    load_shot_ids,
    run_fewshot_example,
    shots_for,
)
from text2sql.inference import build_mistral_prompt
from text2sql.spider import Example


def example(i, db_id, question=None, sql=None):  # FIXTURE
    return Example(
        id=f"dev_{i:04d}", split="dev", index=i, source_file="dev.json", db_id=db_id,
        question=question or f"Fixture question number {i}?",
        gold_sql=sql or f"SELECT col{i}  FROM table{i} WHERE x  =  {i}",
        spider_sql={},
    )


ENTRY = {  # FIXTURE schema entry
    "db_id": "tiny",
    "table_names_original": ["singer"],
    "column_names_original": [[-1, "*"], [0, "name"], [0, "age"]],
    "column_types": ["text", "text", "number"],
    "primary_keys": [],
    "foreign_keys": [],
}
TARGET = example(0, "tiny", "Which singers are older than 30?", "SELECT name FROM singer WHERE age > 30")
OTHERS = [example(i, f"other{i}") for i in range(1, 10)]
BY_ID = {e.id: e for e in [TARGET, *OTHERS, example(20, "tiny")]}
# deliberately not sorted: the recorded order must be kept
ORDER = ["dev_0005", "dev_0002", "dev_0008", "dev_0001", "dev_0007", "dev_0003", "dev_0006", "dev_0004"]


class FakeBackend:
    """FIXTURE backend: returns one scripted reply, or raises it."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_names():
    assert (SYSTEM, PROMPT_VERSION, FEWSHOT_K) == ("mistral7b-fewshot", "fewshot_direct_v1", 8)
    assert SYSTEM in SYSTEMS


def test_shots_keep_the_recorded_order():
    shots = shots_for(TARGET, {TARGET.id: ORDER}, BY_ID)
    assert [s.id for s in shots] == ORDER


@pytest.mark.parametrize(
    "ids, message",
    [
        (ORDER[:7] + ["dev_0020"], "own database"),  # same database as the question
        (ORDER[:7] + [TARGET.id], "own database"),  # the question itself
        (ORDER[:7], "expected 8"),
        (ORDER[:7] + ORDER[:1], "expected 8"),  # repeated id
        (ORDER[:7] + ["dev_9999"], "unknown"),
    ],
)
def test_bad_shot_lists_are_refused(ids, message):
    with pytest.raises(ValueError, match=message):
        shots_for(TARGET, {TARGET.id: ids}, BY_ID)


def test_missing_shot_list_is_refused():
    with pytest.raises(ValueError, match="no few-shot ids"):
        shots_for(TARGET, {}, BY_ID)


def test_prompt_is_the_base_prompt_with_the_examples_before_the_question():
    shots = shots_for(TARGET, {TARGET.id: ORDER}, BY_ID)
    prompt = build_fewshot_prompt(ENTRY, TARGET.question, shots)
    blocks = [f"Question: {s.question}\nSQL: {s.gold_sql}" for s in shots]  # gold SQL exactly as Spider has it
    positions = [prompt.index(block) for block in blocks]
    assert len(blocks) == 8 and positions == sorted(positions)
    assert prompt.index("Database: tiny") < prompt.index(EXAMPLES_HEADER) < positions[0]
    assert prompt.endswith(f"\n\nQuestion: {TARGET.question}\nSQL:")
    assert prompt.count("Question: ") == 9
    # taking the inserted block out gives back the mistral7b-base prompt, unchanged
    inserted = "\n\n".join([EXAMPLES_HEADER, *blocks]) + "\n\n"
    assert prompt.replace(inserted, "") == build_mistral_prompt(ENTRY, TARGET.question)
    assert TARGET.gold_sql not in prompt  # the answer is never shown


def test_load_shot_ids(tmp_path):
    lines = [{"id": "dev_0000", "fewshot_ids": ORDER}, {"id": "dev_0001", "fewshot_ids": ORDER[::-1]}]  # FIXTURE
    (tmp_path / "predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    assert load_shot_ids(tmp_path) == {"dev_0000": ORDER, "dev_0001": ORDER[::-1]}
    (tmp_path / "predictions.jsonl").write_text(2 * (json.dumps(lines[0]) + "\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_shot_ids(tmp_path)


@pytest.mark.parametrize(
    "reply, status, pred_sql",
    [
        # FIXTURE replies
        (" SELECT name FROM singer WHERE age > 30;", "ok", "SELECT name FROM singer WHERE age > 30"),
        ("```sql\nSELECT name FROM singer\n```", "ok", "SELECT name FROM singer"),
        (
            "SELECT name FROM singer\n\nQuestion: another?\nSQL: SELECT age FROM singer",  # runs on past the answer
            "ok",
            "SELECT name FROM singer",
        ),
        ("I do not know.", "no_sql", None),
        ("", "no_sql", None),
        (TimeoutError("fixture timeout"), "timeout", None),
        (RuntimeError("fixture crash"), "error", None),
    ],
)
def test_prediction_line(tmp_path, reply, status, pred_sql):
    shots = shots_for(TARGET, {TARGET.id: ORDER}, BY_ID)
    backend = FakeBackend(reply)
    line = run_fewshot_example(TARGET, ENTRY, shots, backend, "mistral7b-fewshot_fixture_a")

    assert (line["status"], line["pred_sql"]) == (status, pred_sql)
    assert line["system"] == SYSTEM and line["intermediate"] is None and line["attempts"] == 1
    assert line["fewshot_ids"] == ORDER and isinstance(line["raw_output"], str)
    assert backend.prompts == [build_fewshot_prompt(ENTRY, TARGET.question, shots)]  # one call, no retry
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    records, warnings = load_predictions(path, [TARGET], partial=True)  # raises if the format is wrong
    assert records == [line] and warnings == []
