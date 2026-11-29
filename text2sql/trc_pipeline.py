"""The Text -> TRC -> SQL loop for one question, with one repair retry (prompt trc_v2).

    shots = select_shots(question, db_id, gold)           # 8 few-shot lines from other databases
    prompt = build_trc_prompt(entry, question, shots)
    line = run_trc_example(example, schema, entry, backend, gold, path, run_id=run_id)

The model writes TRC; text2sql.trc.compile_trc checks it (gates parse, schema, scope,
nesting) and translates it to SQL; the SQL is then run on the database (gate "execute").
If a try fails any gate, the model gets one more try that includes the error message.
There is no fallback to direct SQL: a query that still fails has pred_sql = null.

The few-shot examples are chosen by feature slots (SHOT_SLOTS), so the model sees a range
of query shapes, and ordered from simple to complex.

The line format is the one in the module docstring of text2sql/trc_evaluation.py, plus
"fewshot_ids". scripts/run_trc_inference.py is the command-line entry point.

The first 15 TRC subset ids were used to develop this prompt, so results on them are not
held out: see docs/trc_prompt_development.md.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable

from text2sql.schema_serializer import serialize_schema
from text2sql.spider import Example, Schema
from text2sql.sql_runner import run_query
from text2sql.trc import compile_trc
from text2sql.trc_gold import fewshot_pool

SYSTEM = "mistral7b-trc"
PROMPT_VERSION = "trc_v2"
SCHEMA_FORMAT_VERSION = "serialize_schema_v1"
FEWSHOT_K = 8
REPAIR_RETRIES = 1  # the evaluator allows at most one

TRC_INSTRUCTION = (
    "You translate questions about a database into tuple relational calculus (TRC). "
    "Given a database schema and a question, write one TRC query that answers the question."
)

# Written from docs/trc_spec.md.
TRC_RULES = """TRC rules:
1. A query has the form { x.column, x.column | formula }. List what to return before "|" and the conditions after it.
2. Bind every table you need with a membership atom such as table_name(x). Give each table its own variable and bind each variable only once.
3. A membership atom has exactly one argument, a tuple variable: table_name(x). Never write table_name(x.column), table_name(a, b) or database_name.table_name(x). Never prefix a table with the database name.
4. Link tables with equalities between their variables, following the foreign keys marked FK in the schema: x.column = y.column.
5. Combine conditions only with AND and OR. No commas between conditions (commas only separate the columns listed before "|"). Every "(" and "{" must be closed.
6. Comparisons are = != < <= > >=, LIKE 'pattern' (with %) and BETWEEN a AND b. Put parentheses around OR.
7. To match one column against several values, use OR on that column: ( x.c = 'a' OR x.c = 'b' ), with the membership atom outside the parentheses.
8. Use EXISTS only to reach another table. If every column you need is in one table, do not use EXISTS: write { x.col | table(x) AND condition }.
9. EXISTS y (table_name(y) AND condition) tests that a related row exists. A variable bound inside EXISTS cannot be returned. Nest EXISTS at most 2 levels. Never put a membership atom inside OR.
10. Write DISTINCT right after "{" only if the question asks for different or distinct values.
11. Use table and column names exactly as in the schema. Write values as they appear in the question, with text in single quotes.
12. Not supported: counting, sum, average, minimum, maximum, grouping, sorting, LIMIT, NOT and set operations.
Reply with only the { ... | ... } query. No explanation and no SQL."""

REPAIR_HINT = (
    "In error messages, 'relation(x)' is a placeholder: write a real table name from the schema. "
    "Fix only what the error says and keep the rest of the query. "
    "Reply with the TRC query only, no explanation."
)

# Few-shot slots, filled in this order; each tests one gold line's "features".
SHOT_SLOTS: tuple[Callable[[dict[str, Any]], bool], ...] = (
    # 1. one table, nothing else
    lambda f: f["relations"] == 1 and not (f["distinct"] or f["like"] or f["between"] or f["or"]),
    # 2. one table, DISTINCT
    lambda f: f["relations"] == 1 and f["distinct"],
    # 3. one table, LIKE or BETWEEN
    lambda f: f["relations"] == 1 and (f["like"] or f["between"]),
    # 4. two tables, one EXISTS level
    lambda f: f["relations"] == 2 and f["exists_depth"] == 1,
    # 5. three or more tables, with the deepest EXISTS nesting available (see _DEEPEST_SLOT)
    lambda f: f["relations"] >= 3,
    # 6. OR
    lambda f: f["or"],
    # 7. != or a comparison between two columns
    lambda f: f["not_equal"] or f["attr_vs_attr"],
    # 8. two tables, one EXISTS level, DISTINCT
    lambda f: f["relations"] == 2 and f["exists_depth"] == 1 and f["distinct"],
)
_DEEPEST_SLOT = 4  # index of slot 5: among its lines, prefer exists_depth 2, else the deepest
_FLAGS = ("distinct", "like", "between", "or", "not_equal", "attr_vs_attr")


# --------------------------------------------------------------------------- prompts


def build_trc_prompt(entry: dict[str, Any], question: str, shots: list[dict[str, Any]]) -> str:
    """Instruction, rules, schema, few-shot examples, then the real question."""
    parts = [TRC_INSTRUCTION, TRC_RULES, serialize_schema(entry)]
    if shots:
        parts.append("Examples from other databases:")
        parts.extend(f"Question: {shot['question']}\nTRC: {shot['trc']}" for shot in shots)
    parts.append(f"Question: {question}\nTRC:")
    return "\n\n".join(parts)


def build_repair_prompt(first_prompt: str, previous_output: str, error_message: str) -> str:
    """The first prompt, the model's rejected answer, why it was rejected, and the request."""
    return (
        f"{first_prompt} {previous_output.strip()}\n\n"
        f"Error: {error_message}\n\n"
        f"{REPAIR_HINT}\n\n"
        "Write a corrected TRC query. Reply with the TRC query only."
    )


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _complexity(line: dict[str, Any]) -> tuple[int, int, int, str]:
    """Sort key for "simpler first": tables, EXISTS depth, number of other features, id."""
    features = line["features"]
    return features["relations"], features["exists_depth"], sum(bool(features[f]) for f in _FLAGS), line["id"]


def select_shots(question: str, db_id: str, gold: list[dict[str, Any]], k: int = FEWSHOT_K) -> list[dict[str, Any]]:
    """Pick k gold lines from other databases, one per feature slot, ordered simplest first.

    Slots are filled in the order of SHOT_SLOTS. Within a slot the line whose question
    shares the most words with `question` wins (Jaccard: shared words / all words), ties
    broken by id. A line is used once. A slot with no line left (and any slot beyond the
    list, if k is larger) takes the best remaining line by word overlap. Deterministic.
    """
    asked = _words(question)

    def best_first(line: dict[str, Any]) -> tuple[float, str]:
        other = _words(line["question"])
        union = asked | other
        similarity = len(asked & other) / len(union) if union else 0.0
        return -similarity, line["id"]

    remaining = sorted(fewshot_pool(gold, exclude_db=db_id), key=best_first)
    chosen: list[dict[str, Any]] = []
    for slot in range(k):
        if not remaining:
            break
        fits = [line for line in remaining if SHOT_SLOTS[slot](line["features"])] if slot < len(SHOT_SLOTS) else []
        if slot == _DEEPEST_SLOT and fits:
            deepest = max(line["features"]["exists_depth"] for line in fits)
            fits = [line for line in fits if line["features"]["exists_depth"] == deepest]
        pick = (fits or remaining)[0]  # both lists are in best-first order
        chosen.append(pick)
        remaining.remove(pick)
    return sorted(chosen, key=_complexity)


# --------------------------------------------------------------------------- the loop


def _check(reply: str, schema: Schema, database: Path | str) -> tuple[str | None, str | None, str | None, str | None]:
    """Run every gate on one reply. Returns (trc, sql, failed gate, error message)."""
    result = compile_trc(reply, schema)  # parse, schema, scope, nesting
    if not result.ok:
        return result.trc, None, result.category, result.error_message()
    executed = run_query(database, result.sql)  # execute
    if executed.status != "ok":
        return result.trc, None, "execute", f"G4 execute check failed: {executed.error}"
    return result.trc, result.sql, None, None


def run_trc_example(
    example: Example,
    schema: Schema,
    entry: dict[str, Any],
    backend: Any,
    gold: list[dict[str, Any]],
    db_path: Path | str,
    *,
    run_id: str = "",
) -> dict[str, Any]:
    """Run one example and return its prediction line. Never raises for a failure.

    Status: "ok" (passed every gate), "gate_failed", "no_sql" (the final reply was empty),
    "timeout" or "error" (the model call or the pipeline raised).
    """
    start = time.perf_counter()
    status, pred_sql, raw = "error", None, ""
    tries: list[dict[str, Any]] = []
    fewshot_ids: list[str] = []
    try:
        shots = select_shots(example.question, example.db_id, gold)
        fewshot_ids = [shot["id"] for shot in shots]
        first_prompt = build_trc_prompt(entry, example.question, shots)
        prompt = first_prompt
        for _ in range(1 + REPAIR_RETRIES):
            tries.append({"trc": None, "gate_failed": None, "error": None})
            raw = ""
            raw = backend.generate(prompt)
            trc, sql, gate, error = _check(raw, schema, db_path)
            tries[-1].update(trc=trc, gate_failed=gate, error=error)
            if gate is None:
                status, pred_sql = "ok", sql
                break
            status = "gate_failed" if raw.strip() else "no_sql"
            prompt = build_repair_prompt(first_prompt, raw, error)
    except Exception as exc:  # the line must still be written
        status = "timeout" if isinstance(exc, TimeoutError) else "error"
        message = str(exc) if status == "timeout" else f"{type(exc).__name__}: {exc}"
        if not tries:  # failed before the first model call
            tries.append({"trc": None, "gate_failed": None, "error": None})
        tries[-1]["error"] = message
        raw = raw or message  # no reply to keep: record why, as the direct-SQL pipeline does

    return {
        "id": example.id,
        "db_id": example.db_id,
        "question": example.question,
        "system": SYSTEM,
        "run_id": run_id,
        "status": status,
        "pred_sql": pred_sql,
        "raw_output": raw,
        "intermediate": {
            "trc": tries[-1]["trc"],
            "gate_failed": tries[-1]["gate_failed"] if status == "gate_failed" else None,
            "tries": tries,
        },
        "attempts": len(tries),
        "latency_ms": int(round((time.perf_counter() - start) * 1000)),
        "fewshot_ids": fewshot_ids,
    }
