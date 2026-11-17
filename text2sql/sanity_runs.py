"""Prediction files with known answers, for checking the evaluator itself.

- sanity-gold: every prediction is the gold query. Should score about 100%.
- sanity-broken: examples cycle through the cases below, so the expected score of
  each case is known in advance. Each line carries its case in a `sanity_case` field.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from text2sql.spider import Example

# case -> (expected em, ex, val) when the gold query itself scores 1 on EM and EX.
BROKEN_CASES: dict[str, tuple[int, int, int]] = {
    "gold": (1, 1, 1),  # unchanged
    "reformatted": (1, 1, 1),  # newlines, tabs and a trailing ";" only
    "no_sql": (0, 0, 0),  # status no_sql, pred_sql null
    "syntax_error": (0, 0, 0),  # SELECT misspelled
    "unknown_table": (0, 0, 0),  # parses, but names a table that does not exist
    "wrong_answer": (0, 0, 1),  # runs, returns the wrong rows
}

_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")


def _outside_quotes(sql: str, change) -> str:
    parts = _QUOTED.split(sql)
    return "".join(change(part) if i % 2 == 0 else part for i, part in enumerate(parts))


def broken_sql(gold_sql: str, case: str) -> str | None:
    if case == "gold":
        return gold_sql
    if case == "reformatted":
        return "\n  " + _outside_quotes(gold_sql, lambda s: s.replace(" ", "\n\t ")) + " ;\n"
    if case == "no_sql":
        return None
    if case == "syntax_error":
        return re.sub(r"\bselect\b", "SELEC", gold_sql, count=1, flags=re.IGNORECASE)
    if case == "unknown_table":
        changed = re.sub(r"\bfrom\s+\w+", "FROM no_such_table", gold_sql, count=1, flags=re.IGNORECASE)
        return changed if changed != gold_sql else "SELECT * FROM no_such_table"
    if case == "wrong_answer":
        return "SELECT 'not the answer'"
    raise ValueError(f"unknown case {case!r}")


def _line(example: Example, system: str, run_id: str, pred_sql: str | None, **extra: Any) -> dict[str, Any]:
    return {
        "id": example.id,
        "db_id": example.db_id,
        "question": example.question,
        "system": system,
        "run_id": run_id,
        "status": "ok" if pred_sql is not None else "no_sql",
        "pred_sql": pred_sql,
        "raw_output": pred_sql or "",
        "intermediate": None,
        "attempts": 1,
        "latency_ms": 0,
        **extra,
    }


def write_run(runs_dir: Path, system: str, split: str, lines: list[dict[str, Any]], run_id: str) -> Path:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "run_id": run_id,
        "system": system,
        "model": None,
        "adapter": None,
        "split": split,
        "prompt_version": None,
        "schema_format_version": None,
        "decoding": None,
        "git_commit": None,
        "created": date.today().isoformat(),
        "notes": "evaluator sanity check, written by scripts/make_sanity_runs.py",
    }
    (run_dir / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    return run_dir


def make_sanity_runs(examples: list[Example], runs_dir: Path, split: str, suffix: str = "a") -> tuple[Path, Path]:
    today = date.today().isoformat()
    gold_id, broken_id = f"sanity-gold_{today}_{suffix}", f"sanity-broken_{today}_{suffix}"
    gold_lines = [_line(e, "sanity-gold", gold_id, e.gold_sql) for e in examples]

    cases = list(BROKEN_CASES)
    broken_lines = []
    for example in examples:
        case = cases[example.index % len(cases)]
        broken_lines.append(
            _line(example, "sanity-broken", broken_id, broken_sql(example.gold_sql, case), sanity_case=case)
        )
    return (
        write_run(runs_dir, "sanity-gold", split, gold_lines, gold_id),
        write_run(runs_dir, "sanity-broken", split, broken_lines, broken_id),
    )
