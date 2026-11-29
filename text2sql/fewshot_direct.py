"""Few-shot direct SQL: the control for the TRC pipeline's few-shot examples.

    shot_ids = load_shot_ids("runs/<trc_run_id>")          # id -> fewshot_ids of that run
    shots = shots_for(example, shot_ids, by_id)            # Spider dev examples, same order
    prompt = build_fewshot_prompt(entry, question, shots)
    line = run_fewshot_example(example, entry, shots, backend, run_id)

The system "mistral7b-fewshot" is "mistral7b-base" plus examples: the same instruction
and serialize_schema text, then the 8 examples the TRC run used for that question, each as
"Question: ... / SQL: <Spider gold SQL>", then the question. Decoding and SQL extraction
are the same as mistral7b-base. There is no repair retry (the TRC pipeline has one).

scripts/run_fewshot_direct.py is the command-line entry point.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from text2sql.inference import _prediction_line, build_mistral_prompt
from text2sql.spider import Example

SYSTEM = "mistral7b-fewshot"
PROMPT_VERSION = "fewshot_direct_v1"
SCHEMA_FORMAT_VERSION = "serialize_schema_v1"
FEWSHOT_K = 8
# The same line the TRC prompt puts above its examples.
EXAMPLES_HEADER = "Examples from other databases:"


def load_shot_ids(trc_run_dir: Path | str) -> dict[str, list[str]]:
    """Example id -> the fewshot_ids recorded on that line of a TRC run, in order."""
    path = Path(trc_run_dir) / "predictions.jsonl"
    shot_ids: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record["id"] in shot_ids:
                    raise ValueError(f"{path}: duplicate id {record['id']}")
                shot_ids[record["id"]] = record["fewshot_ids"]
    return shot_ids


def shots_for(example: Example, shot_ids: dict[str, list[str]], by_id: dict[str, Example]) -> list[Example]:
    """The Spider examples to show for `example`, in the recorded order.

    Raises ValueError unless there are exactly FEWSHOT_K distinct, known ids, none of them
    from the question's own database.
    """
    ids = shot_ids.get(example.id)
    if ids is None:
        raise ValueError(f"{example.id}: no few-shot ids recorded")
    if len(ids) != FEWSHOT_K or len(set(ids)) != len(ids):
        raise ValueError(f"{example.id}: expected {FEWSHOT_K} distinct few-shot ids, got {ids}")
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise ValueError(f"{example.id}: unknown few-shot ids {unknown}")
    shots = [by_id[i] for i in ids]
    same = [s.id for s in shots if s.db_id == example.db_id]
    if same:
        raise ValueError(f"{example.id}: few-shot ids {same} come from the question's own database")
    return shots


def build_fewshot_prompt(entry: dict[str, Any], question: str, shots: list[Example]) -> str:
    """The mistral7b-base prompt with the examples inserted just before the question."""
    base = build_mistral_prompt(entry, question)
    tail = f"Question: {question}\nSQL:"
    if not base.endswith(tail):  # the base prompt changed shape; do not guess where to insert
        raise ValueError("the mistral7b-base prompt no longer ends with the question")
    examples = [f"Question: {shot.question}\nSQL: {shot.gold_sql}" for shot in shots]
    return base[: -len(tail)] + "\n\n".join([EXAMPLES_HEADER, *examples, tail])


class _WithShots:
    """A backend whose prompt includes this example's shots; the model call is unchanged."""

    def __init__(self, backend: Any, shots: list[Example]):
        self.backend, self.shots = backend, shots

    def build_prompt(self, entry: dict[str, Any], question: str) -> str:
        return build_fewshot_prompt(entry, question, self.shots)

    def generate(self, prompt: str) -> str:
        return self.backend.generate(prompt)


def run_fewshot_example(
    example: Example, entry: dict[str, Any], shots: list[Example], backend: Any, run_id: str
) -> dict[str, Any]:
    """One prediction line, made exactly like mistral7b-base's, plus "fewshot_ids"."""
    line = _prediction_line(example, SYSTEM, run_id, _WithShots(backend, shots), entry)
    line["fewshot_ids"] = [shot.id for shot in shots]
    return line
