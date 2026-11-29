"""Run the TRC pipeline with a local Ollama model over the frozen TRC subset.

Usage:
    python scripts/run_trc_inference.py                           # all subset ids
    python scripts/run_trc_inference.py --limit 15 --suffix dry   # first 15 ids

Writes runs/mistral7b-trc_<date>_<suffix>/predictions.jsonl (one line per id, flushed as
it goes) and run.json (written at the start, so a crash still leaves it, and rewritten at
the end). Score with:
    python scripts/evaluate_trc.py runs/<run_id> [--partial]

Needs Ollama running with the model pulled. Nothing else should be using the GPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from text2sql.inference import OllamaBackend, _git_commit, load_schema_entries
from text2sql.spider import db_path, load_examples, load_schemas
from text2sql.trc_gold import load_gold_trc
from text2sql.trc_pipeline import (
    FEWSHOT_K,
    PROMPT_VERSION,
    REPAIR_RETRIES,
    SCHEMA_FORMAT_VERSION,
    SYSTEM,
    run_trc_example,
)
from text2sql.trc_subset import load_subset

ROOT = Path(__file__).resolve().parents[1]
SUBSET_PATH = ROOT / "reports" / "trc_subset" / "dev_trc_subset.json"


def write_info(run_dir: Path, info: dict[str, Any]) -> None:
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=0, help="first N subset ids (default 0 = all)")
    parser.add_argument("--suffix", default="a", help="last part of the run_id (default a)")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--ollama-model", default="mistral", help="model name in Ollama")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per Ollama request")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be 0 or more")

    examples = load_examples("dev")
    subset = load_subset(SUBSET_PATH, examples)  # checks the subset's sha256 and ids
    ids = subset["ids"][: args.limit or None]
    by_id = {e.id: e for e in examples}
    gold = load_gold_trc()
    schemas = load_schemas()
    entries = load_schema_entries()

    run_id = f"{SYSTEM}_{date.today().isoformat()}_{args.suffix}"
    run_dir = args.runs_dir / run_id
    if run_dir.exists():
        print(f"ERROR: {run_dir} already exists; pick another --suffix", file=sys.stderr)
        return 1

    backend = OllamaBackend(model=args.ollama_model, timeout_s=args.timeout)
    scope = f"{len(ids)} of {len(subset['ids'])} TRC subset ids (subset order); subset ids_sha256 {subset['ids_sha256']}"
    info = {
        "run_id": run_id,
        "system": SYSTEM,
        "model": backend.model_string(),  # fails here, before anything is created, if Ollama is not answering
        "split": "dev",
        "prompt_version": PROMPT_VERSION,
        "schema_format_version": SCHEMA_FORMAT_VERSION,
        "decoding": {**backend.decoding, "repair_retries": REPAIR_RETRIES, "fewshot_k": FEWSHOT_K},
        "git_commit": _git_commit(),
        "created": date.today().isoformat(),
        "notes": f"run started and not finished; planned {scope}",
    }
    run_dir.mkdir(parents=True)
    write_info(run_dir, info)

    lines = []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for i, example_id in enumerate(ids, start=1):
            example = by_id[example_id]
            line = run_trc_example(
                example,
                schemas[example.db_id],
                entries[example.db_id],
                backend,
                gold,
                db_path(example.db_id),
                run_id=run_id,
            )
            lines.append(line)
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{i}/{len(ids)}] {example.id} {line['status']} {line['latency_ms']} ms", flush=True)

    statuses = dict(sorted(Counter(line["status"] for line in lines).items()))
    retried = sum(line["attempts"] > 1 for line in lines)
    seconds = [line["latency_ms"] / 1000 for line in lines]
    info["notes"] = "; ".join(
        [
            f"finished {scope}",
            "status counts " + ", ".join(f"{k}={v}" for k, v in statuses.items()),
            f"{retried} used the repair retry",
            backend.notes(),
            f"mean latency {statistics.mean(seconds):.2f}s/example (all tries; first example, which may include model load, included)",
        ]
    )
    write_info(run_dir, info)

    print(f"\nwrote {run_dir}")
    print(f"statuses: {statuses}")
    print(f"used the repair retry: {retried}")
    print(f"mean seconds/example: {statistics.mean(seconds):.2f}")
    if len(seconds) > 1:
        print(f"mean seconds/example without the first (model load): {statistics.mean(seconds[1:]):.2f}")
    print(f"median seconds/example: {statistics.median(seconds):.2f}")
    partial = " --partial" if len(ids) < len(subset["ids"]) else ""
    print(f"score it:  python scripts/evaluate_trc.py {run_dir}{partial}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
