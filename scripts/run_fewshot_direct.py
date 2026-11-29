"""Run few-shot direct SQL with a local Ollama model over the frozen TRC subset.

Usage:
    python scripts/run_fewshot_direct.py --shots-from runs/<trc_run_id> --suffix subset259
    python scripts/run_fewshot_direct.py --shots-from runs/<trc_run_id> --limit 3 --suffix dry

--shots-from names the TRC run whose per-question fewshot_ids are reused.
Writes runs/mistral7b-fewshot_<date>_<suffix>/predictions.jsonl (one line per id, flushed
as it goes) and run.json (written at the start and rewritten at the end). Score with:
    python scripts/evaluate.py --partial runs/<run_id>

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

from text2sql.fewshot_direct import (
    FEWSHOT_K,
    PROMPT_VERSION,
    SCHEMA_FORMAT_VERSION,
    SYSTEM,
    load_shot_ids,
    run_fewshot_example,
    shots_for,
)
from text2sql.inference import OllamaBackend, _git_commit, load_schema_entries
from text2sql.spider import load_examples
from text2sql.trc_subset import load_subset

ROOT = Path(__file__).resolve().parents[1]
SUBSET_PATH = ROOT / "reports" / "trc_subset" / "dev_trc_subset.json"


def write_info(run_dir: Path, info: dict[str, Any]) -> None:
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shots-from", type=Path, required=True, help="TRC run folder to take fewshot_ids from")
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
    entries = load_schema_entries()

    source = json.loads((args.shots_from / "run.json").read_text(encoding="utf-8"))
    shot_ids = load_shot_ids(args.shots_from)
    # Resolve every question's shots first, so a bad source stops the run before it starts.
    shots = {i: shots_for(by_id[i], shot_ids, by_id) for i in ids}

    run_id = f"{SYSTEM}_{date.today().isoformat()}_{args.suffix}"
    run_dir = args.runs_dir / run_id
    if run_dir.exists():
        print(f"ERROR: {run_dir} already exists; pick another --suffix", file=sys.stderr)
        return 1

    backend = OllamaBackend(model=args.ollama_model, timeout_s=args.timeout)
    scope = f"{len(ids)} of {len(subset['ids'])} TRC subset ids (subset order); subset ids_sha256 {subset['ids_sha256']}"
    origin = (
        f"few-shot ids from run {source['run_id']} (prompt {source['prompt_version']}, "
        f"commit {source['git_commit']}), shown with Spider gold SQL; no repair retry"
    )
    info = {
        "run_id": run_id,
        "system": SYSTEM,
        "model": backend.model_string(),  # fails here, before anything is created, if Ollama is not answering
        "split": "dev",
        "prompt_version": PROMPT_VERSION,
        "schema_format_version": SCHEMA_FORMAT_VERSION,
        "decoding": {**backend.decoding, "fewshot_k": FEWSHOT_K, "repair_retries": 0},
        "git_commit": _git_commit(),
        "created": date.today().isoformat(),
        "notes": f"run started and not finished; planned {scope}; {origin}",
    }
    run_dir.mkdir(parents=True)
    write_info(run_dir, info)

    lines = []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for i, example_id in enumerate(ids, start=1):
            example = by_id[example_id]
            line = run_fewshot_example(example, entries[example.db_id], shots[example_id], backend, run_id)
            lines.append(line)
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{i}/{len(ids)}] {example.id} {line['status']} {line['latency_ms']} ms", flush=True)

    statuses = dict(sorted(Counter(line["status"] for line in lines).items()))
    seconds = [line["latency_ms"] / 1000 for line in lines]
    info["notes"] = "; ".join(
        [
            f"finished {scope}",
            origin,
            "status counts " + ", ".join(f"{k}={v}" for k, v in statuses.items()),
            backend.notes(),
            f"mean latency {statistics.mean(seconds):.2f}s/example (first example, which may include model load, included)",
        ]
    )
    write_info(run_dir, info)

    print(f"\nwrote {run_dir}")
    print(f"statuses: {statuses}")
    print(f"mean seconds/example: {statistics.mean(seconds):.2f}")
    if len(seconds) > 1:
        print(f"mean seconds/example without the first (model load): {statistics.mean(seconds[1:]):.2f}")
    print(f"median seconds/example: {statistics.median(seconds):.2f}")
    print(f"score it:  python scripts/evaluate.py --partial {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
