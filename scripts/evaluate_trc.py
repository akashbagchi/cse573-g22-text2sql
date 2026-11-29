"""Score TRC runs and direct-SQL runs on the frozen TRC subset.

Usage:
    python scripts/evaluate_trc.py runs/<trc_run> [runs/<direct_run> ...]
        [--subset reports/trc_subset/dev_trc_subset.json] [--fallback runs/<direct_run>]
        [--partial] [--timeout 30] [--db-dir PATH] [--quiet]

Each run is scored only on the subset's ids. A run that covers all of dev (a direct-SQL
baseline) is cut down to the subset; a run that misses subset ids is rejected unless
--partial is given. Lines outside the subset are ignored with a warning.

For a TRC run (lines carry an `intermediate` object) the report adds COV, failures per
gate, repair-retry successes and, with --fallback, the secondary fallback number. The
counting rules are in text2sql/trc_evaluation.py. Results go to <run folder>/eval_trc/:

    metrics.json       all numbers, plus the subset's sha256 so runs can be matched
    metrics.md         the tables in Markdown
    per_example.jsonl  one line per subset query: scores, failing gate, repair, TRC

With several runs, a comparison table is printed at the end (direct vs TRC).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from text2sql.evaluation import PredictionFileError, SpiderEvaluator, infer_split, load_predictions, load_run_info
from text2sql.spider import load_examples
from text2sql.trc_evaluation import TrcRecordError, evaluate_on_subset, format_trc_comparison, format_trc_report
from text2sql.trc_subset import SubsetFileError, load_subset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUBSET = ROOT / "reports" / "trc_subset" / "dev_trc_subset.json"
EVALUATOR_VERSION = "1"


def resolve(target: Path) -> tuple[Path, Path]:
    if target.is_dir():
        return target, target / "predictions.jsonl"
    return target.parent, target


def load_subset_records(target: Path, subset: dict, examples, partial: bool) -> tuple[list[dict], list[str], dict]:
    """Prediction lines for the subset ids, in subset order, plus warnings and run.json."""
    run_dir, path = resolve(target)
    if not path.is_file():
        raise PredictionFileError(path, ["file not found"])
    run_info = load_run_info(run_dir)
    split = infer_split(path, run_info)
    if split != subset["split"]:
        raise PredictionFileError(path, [f"run is on {split!r} but the subset is on {subset['split']!r}"])

    records, warnings = load_predictions(path, examples, partial=True)
    warnings = [w for w in warnings if not w.startswith("partial file")]
    wanted = set(subset["ids"])
    by_id = {r["id"]: r for r in records}
    outside = [r["id"] for r in records if r["id"] not in wanted]
    missing = [i for i in subset["ids"] if i not in by_id]
    if outside:
        warnings.append(f"ignored {len(outside)} line(s) outside the TRC subset")
    if missing:
        if not partial:
            shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
            raise PredictionFileError(path, [f"{len(missing)} of {len(wanted)} subset ids have no prediction: {shown}"])
        warnings.append(f"partial: {len(missing)} of {len(wanted)} subset ids have no prediction")
    if run_info is None:
        warnings.append("no run.json beside the predictions")
    return [by_id[i] for i in subset["ids"] if i in by_id], warnings, run_info or {}


def evaluate_one(target: Path, subset: dict, examples, evaluator, fallback, partial: bool) -> dict:
    run_dir, path = resolve(target)
    records, warnings, run_info = load_subset_records(target, subset, examples, partial)
    run_id = records[0]["run_id"] if records else run_dir.name
    for warning in warnings:
        print(f"warning [{run_id}]: {warning}", file=sys.stderr)

    by_id = {e.id: e for e in examples}
    start = time.monotonic()
    try:
        scored = evaluate_on_subset(
            records, by_id, evaluator, subset_size=len(subset["ids"]), fallback=fallback
        )
    except TrcRecordError as exc:
        raise PredictionFileError(path, [str(exc)]) from exc

    result = {
        "run_id": run_id,
        "system": records[0]["system"] if records else None,
        "split": subset["split"],
        "subset_ids_sha256": subset["ids_sha256"],
        "subset_size": len(subset["ids"]),
        "partial": len(records) < len(subset["ids"]),
        "evaluator_version": EVALUATOR_VERSION,
        "db_dir": str(evaluator.db_dir),
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.monotonic() - start, 1),
        "prompt_version": run_info.get("prompt_version"),
        "warnings": warnings,
        "metrics": scored["metrics"],
    }
    out = run_dir / "eval_trc"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = format_trc_report(run_id, scored["metrics"])
    if warnings:
        report += "\n\n### Warnings\n\n" + "\n".join(f"- {w}" for w in warnings)
    (out / "metrics.md").write_text(report + "\n", encoding="utf-8")
    with (out / "per_example.jsonl").open("w", encoding="utf-8") as handle:
        for line in scored["per_example"]:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders or predictions.jsonl files")
    parser.add_argument("--subset", type=Path, default=DEFAULT_SUBSET, help="frozen subset file")
    parser.add_argument("--fallback", type=Path, help="direct-SQL run for the secondary fallback number")
    parser.add_argument("--partial", action="store_true", help="allow runs that skip some subset ids")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds per query")
    parser.add_argument("--db-dir", type=Path, help="database folder; defaults to Spider's")
    parser.add_argument("--quiet", action="store_true", help="print only the comparison table")
    args = parser.parse_args()

    evaluator = SpiderEvaluator(db_dir=args.db_dir, timeout_s=args.timeout)
    try:
        if not args.subset.is_file():
            raise SubsetFileError(f"{args.subset} not found; run scripts/select_trc_subset.py first")
        raw = json.loads(args.subset.read_text(encoding="utf-8"))
        examples = load_examples(raw.get("split", "dev"), evaluator.root)
        subset = load_subset(args.subset, examples)
    except SubsetFileError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    fallback = None
    if args.fallback:
        try:
            records, warnings, _ = load_subset_records(args.fallback, subset, examples, partial=True)
        except PredictionFileError as exc:
            print(f"REJECTED fallback {exc}", file=sys.stderr)
            return 1
        fallback = {r["id"]: r for r in records}

    results, failed = [], False
    for target in args.runs:
        try:
            result = evaluate_one(target, subset, examples, evaluator, fallback, args.partial)
        except PredictionFileError as exc:
            print(f"REJECTED {exc}", file=sys.stderr)
            failed = True
            continue
        results.append(result)
        if not args.quiet:
            print("\n" + format_trc_report(result["run_id"], result["metrics"]))

    if len(results) > 1 or (args.quiet and results):
        print("\n" + format_trc_comparison(results))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
