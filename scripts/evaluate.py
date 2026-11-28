"""Score one or more runs and print a metrics table for each.

Usage:
    python scripts/evaluate.py runs/<run_id> [runs/<other_run_id> ...]
        [--partial] [--timeout 30] [--db-dir PATH] [--quiet]

Each argument is a run folder (holding predictions.jsonl and, ideally, run.json) or a
predictions.jsonl file. Results go to <run folder>/eval/:

    metrics.json       EM / EX / VAL overall and by Spider hardness, plus status counts
    metrics.md         the same table in Markdown
    per_example.jsonl  one line per example, with gold SQL, for failure labeling
    pred.txt, gold.txt the official script's input format, to cross-check by hand

A file with a missing, duplicate or unknown id is rejected (exit code 1). Pass
--partial to score a file that covers only some examples, such as a 20-example smoke
test; its numbers are not comparable with full runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dataclasses import asdict

from text2sql.structure_metrics import (
    load_tagged_records,
    summarize_by_structure,
    format_structure_table,
)

from text2sql.failure_labeler import (
    generate_failure_report,
    format_failure_report,
)

from text2sql.evaluation import (
    PredictionFileError,
    SpiderEvaluator,
    format_comparison_table,
    format_metrics_table,
    infer_split,
    load_predictions,
    load_run_info,
    official_txt_lines,
    score_to_json,
    summarize,
)
from text2sql.spider import load_examples

EVALUATOR_VERSION = "1"


def resolve(target: Path) -> tuple[Path, Path]:
    """Return (run folder, predictions file) for a folder or file argument."""
    if target.is_dir():
        return target, target / "predictions.jsonl"
    return target.parent, target


def evaluate_run(target: Path, evaluator: SpiderEvaluator, partial: bool, quiet: bool) -> dict:
    run_dir, predictions_path = resolve(target)
    if not predictions_path.is_file():
        raise PredictionFileError(predictions_path, ["file not found"])

    run_info = load_run_info(run_dir)
    split = infer_split(predictions_path, run_info)
    examples = load_examples(split, evaluator.root)
    records, warnings = load_predictions(predictions_path, examples, partial=partial)

    run_id = records[0]["run_id"] if records else run_dir.name
    if run_info is None:
        warnings.append("no run.json beside the predictions")
    elif run_info.get("run_id") != run_id:
        raise PredictionFileError(
            predictions_path, [f"run_id {run_id!r} in the file does not match run.json's {run_info.get('run_id')!r}"]
        )
    if run_dir.name != run_id:
        warnings.append(f"folder name {run_dir.name!r} does not match run_id {run_id!r}")
    for warning in warnings:
        print(f"warning [{run_id}]: {warning}", file=sys.stderr)

    by_id = {example.id: example for example in examples}
    start = time.monotonic()
    scores = []
    for i, record in enumerate(records, start=1):
        scores.append(evaluator.score(by_id[record["id"]], record))
        if not quiet and i % 200 == 0:
            print(f"  [{run_id}] scored {i}/{len(records)}", file=sys.stderr)

    metrics = summarize(scores)
    # --------------------------------------------------
    # Accuracy by SQL structure
    # --------------------------------------------------

    scores_by_id = {
        score.id: score
        for score in scores
    }

    tags_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / f"{split}_tagged.jsonl"
    )

    structure_report = None

    if tags_path.is_file():

        tagged_records = load_tagged_records(tags_path)

        # Verify dataset identity before matching tags.
        mismatched_ids = []

        for score in scores:
            tagged = tagged_records.get(score.id)

            if tagged is None:
                continue

            if (
                tagged.get("db_id") != score.db_id
                or tagged.get("gold_sql") != score.gold_sql
            ):
                mismatched_ids.append(score.id)
                del tagged_records[score.id]

        structure_report = summarize_by_structure(
            scores_by_id,
            tagged_records,
        )

        coverage = structure_report["structure_coverage"]
        coverage["mismatched_ids"] = mismatched_ids

        metrics.update(structure_report)

        if coverage["matched"] != coverage["evaluated"]:
            message = (
                "Structure tag coverage: "
                f"{coverage['matched']}/"
                f"{coverage['evaluated']} matched; "
                f"{len(mismatched_ids)} identity mismatches."
            )

            warnings.append(message)

            if not quiet:
                print(f"WARNING: {message}", file=sys.stderr)

    else:
        message = f"Structure tags not found: {tags_path}"

        warnings.append(message)

        if not quiet:
            print(f"WARNING: {message}", file=sys.stderr)

    # --------------------------------------------------
    # Failure analysis
    # --------------------------------------------------

    failure_records = [
        asdict(score)
        for score in scores
    ]

    failure_report = generate_failure_report(
        failure_records
    )

    metrics["failure_summary"] = failure_report["summary"]
    metrics["failure_label_counts"] = failure_report["label_counts"]

    # --------------------------------------------------
    # Evaluation result
    # --------------------------------------------------

    result = {
        "run_id": run_id,
        "system": records[0]["system"] if records else None,
        "split": split,
        "partial": len(records) < len(examples),
        "examples_in_split": len(examples),
        "evaluator_version": EVALUATOR_VERSION,
        "db_dir": str(evaluator.db_dir),
        "evaluated_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "seconds": round(time.monotonic() - start, 1),
        "warnings": warnings,
        "metrics": metrics,
    }

    # --------------------------------------------------
    # Output directory
    # --------------------------------------------------

    out = run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)

    # Original metrics plus additional analysis.
    (out / "metrics.json").write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------
    # Markdown evaluation report
    # --------------------------------------------------

    title = f"# {run_id}\n\n{split}, {len(records)} examples"

    if result["partial"]:
        title += " (partial)"

    report_sections = [
        title,
        "### Accuracy by Hardness",
        format_metrics_table(metrics),
    ]

    if structure_report is not None:
        report_sections.append(
            format_structure_table(structure_report)
        )

        if mismatched_ids:
            report_sections.append(
                f"Dataset identity mismatches: "
                f"{len(mismatched_ids)}"
            )

    else:
        report_sections.append(
            "### Accuracy by SQL Structure\n\n"
            "Structure metrics unavailable: "
            "tagged dataset not found."
        )

    report_sections.append(
        format_failure_report(failure_report)
    )

    if warnings:
        report_sections.append(
            "### Evaluation Warnings\n\n"
            + "\n".join(f"- {warning}" for warning in warnings)
        )

    (out / "metrics.md").write_text(
        "\n\n".join(report_sections) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------
    # Original per-example scores
    # --------------------------------------------------

    with (out / "per_example.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:
        handle.writelines(
            score_to_json(score) + "\n"
            for score in scores
        )

    # --------------------------------------------------
    # Failure analysis outputs
    # --------------------------------------------------

    (out / "failure_report.json").write_text(
        json.dumps(
            failure_report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    with (out / "manual_review.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:
        for record in failure_report["manual_review"]:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    # --------------------------------------------------
    # Original official evaluation outputs
    # --------------------------------------------------

    preds, golds = official_txt_lines(scores)

    (out / "pred.txt").write_text(
        "\n".join(preds) + "\n",
        encoding="utf-8",
    )

    (out / "gold.txt").write_text(
        "\n".join(golds) + "\n",
        encoding="utf-8",
    )

    return result



def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "runs",
        nargs="+",
        type=Path,
        help="run folders or predictions.jsonl files",
    )

    parser.add_argument(
        "--partial",
        action="store_true",
        help="allow files that skip some examples",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="seconds per query",
    )

    parser.add_argument(
        "--db-dir",
        type=Path,
        help="database folder; defaults to Spider's "
             "(use test-suite DBs here)",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="no progress lines",
    )

    args = parser.parse_args()

    evaluator = SpiderEvaluator(
        db_dir=args.db_dir,
        timeout_s=args.timeout,
    )

    results, failed = [], False

    for target in args.runs:

        try:
            result = evaluate_run(
                target,
                evaluator,
                args.partial,
                args.quiet,
            )

        except PredictionFileError as exc:
            print(f"REJECTED {exc}", file=sys.stderr)
            failed = True
            continue

        results.append(result)

        partial = " (partial)" if result["partial"] else ""

        # Original evaluation metrics.
        print(
            f"\n## {result['run_id']}{partial}\n\n"
            "### Accuracy by Hardness\n\n"
            f"{format_metrics_table(result['metrics'])}"
        )

        # Accuracy by SQL structure.
        if "by_structure" in result["metrics"]:
            print(
                "\n"
                + format_structure_table(result["metrics"])
            )

        else:
            print(
                "\n### Accuracy by SQL Structure\n\n"
                "Structure metrics unavailable: "
                "tagged dataset not found."
            )

        # Failure analysis.
        run_dir, _ = resolve(target)

        failure_report_path = (
            run_dir
            / "eval"
            / "failure_report.json"
        )

        failure_report = json.loads(
            failure_report_path.read_text(
                encoding="utf-8"
            )
        )

        print(
            "\n"
            + format_failure_report(failure_report)
        )

    # Preserve the original multi-run comparison.
    if len(results) > 1:
        print(
            f"\n## Comparison\n\n"
            f"{format_comparison_table(results)}"
        )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

