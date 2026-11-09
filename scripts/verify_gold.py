"""Run every gold query in train and dev through the SQL runner and log failures.

Usage: python scripts/verify_gold.py [--out reports/gold_check]
Writes failures.jsonl (one line per failing query) and summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from text2sql.spider import SPLIT_FILES, db_path, load_examples, load_schemas
from text2sql.sql_runner import run_query


def exact_case_exists(path: Path) -> bool:
    """Check the name on disk, since macOS paths ignore case but Linux paths do not."""
    return path.exists() and path.name in {entry.name for entry in path.parent.iterdir()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/gold_check"))
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    schemas = load_schemas()
    summary: dict[str, object] = {"databases_in_tables_json": len(schemas)}
    summary["databases_missing_on_disk"] = sorted(
        db_id
        for db_id in schemas
        if not (exact_case_exists(db_path(db_id).parent) and exact_case_exists(db_path(db_id)))
    )

    with (args.out / "failures.jsonl").open("w", encoding="utf-8") as failures:
        for split in SPLIT_FILES:
            examples = load_examples(split)
            statuses: Counter[str] = Counter()
            total_ms = slowest_ms = 0.0
            slowest_id = None
            max_rows = empty = truncated = 0

            for example in examples:
                result = run_query(db_path(example.db_id), example.gold_sql, timeout_s=args.timeout)
                statuses[result.status] += 1
                total_ms += result.elapsed_ms
                if result.elapsed_ms > slowest_ms:
                    slowest_ms, slowest_id = result.elapsed_ms, example.id
                if result.ok:
                    max_rows = max(max_rows, len(result.rows))
                    empty += not result.rows
                    truncated += result.truncated
                else:
                    record = {
                        "id": example.id,
                        "db_id": example.db_id,
                        "status": result.status,
                        "error": result.error,
                        "question": example.question,
                        "gold_sql": example.gold_sql,
                    }
                    failures.write(json.dumps(record, ensure_ascii=False) + "\n")

            summary[split] = {
                "examples": len(examples),
                "ok": statuses["ok"],
                "error": statuses["error"],
                "timeout": statuses["timeout"],
                "ok_but_empty_result": empty,
                "truncated": truncated,
                "max_rows_returned": max_rows,
                "total_seconds": round(total_ms / 1000, 1),
                "slowest_ms": round(slowest_ms, 1),
                "slowest_id": slowest_id,
            }

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
