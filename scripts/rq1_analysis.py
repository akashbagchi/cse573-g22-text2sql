"""RQ1 failure analysis: failure category x SQL structure for several scored runs.

Usage:
    python scripts/rq1_analysis.py heuristic=runs/heuristic_<date>_a bilstm=runs/bilstm_<date>_a \
        flant5=runs/flant5_<date>_full mistral7b=runs/mistral7b-base_<date>_full [--per-cell 3]

Each argument is name=run_folder (or just the folder; its run.json system is the name).
The run must already be scored with scripts/evaluate.py (it reads eval/per_example.jsonl),
on the whole dev split. The categories are defined in text2sql/rq1_analysis.py.

Writes reports/rq1/:
    rq1_tables.md          EX by structure, failure categories per system, category x structure
    rq1_metrics.json       the same numbers
    review_sample.jsonl    a few failures per (system, primary category) to check by hand
    failures.jsonl         every failure with its labels, categories and gold structures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from text2sql.rq1_analysis import analyze_runs, format_tables, sample_for_review
from text2sql.spider import load_schemas
from text2sql.sql_tagger import tag_sql

ROOT = Path(__file__).resolve().parents[1]


def load_run(arg: str) -> tuple[str, Path, list[dict]]:
    name, _, folder = arg.rpartition("=") if "=" in arg else ("", "", arg)
    run_dir = Path(folder)
    per_example = run_dir / "eval" / "per_example.jsonl"
    if not per_example.is_file():
        raise SystemExit(f"{per_example} not found: score the run with scripts/evaluate.py first")
    if not name:
        info = run_dir / "run.json"
        name = json.loads(info.read_text(encoding="utf-8"))["system"] if info.is_file() else run_dir.name
    rows = [json.loads(line) for line in per_example.read_text(encoding="utf-8").splitlines() if line.strip()]
    return name, run_dir, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="name=run_folder")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "rq1")
    parser.add_argument("--per-cell", type=int, default=3, help="review examples per (system, primary category)")
    args = parser.parse_args()

    runs, sources = {}, {}
    for arg in args.runs:
        name, run_dir, rows = load_run(arg)
        if name in runs:
            raise SystemExit(f"two runs are called {name!r}; name them with name=folder")
        runs[name], sources[name] = rows, run_dir.name
    ids = [sorted(r["id"] for r in rows) for rows in runs.values()]
    if any(i != ids[0] for i in ids):
        raise SystemExit("the runs do not cover the same examples; RQ1 compares systems on the same queries")

    tags = {}
    for row in next(iter(runs.values())):
        try:
            tags[row["id"]] = tag_sql(row["gold_sql"])
        except Exception:
            tags[row["id"]] = None

    columns_by_db = {
        db: {c.name.lower() for t in schema.tables for c in t.columns} for db, schema in load_schemas().items()
    }
    analysis = analyze_runs(runs, tags, columns_by_db)
    args.out.mkdir(parents=True, exist_ok=True)
    tables = format_tables(analysis)
    header = "Runs: " + ", ".join(f"{name} = `{src}`" for name, src in sources.items()) + "\n\n"
    (args.out / "rq1_tables.md").write_text(header + tables, encoding="utf-8")
    metrics = {name: {k: v for k, v in r.items() if k != "failures"} for name, r in analysis.items()}
    (args.out / "rq1_metrics.json").write_text(json.dumps({"runs": sources, "systems": metrics}, indent=2) + "\n",
                                               encoding="utf-8")
    with (args.out / "failures.jsonl").open("w", encoding="utf-8") as handle:
        for name, r in analysis.items():
            for f in r["failures"]:
                handle.write(json.dumps({"system": name, "id": f["id"], "primary": f["primary"],
                                         "categories": f["categories"], "labels": f["labels"],
                                         "structures": f["structures"], "pred_sql": f["pred_sql"]},
                                        ensure_ascii=False) + "\n")
    with (args.out / "review_sample.jsonl").open("w", encoding="utf-8") as handle:
        for item in sample_for_review(analysis, args.per_cell):
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(tables)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
