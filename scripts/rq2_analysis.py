"""RQ2: Mistral-7B base vs QLoRA, by failure category and SQL structure.

Usage:
    python scripts/rq2_analysis.py [--pairs experiments/analysis/paired_transitions.jsonl] [--out reports/rq2]

Reads the paired base / QLoRA predictions Bruce committed (one line per dev query, with
base_sql and qlora_sql from the same Hugging Face 4-bit pipeline), re-scores both sides
with the shared evaluator and stops if a score differs from the file's own. Writes:

    rq2_tables.md         headline, paired transitions with McNemar p, fix rate by the base
                          failure's category, categories before / after, by structure, by
                          hardness, RQ1-format category shares
    rq2_metrics.json      the same numbers
    per_query.jsonl       each query's base / QLoRA EX and primary failure category
    review_sample.jsonl   random fixed and broken queries, for checking by hand
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

from text2sql.evaluation import SpiderEvaluator
from text2sql.rq2_analysis import compare_runs, format_tables
from text2sql.spider import load_examples, load_schemas
from text2sql.sql_tagger import tag_sql

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=ROOT / "experiments" / "analysis" / "paired_transitions.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "rq2")
    parser.add_argument("--per-group", type=int, default=12, help="fixed and broken queries to sample for review")
    args = parser.parse_args()

    pairs = [json.loads(line) for line in args.pairs.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = {e.id: e for e in load_examples("dev")}
    if {p["id"] for p in pairs} != set(examples):
        raise SystemExit("the pairs file does not cover exactly the dev split")

    evaluator = SpiderEvaluator()
    rows = {"base": [], "qlora": []}
    mismatches = []
    for p in pairs:
        example = examples[p["id"]]
        for side in rows:
            sql = p[f"{side}_sql"] or None
            score = asdict(evaluator.score(example, {"pred_sql": sql, "status": "ok" if sql else "no_sql"}))
            for k in ("em", "ex", "val"):
                if score[k] != p[f"{side}_{k}"]:
                    mismatches.append(f"{p['id']} {side} {k}: file {p[f'{side}_{k}']} vs evaluator {score[k]}")
            rows[side].append(score)
    if mismatches:
        print("\n".join(mismatches[:20]), file=sys.stderr)
        raise SystemExit(f"{len(mismatches)} scores differ from the pairs file")

    tags = {}
    for e in examples.values():
        try:
            tags[e.id] = tag_sql(e.gold_sql)
        except Exception:
            tags[e.id] = None
    columns = {db: {c.name.lower() for t in s.tables for c in t.columns} for db, s in load_schemas().items()}

    result = compare_runs(rows["base"], rows["qlora"], tags, columns)
    names = ("Mistral-7B-Instruct-v0.3, 4-bit NF4, no adapter", "same, with the QLoRA adapter")
    tables = format_tables(result, names)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rq2_tables.md").write_text(tables, encoding="utf-8")
    metrics = {k: v for k, v in result.items() if k != "per_query"}
    (args.out / "rq2_metrics.json").write_text(
        json.dumps({"source": str(args.pairs.relative_to(ROOT)), **metrics}, indent=2) + "\n", encoding="utf-8")
    with (args.out / "per_query.jsonl").open("w", encoding="utf-8") as handle:
        for q in result["per_query"]:
            handle.write(json.dumps(q) + "\n")

    by_id = {p["id"]: p for p in pairs}
    per_query = {q["id"]: q for q in result["per_query"]}
    rng = random.Random(573)
    with (args.out / "review_sample.jsonl").open("w", encoding="utf-8") as handle:
        for kind, keep in (("fixed", lambda q: q["qlora_ex"] and not q["base_ex"]),
                           ("broken", lambda q: q["base_ex"] and not q["qlora_ex"])):
            pool = [i for i, q in per_query.items() if keep(q)]
            for i in sorted(rng.sample(pool, min(args.per_group, len(pool)))):
                p, q = by_id[i], per_query[i]
                handle.write(json.dumps({"kind": kind, "id": i, "question": p["question"], "gold_sql": p["gold_sql"],
                                         "base_sql": p["base_sql"], "qlora_sql": p["qlora_sql"],
                                         "base_primary": q["base_primary"], "qlora_primary": q["qlora_primary"]},
                                        ensure_ascii=False) + "\n")
    print(tables)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
