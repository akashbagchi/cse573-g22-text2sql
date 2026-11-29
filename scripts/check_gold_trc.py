"""Check the hand-written gold TRC set against gold SQL.

Usage:
    python scripts/check_gold_trc.py [--gold reports/trc_gold/gold_trc.jsonl]
                                     [--subset reports/trc_subset/dev_trc_subset.json]

Every line of the gold file is compiled with text2sql.trc (gates G1-G3, then the
deterministic translator). The SQL must match gold on EX and EM for every subset id the
line covers, and together the lines must cover the whole subset exactly once. Writes
reports/trc_gold/check.json (counts, problems, the translated SQL per id) and exits 1 if
anything fails.

This is the acceptance test for the translator ("Akshaya's gold TRC set translates to
SQL that matches gold on EX"); tests/test_trc_gold.py runs the same check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from text2sql.evaluation import SpiderEvaluator
from text2sql.spider import load_examples, load_schemas
from text2sql.trc_gold import GOLD_PATH, check_gold_trc, load_gold_trc
from text2sql.trc_subset import load_subset

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--subset", type=Path, default=ROOT / "reports" / "trc_subset" / "dev_trc_subset.json")
    parser.add_argument("--out", type=Path, help="default: check.json beside the gold file")
    args = parser.parse_args()

    examples = load_examples("dev")
    subset = load_subset(args.subset, examples)
    gold = load_gold_trc(args.gold)
    report = check_gold_trc(gold, subset, examples, load_schemas(), SpiderEvaluator())

    c = report["counts"]
    print(f"gold TRC lines: {c['gold_lines']} over {c['databases']} databases "
          f"({c['fewshot_ok']} usable as few-shot examples)")
    print(f"subset ids covered: {c['covered_ids']} / {c['subset_ids']}")
    print(f"compiled (G1-G3 + translator): {c['compiled']} / {c['gold_lines']}")
    print(f"EX vs gold: {c['ex']} / {c['covered_ids']}   EM vs gold: {c['em']} / {c['covered_ids']}")
    for problem in report["problems"]:
        print(f"PROBLEM {problem}", file=sys.stderr)

    out = args.out or args.gold.parent / "check.json"
    out.write_text(json.dumps({"subset_ids_sha256": subset["ids_sha256"], **report}, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"{'OK' if report['ok'] else 'FAILED'}: wrote {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
