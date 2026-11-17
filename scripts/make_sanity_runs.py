"""Write the two evaluator sanity runs (gold and deliberately broken) into runs/.

Usage: python scripts/make_sanity_runs.py [--split dev] [--runs-dir runs]
Then: python scripts/evaluate.py runs/sanity-gold_<date>_a runs/sanity-broken_<date>_a
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from text2sql.sanity_runs import BROKEN_CASES, make_sanity_runs
from text2sql.spider import load_examples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--suffix", default="a")
    args = parser.parse_args()

    examples = load_examples(args.split)
    gold_dir, broken_dir = make_sanity_runs(examples, args.runs_dir, args.split, args.suffix)
    print(f"wrote {gold_dir}\nwrote {broken_dir}")
    print("broken cases cycle by example index; expected (EM, EX, VAL) per case:")
    for case, expected in BROKEN_CASES.items():
        print(f"  {case:14} {expected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
