"""Select the dev queries in TRC scope from gold SQL and freeze their ids.

Usage:
    python scripts/select_trc_subset.py                 # write the subset (first time)
    python scripts/select_trc_subset.py --check         # recompute and compare, write nothing
    python scripts/select_trc_subset.py --force         # replace a frozen subset (avoid!)

Writes reports/trc_subset/<split>_trc_subset.json (tracked in git, unlike runs/):
the rule, counts by hardness / structure / exclusion reason, the ids with their
questions and gold SQL, and the reasons each other query was left out. The scope
rule is in text2sql/trc_subset.py.

The subset must be fixed before any TRC inference. Once the file exists, running the
script again leaves it alone if the ids are unchanged and stops with exit code 1 if
they would change, unless --force is passed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

from text2sql.spider import load_examples
from text2sql.trc_subset import EXCLUSION_REASONS, SubsetFileError, load_subset, select_subset

ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
        ).stdout.strip()
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "train"], default="dev")
    parser.add_argument("--out", type=Path, help="default: reports/trc_subset/<split>_trc_subset.json")
    parser.add_argument("--check", action="store_true", help="compare with the existing file and write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite a subset whose ids would change")
    args = parser.parse_args()

    out = args.out or ROOT / "reports" / "trc_subset" / f"{args.split}_trc_subset.json"
    examples = load_examples(args.split)
    subset = select_subset(examples)
    data = subset.to_json(created=date.today().isoformat(), git_commit=git_commit())
    counts = data["counts"]

    print(f"{args.split}: {counts['in_scope']} of {counts['split_examples']} queries in TRC scope "
          f"({100 * counts['in_scope'] / counts['split_examples']:.1f}%)")
    print("by hardness:  " + ", ".join(f"{k} {v}" for k, v in counts["by_hardness"].items()))
    print("by structure: " + ", ".join(f"{k} {v}" for k, v in counts["by_structure"].items()))
    print(f"with DISTINCT: {counts['with_distinct']}")
    print("excluded for (a query can have several reasons):")
    for reason, n in counts["exclusion_reasons"].items():
        print(f"  {n:>5}  {EXCLUSION_REASONS[reason]}")

    if out.exists():
        try:
            existing = load_subset(out, examples)
        except SubsetFileError as exc:
            print(f"\nERROR: existing subset is broken: {exc}", file=sys.stderr)
            if not args.force:
                return 1
            existing = None
        if existing is not None and existing["ids"] == data["ids"]:
            print(f"\n{out} is up to date ({len(data['ids'])} ids, sha256 {data['ids_sha256'][:12]}); not rewritten.")
            return 0
        if existing is not None:
            added = sorted(set(data["ids"]) - set(existing["ids"]))
            removed = sorted(set(existing["ids"]) - set(data["ids"]))
            print(f"\nThe subset would change: +{len(added)} -{len(removed)} ids", file=sys.stderr)
            print(f"  added:   {added[:10]}{' ...' if len(added) > 10 else ''}", file=sys.stderr)
            print(f"  removed: {removed[:10]}{' ...' if len(removed) > 10 else ''}", file=sys.stderr)
            if args.check or not args.force:
                print("It is frozen; pass --force only if no TRC run has used it yet.", file=sys.stderr)
                return 1
    elif args.check:
        print(f"\n{out} does not exist yet.", file=sys.stderr)
        return 1

    if args.check:
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {out} ({len(data['ids'])} ids, sha256 {data['ids_sha256'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
