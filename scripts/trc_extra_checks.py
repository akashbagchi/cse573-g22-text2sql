"""Read-only: direct SQL on the queries TRC passed, and literal 'relation(' placeholders.

Usage:
    python scripts/trc_extra_checks.py runs/<trc_run> runs/<direct_run>
Reads <trc>/predictions.jsonl, <trc>/eval_trc/per_example.jsonl and
<direct>/eval/per_example.jsonl (scores written by scripts/evaluate.py).
"""

import json
import re
import sys
from pathlib import Path


def jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


ROOT = Path(__file__).resolve().parents[1]
trc_dir, direct_dir = Path(sys.argv[1]), Path(sys.argv[2])
ids = json.loads((ROOT / "reports" / "trc_subset" / "dev_trc_subset.json").read_text(encoding="utf-8"))["ids"]
trc = {r["id"]: r for r in jsonl(trc_dir / "eval_trc" / "per_example.jsonl")}
direct = {r["id"]: r for r in jsonl(direct_dir / "eval" / "per_example.jsonl")}
preds = {r["id"]: r for r in jsonl(trc_dir / "predictions.jsonl")}

for name, group in (("all 259", ids), ("held-out 244", ids[15:])):
    for label, part in (("TRC passed", [i for i in group if trc[i]["passed_gates"]]),
                        ("TRC failed", [i for i in group if not trc[i]["passed_gates"]])):
        n = len(part)
        line = f"{name:13} {label:11} n={n:3}  direct EM {100 * sum(direct[i]['em'] for i in part) / n:5.1f} EX {100 * sum(direct[i]['ex'] for i in part) / n:5.1f}"
        if label == "TRC passed":
            line += f"  |  TRC EM {100 * sum(trc[i]['em'] for i in part) / n:5.1f} EX {100 * sum(trc[i]['ex'] for i in part) / n:5.1f}"
        print(line)

placeholder = re.compile(r"\brelation\s*\(", re.IGNORECASE)
failed = [i for i in ids if preds[i]["status"] != "ok"]
hit = [i for i in failed if placeholder.search(preds[i]["intermediate"]["tries"][-1]["trc"] or "")]
introduced = [i for i in hit if preds[i]["attempts"] > 1
              and not placeholder.search(preds[i]["intermediate"]["tries"][0]["trc"] or "")]
print(f"failed queries whose final TRC contains a literal relation(...): {len(hit)} of {len(failed)}; "
      f"absent from the first try, appeared on the retry: {len(introduced)}")
same = sum(preds[i]["intermediate"]["tries"][0]["trc"] == preds[i]["intermediate"]["tries"][-1]["trc"]
           for i in failed if preds[i]["attempts"] == 2)
retried_failed = sum(preds[i]["attempts"] == 2 for i in failed)
print(f"failed retries that returned exactly the same TRC: {same} of {retried_failed}")
print("repaired queries answered correctly (EX):", sum(trc[i]["ex"] for i in ids if trc[i]["repaired"]))
