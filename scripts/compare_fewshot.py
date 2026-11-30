"""Read-only comparison: TRC trc_v2 vs direct zero-shot vs direct 8-shot. Writes nothing.

Usage:
    python scripts/compare_fewshot.py runs/<trc_run> runs/<zero_shot_run> runs/<fewshot_run>
Reads each run's predictions.jsonl, the TRC run's eval_trc/ and the two direct runs'
eval/ (written by scripts/evaluate_trc.py and scripts/evaluate.py).
"""

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from text2sql.evaluation import clean_sql
from text2sql.trc_subset import ids_digest

ROOT = Path(__file__).resolve().parents[1]
trc_dir, base_dir, few_dir = map(Path, sys.argv[1:4])


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def by_id(path):
    with Path(path).open(encoding="utf-8") as handle:
        return {r["id"]: r for r in map(json.loads, handle)}


subset = load(ROOT / "reports" / "trc_subset" / "dev_trc_subset.json")
ids = subset["ids"]
held = ids[15:]
trc = by_id(trc_dir / "eval_trc" / "per_example.jsonl")
base = by_id(base_dir / "eval" / "per_example.jsonl")
few = by_id(few_dir / "eval" / "per_example.jsonl")
base_p = by_id(base_dir / "predictions.jsonl")
few_p = by_id(few_dir / "predictions.jsonl")
trc_p = by_id(trc_dir / "predictions.jsonl")

print("## checks")
print("8-shot lines:", len(few_p), "| ids in subset order:", list(few_p) == ids)
print("sha256 of 8-shot ids:", ids_digest(list(few_p)))
print("subset ids_sha256:   ", subset["ids_sha256"])
print("scored 8-shot ids:", len(few), "| same set as subset:", set(few) == set(ids))
print("same fewshot_ids, same order, as the TRC run on every line:",
      all(few_p[i]["fewshot_ids"] == trc_p[i]["fewshot_ids"] for i in ids))


def mean(values):
    values = list(values)
    return sum(values) / len(values)


# TRC counted on the first try only (a repaired query counts as failed)
first = {i: {k: (0 if trc[i]["repaired"] else trc[i][k]) for k in ("em", "ex", "val")} for i in ids}

# my numbers must reproduce the evaluators' own before they are split
trc_m = load(trc_dir / "eval_trc" / "metrics.json")["metrics"]
few_m = load(few_dir / "eval" / "metrics.json")["metrics"]["levels"]["all"]
base_m = load(base_dir / "eval" / "metrics.json")["metrics"]["levels"]["all"]
for key in ("em", "ex", "val"):
    assert abs(mean(trc[i][key] for i in ids) - trc_m["overall"][key]) < 1e-9
    assert abs(mean(first[i][key] for i in ids) - trc_m["without_repair"][key]) < 1e-9
    assert abs(mean(few[i][key] for i in ids) - few_m[key]) < 1e-9
    assert abs(mean(base[i][key] for i in base) - base_m[key]) < 1e-9
print("recomputed numbers match each run's metrics.json: True")

systems = [("TRC trc_v2", trc), ("direct zero-shot", base), ("direct 8-shot", few),
           ("TRC first try only (secondary)", first)]
print("\n## EM / EX / VAL")
for name, group in (("all 259", ids), ("held-out 244", held)):
    print(name)
    for label, table in systems:
        print(f"   {label:32} " + " / ".join(f"{100 * mean(table[i][k] for i in group):5.1f}" for k in ("em", "ex", "val")))

print("\n## predictions that fail to run (VAL 0)")
for name, group in (("all 259", ids), ("held-out 244", held)):
    gate = Counter(trc[i]["failure"] for i in group if not trc[i]["passed_gates"])
    print(f"{name}: TRC {sum(not trc[i]['val'] for i in group)} (gate failures: {dict(gate)})")
    for label, table in (("direct zero-shot", base), ("direct 8-shot", few)):
        bad = [i for i in group if not table[i]["val"]]
        kinds = Counter(table[i]["exec_status"] or "no_sql" for i in bad)
        errors = Counter(re.sub(r"^\w+: ", "", table[i]["exec_error"] or "no SQL").split(":")[0] for i in bad)
        print(f"   {label}: {len(bad)}  kinds {dict(kinds)}  most common errors {errors.most_common(4)}")


def lowered(sql):
    parts = re.split(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""", sql or "")
    return "".join(p if k % 2 else p.lower() for k, p in enumerate(parts))


print("\n## 8-shot output vs zero-shot output")
for name, group in (("all 259", ids), ("held-out 244", held)):
    n = len(group)
    exact = sum(base_p[i]["pred_sql"] != few_p[i]["pred_sql"] for i in group)
    cleaned = sum(clean_sql(base_p[i]["pred_sql"]) != clean_sql(few_p[i]["pred_sql"]) for i in group)
    nocase = sum(lowered(clean_sql(base_p[i]["pred_sql"])) != lowered(clean_sql(few_p[i]["pred_sql"])) for i in group)
    print(f"{name}: differs exactly {exact}/{n} ({100 * exact / n:.1f}%) | after whitespace and ';' cleanup {cleaned} "
          f"({100 * cleaned / n:.1f}%) | also ignoring letter case outside quotes {nocase} ({100 * nocase / n:.1f}%)")
    for k in ("em", "ex", "val"):
        gained = sum(few[i][k] and not base[i][k] for i in group)
        lost = sum(base[i][k] and not few[i][k] for i in group)
        print(f"   {k.upper():3}: 8-shot fixed {gained}, broke {lost}, net {gained - lost:+d}")

print("\n## EX head to head")
for name, group in (("all 259", ids), ("held-out 244", held)):
    for label, other in (("TRC", trc), ("zero-shot", base)):
        c = Counter((few[i]["ex"], other[i]["ex"]) for i in group)
        print(f"{name}: 8-shot vs {label:9}: both right {c[(1, 1)]} | only 8-shot {c[(1, 0)]} | only {label} {c[(0, 1)]} | both wrong {c[(0, 0)]}")

print("\n## 8-shot run")
statuses = Counter(r["status"] for r in few_p.values())
seconds = [r["latency_ms"] / 1000 for r in few_p.values()]
base_seconds = [base_p[i]["latency_ms"] / 1000 for i in ids]
print("status counts:", dict(statuses))
print(f"seconds/example: mean {statistics.mean(seconds):.2f}, median {statistics.median(seconds):.2f} | "
      f"zero-shot on the same ids: mean {statistics.mean(base_seconds):.2f}")
print("longest raw reply, characters:", max(len(r["raw_output"]) for r in few_p.values()),
      "| replies containing a further 'Question:':", sum("Question:" in r["raw_output"] for r in few_p.values()))
