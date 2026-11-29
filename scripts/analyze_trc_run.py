"""Read-only analysis of a full TRC run against the direct-SQL run. Writes nothing.

Usage:
    python scripts/analyze_trc_run.py runs/<trc_run> runs/<direct_run>
Reads <trc>/predictions.jsonl, <trc>/eval_trc/{per_example.jsonl,metrics.json} and
<direct>/eval/per_example.jsonl (scores written by scripts/evaluate.py).
"""

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from text2sql.sql_tagger import tag_sql
from text2sql.structure_metrics import get_categories
from text2sql.trc_subset import ids_digest

ROOT = Path(__file__).resolve().parents[1]
DEV_SET_SIZE = 15
trc_dir, direct_dir = Path(sys.argv[1]), Path(sys.argv[2])


def jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


subset = json.loads((ROOT / "reports" / "trc_subset" / "dev_trc_subset.json").read_text(encoding="utf-8"))
ids = subset["ids"]
preds = jsonl(trc_dir / "predictions.jsonl")
trc = {r["id"]: r for r in jsonl(trc_dir / "eval_trc" / "per_example.jsonl")}
direct = {r["id"]: r for r in jsonl(direct_dir / "eval" / "per_example.jsonl")}
metrics = json.loads((trc_dir / "eval_trc" / "metrics.json").read_text(encoding="utf-8"))["metrics"]
info = json.loads((trc_dir / "run.json").read_text(encoding="utf-8"))

print("## checks")
print("prediction lines:", len(preds))
pred_ids = [r["id"] for r in preds]
print("ids equal the subset ids, in order:", pred_ids == ids)
print("sha256 of prediction ids:", ids_digest(pred_ids))
print("subset ids_sha256:       ", subset["ids_sha256"])
print("run.json prompt_version:", info["prompt_version"], "| git_commit:", info["git_commit"])
print("status counts:", dict(Counter(r["status"] for r in preds)))
assert set(ids) <= set(direct), "direct run lacks some subset ids"


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def pct(x):
    return "  n/a" if x != x else f"{100 * x:5.1f}"


def rates(table, group):
    return [mean(table[i][k] for i in group) for k in ("em", "ex", "val")]


# my numbers must reproduce the evaluator's before any subset of them is trusted
for key, value in zip(("em", "ex", "val"), rates(trc, ids)):
    assert abs(value - metrics["overall"][key]) < 1e-9, key
assert abs(mean(trc[i]["passed_gates"] for i in ids) - metrics["coverage"]) < 1e-9
fallback = {i: trc[i] if trc[i]["passed_gates"] else direct[i] for i in ids}
for key, value in zip(("em", "ex", "val"), rates(fallback, ids)):
    assert abs(value - metrics["fallback"][key]) < 1e-9, "fallback " + key
print("recomputed overall, coverage and fallback match eval_trc/metrics.json: True")

groups = {"all 259": ids, "held-out 244": ids[DEV_SET_SIZE:], "dev set 15": ids[:DEV_SET_SIZE]}

print("\n## overall")
print(f"{'group':14} {'system':14} {'n':>4} {'EM':>6} {'EX':>6} {'VAL':>6} {'COV':>6}")
for name, group in groups.items():
    print(f"{name:14} {'TRC':14} {len(group):4} " + " ".join(f"{pct(v):>6}" for v in rates(trc, group))
          + f" {pct(mean(trc[i]['passed_gates'] for i in group)):>6}")
    print(f"{name:14} {'direct SQL':14} {len(group):4} " + " ".join(f"{pct(v):>6}" for v in rates(direct, group))
          + f" {'-':>6}")
    print(f"{name:14} {'TRC+fallback':14} {len(group):4} " + " ".join(f"{pct(v):>6}" for v in rates(fallback, group))
          + f" {'-':>6}   (secondary; fallback used on {sum(not trc[i]['passed_gates'] for i in group)})")

print("\n## head to head on EX")
for name, group in groups.items():
    c = Counter((trc[i]["ex"], direct[i]["ex"]) for i in group)
    print(f"{name:14} both right {c[(1,1)]} | only TRC {c[(1,0)]} | only direct {c[(0,1)]} | both wrong {c[(0,0)]}")

print("\n## gates")
for name, group in groups.items():
    final = Counter(trc[i]["failure"] for i in group if not trc[i]["passed_gates"])
    first = Counter(trc[i]["first_failure"] for i in group if trc[i]["first_failure"])
    retried = [i for i in group if trc[i]["attempts"] > 1]
    repaired = [i for i in group if trc[i]["repaired"]]
    first_pass = sum(trc[i]["passed_gates"] and not trc[i]["repaired"] for i in group)
    print(f"{name}: first-try pass {first_pass}/{len(group)} ({pct(first_pass/len(group)).strip()}%) | "
          f"retried {len(retried)} | repaired {len(repaired)} | EM on repaired {pct(mean(trc[i]['em'] for i in repaired)).strip()} "
          f"| EX on repaired {pct(mean(trc[i]['ex'] for i in repaired)).strip()}")
    for kind in ("parse", "schema", "scope", "nesting", "execute", "no_output", "error", "timeout"):
        print(f"   {kind:10} final {final[kind]:4}   first try {first[kind]:4}")
    print(f"   {'total':10} final {sum(final.values()):4}   first try {sum(first.values()):4}")
    no = [i for i in group if trc[i]["passed_gates"]]
    print(f"   EM/EX on the {len(no)} that passed every gate: {pct(mean(trc[i]['em'] for i in no)).strip()} / "
          f"{pct(mean(trc[i]['ex'] for i in no)).strip()}")


def breakdown(title, keyfunc, order):
    for name in ("all 259", "held-out 244"):
        buckets = defaultdict(list)
        for i in groups[name]:
            for key in keyfunc(i):
                buckets[key].append(i)
        print(f"\n## by {title}, {name}")
        print(f"{'':16} {'n':>4} | {'TRC EM':>6} {'EX':>6} {'VAL':>6} {'COV':>6} | {'dir EM':>6} {'EX':>6} {'VAL':>6}")
        for key in order:
            g = buckets.get(key)
            if not g:
                continue
            print(f"{key:16} {len(g):4} | " + " ".join(f"{pct(v):>6}" for v in rates(trc, g))
                  + f" {pct(mean(trc[i]['passed_gates'] for i in g)):>6} | "
                  + " ".join(f"{pct(v):>6}" for v in rates(direct, g)))


structures = {i: get_categories(tag_sql(trc[i]["gold_sql"])) for i in ids}
breakdown("hardness", lambda i: [trc[i]["hardness"]], ["easy", "medium", "hard", "extra", "unknown"])
breakdown("gold SQL structure", lambda i: structures[i],
          ["simple", "join", "multiple_joins", "nested_query", "deep_nesting"])

# --------------------------------------------------------------------------- failure types


def outside_quotes(text):
    return re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", "''", text or "")


def subtypes(line):
    """Rule-of-thumb labels for the final try of a failed line."""
    last = line["intermediate"]["tries"][-1]
    gate, error, text = line["intermediate"]["gate_failed"], last["error"] or "", outside_quotes(last["trc"])
    if gate == "parse":
        if last["trc"] is None:
            return ["parse: no { } query in the reply"]
        if re.search(r"\(\s*SELECT\b", text, re.I):
            return ["parse: SQL subquery (SELECT ...) inside TRC"]
        if re.search(r"\b[A-Za-z_]\w*\s*\(\s*\w+\.\w+|\b(?!EXISTS\b)\w+\.\w+\s*\(|\b[A-Za-z_]\w*\(\s*\w+\s*,\s*\w+\s*\)", text):
            return ["parse: malformed table binding (column, two arguments or prefix)"]
        if text.count("(") != text.count(")") or text.count("{") != text.count("}"):
            return ["parse: unbalanced parentheses or braces"]
        if re.search(r"\bIN\s*[\(\[]", text, re.I):
            return ["parse: SQL-style IN (...)"]
        if "found ','" in error:
            return ["parse: comma between conditions"]
        return ["parse: other syntax"]
    if gate == "schema":
        found = []
        for needle, label in (
            ("has no attribute", "schema: column not in that table"),
            ("unknown relation", "schema: unknown table"),
            ("is used outside the EXISTS", "schema: variable used outside its EXISTS"),
            ("is not bound", "schema: variable never bound"),
            ("bound more than once", "schema: variable bound twice"),
            ("quantified but never given a relation", "schema: EXISTS variable given no table"),
            ("cannot appear inside OR", "schema: table binding inside OR / NOT"),
            ("must be bound at the top level", "schema: returns a variable from inside EXISTS"),
            ("different types", "schema: type clash"),
            ("is a number but is compared", "schema: type clash"),
            ("LIKE needs", "schema: bad LIKE"),
        ):
            if needle in error and label not in found:
                found.append(label)
        return found or ["schema: other"]
    if gate:
        return [f"{gate}: {error.split(': ', 1)[-1][:60]}"]
    return [line["status"]]


by_id = {r["id"]: r for r in preds}
failed = [r for r in preds if r["status"] != "ok"]
tally = defaultdict(list)
for r in failed:
    for label in subtypes(r):
        tally[label].append(r["id"])
print(f"\n## failure types (final try of the {len(failed)} failed queries; a query can have several schema labels)")
for label, group in sorted(tally.items(), key=lambda kv: (-len(kv[1]), kv[0])):
    held = sum(i in set(ids[DEV_SET_SIZE:]) for i in group)
    print(f"{len(group):4}  (held-out {held:3})  {label}")

print("\n## examples of the most common types (held-out ids)")
for label, group in sorted(tally.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]:
    print(f"\n-- {label}")
    shown_dbs = set()
    shown = 0
    for i in group:
        r = by_id[i]
        if i in ids[:DEV_SET_SIZE] or r["db_id"] in shown_dbs:
            continue
        shown_dbs.add(r["db_id"])
        shown += 1
        last = r["intermediate"]["tries"][-1]
        print(f"{i} {r['db_id']}: {r['question']}")
        print(f"   trc: {(last['trc'] or r['raw_output'])[:300]}")
        print(f"   err: {(last['error'] or '')[:220]}")
        if shown == 2:
            break

print("\n## passed every gate but wrong (EX 0)")
for name, group in groups.items():
    wrong = [i for i in group if trc[i]["passed_gates"] and not trc[i]["ex"]]
    cross = [i for i in wrong if re.search(r"JOIN\s+\S+\s+AS\s+T\d+(?!\d)(?!\s+ON\b)", by_id[i]["pred_sql"] or "")]
    print(f"{name:14} {len(wrong)} wrong; {len(cross)} of them contain an unlinked (cross) join; EM=1 among wrong: {sum(trc[i]['em'] for i in wrong)}")
gold_distinct = [i for i in ids if re.search(r"\bDISTINCT\b", trc[i]["gold_sql"], re.I)]
ok_gd = [i for i in gold_distinct if trc[i]["passed_gates"]]
print(f"DISTINCT: gold uses it on {len(gold_distinct)}/259; of the {len(ok_gd)} of those that passed gates, "
      f"the TRC SQL uses DISTINCT on {sum('DISTINCT' in (by_id[i]['pred_sql'] or '') for i in ok_gd)}")

print("\n## timing")
seconds = [r["latency_ms"] / 1000 for r in preds]
one = [r["latency_ms"] / 1000 for r in preds if r["attempts"] == 1]
two = [r["latency_ms"] / 1000 for r in preds if r["attempts"] == 2]
print(f"mean {mean(seconds):.2f}s | without first {mean(seconds[1:]):.2f}s | median {statistics.median(seconds):.2f}s | "
      f"one try {mean(one):.2f}s (n={len(one)}) | two tries {mean(two):.2f}s (n={len(two)}) | total {sum(seconds)/60:.1f} min")
print("longest final reply, characters:", max(len(r["raw_output"]) for r in preds),
      "| final replies over 600 characters (may have hit the 256-token cap):", sum(len(r["raw_output"]) > 600 for r in preds))
print("model requests expected:", sum(r["attempts"] for r in preds))
