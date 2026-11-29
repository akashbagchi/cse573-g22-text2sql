"""The hand-written gold TRC set for the TRC subset, and the check that it matches gold SQL.

    from text2sql.trc_gold import load_gold_trc, fewshot_pool
    gold = load_gold_trc()                       # list of dicts, one per distinct gold SQL
    pool = fewshot_pool(gold, exclude_db="pets_1")

File: reports/trc_gold/gold_trc.jsonl. One line per distinct gold SQL query in the frozen
subset (reports/trc_subset/dev_trc_subset.json); paraphrased questions that share a gold
query share a line. Fields:

    id          the representative example (the first subset id with this gold SQL)
    covers      every subset id with this gold SQL (the TRC must match all of them)
    db_id, question, gold_sql
    trc         the hand-written TRC (docs/trc_spec.md)
    fewshot_ok  false when the gold SQL disagrees with its question (a lowercase literal
                that finds nothing, a column the question asks for but gold drops, ...):
                fine as a translator test, a bad example to show a model
    note        why fewshot_ok is false, or anything else worth knowing; may be ""
    features    computed from the TRC: relations, exists_depth, distinct, or, like, ...

scripts/check_gold_trc.py compiles every line (G1-G3 + translator), runs the SQL and
requires EX = 1 and EM = 1 against gold for every id in `covers`.

Few-shot examples come from the dev subset, which is also the evaluation set. Pick them
from a different database than the question being asked (`exclude_db`), so the model never
sees the answer's schema in an example, and report which ids were used.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from text2sql.trc import compile_trc, parse_trc
from text2sql.trc.ast import And, Between, Comparison, Membership, Not, Or, Quantifier, Query

REPO = Path(__file__).resolve().parent.parent
GOLD_PATH = REPO / "reports" / "trc_gold" / "gold_trc.jsonl"

_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")


def gold_sql_key(sql: str) -> str:
    """Group paraphrases: collapse spaces, drop ';', lowercase outside quoted literals.

    Literals keep their case: 'Timmothy' and 'timmothy' are different queries on Spider's
    case-sensitive data.
    """
    parts = _QUOTED.split(sql.strip().rstrip(";").strip())
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\s+", " ", parts[i]).lower()
    return "".join(parts).strip()


def trc_features(trc: str) -> dict[str, Any]:
    """Structural tags of one TRC query, for stratifying the few-shot pool and tests."""
    query: Query = parse_trc(trc)
    counts = {"relations": 0, "exists_depth": 0, "or": False, "like": False, "between": False,
              "not_equal": False, "attr_vs_attr": False}

    def walk(node, depth: int) -> None:
        if isinstance(node, Membership):
            counts["relations"] += 1
        elif isinstance(node, Quantifier):
            counts["exists_depth"] = max(counts["exists_depth"], depth + 1)
            walk(node.body, depth + 1)
        elif isinstance(node, (And, Or)):
            if isinstance(node, Or):
                counts["or"] = True
            for part in node.parts:
                walk(part, depth)
        elif isinstance(node, Not):
            walk(node.body, depth)
        elif isinstance(node, Between):
            counts["between"] = True
        elif isinstance(node, Comparison):
            op = node.op.upper()
            counts["like"] |= op == "LIKE"
            counts["not_equal"] |= op in ("!=", "<>")
            vars_ = {type(t).__name__ for t in (node.left, node.right)}
            if vars_ == {"AttrRef"} and getattr(node.left, "var", None) == getattr(node.right, "var", None):
                counts["attr_vs_attr"] = True

    walk(query.body, 0)
    counts["distinct"] = query.distinct
    counts["projected"] = len(query.targets)
    return counts


def load_gold_trc(path: Path | str = GOLD_PATH) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fewshot_pool(gold: list[dict[str, Any]], exclude_db: str | None = None) -> list[dict[str, Any]]:
    """Lines fit to show a model: fewshot_ok, and not from `exclude_db`."""
    return [g for g in gold if g["fewshot_ok"] and g["db_id"] != exclude_db]


def check_gold_trc(gold, subset: dict, examples, schemas, evaluator) -> dict[str, Any]:
    """Compile every gold TRC and score it against gold SQL for each id it covers.

    Returns {"ok": bool, "problems": [...], "counts": {...}, "per_id": [...]}.
    """
    by_id = {e.id: e for e in examples}
    subset_ids = list(subset["ids"])
    problems: list[str] = []
    per_id: list[dict[str, Any]] = []
    covered: dict[str, str] = {}

    groups: dict[str, list[str]] = {}
    for i in subset_ids:
        groups.setdefault(gold_sql_key(by_id[i].gold_sql), []).append(i)

    for g in gold:
        example = by_id.get(g["id"])
        if example is None:
            problems.append(f"{g['id']}: not in the split")
            continue
        if g["gold_sql"] != example.gold_sql or g["db_id"] != example.db_id or g["question"] != example.question:
            problems.append(f"{g['id']}: db_id, question or gold_sql differs from Spider")
        expected = groups.get(gold_sql_key(example.gold_sql), [])
        if sorted(g["covers"]) != sorted(expected):
            problems.append(f"{g['id']}: covers {g['covers']} but the subset ids with this gold SQL are {expected}")
        for i in g["covers"]:
            if i in covered:
                problems.append(f"{i}: covered by both {covered[i]} and {g['id']}")
            covered[i] = g["id"]

        result = compile_trc(g["trc"], schemas[g["db_id"]], extract=False)
        if not result.ok:
            problems.append(f"{g['id']}: {result.error_message()}")
            per_id.extend({"id": i, "gold_id": g["id"], "ok": False, "em": 0, "ex": 0} for i in g["covers"])
            continue
        for i in g["covers"]:
            em, _ = evaluator.exact_match(by_id[i], result.sql)
            ex = evaluator.execution_match(by_id[i], result.sql)
            if not (em and ex):
                problems.append(f"{i}: translated SQL does not match gold (em={em}, ex={ex}): {result.sql}")
            per_id.append({"id": i, "gold_id": g["id"], "ok": True, "em": em, "ex": ex, "sql": result.sql})

    uncovered = [i for i in subset_ids if i not in covered]
    if uncovered:
        problems.append(f"{len(uncovered)} subset ids have no gold TRC: {uncovered[:10]}")
    outside = [i for i in covered if i not in set(subset_ids)]
    if outside:
        problems.append(f"{len(outside)} covered ids are not in the subset: {outside[:10]}")

    counts = {
        "gold_lines": len(gold),
        "subset_ids": len(subset_ids),
        "covered_ids": len(covered),
        "compiled": sum(1 for g in gold if compile_trc(g["trc"], schemas[g["db_id"]], extract=False).ok),
        "ex": sum(p["ex"] for p in per_id),
        "em": sum(p["em"] for p in per_id),
        "fewshot_ok": sum(g["fewshot_ok"] for g in gold),
        "databases": len({g["db_id"] for g in gold}),
    }
    return {"ok": not problems, "problems": problems, "counts": counts, "per_id": per_id}
