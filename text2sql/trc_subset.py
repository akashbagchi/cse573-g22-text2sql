"""Pick the Spider queries the TRC pipeline is meant to handle, from gold SQL only.

    from text2sql.trc_subset import check_scope, select_subset
    scope = check_scope("SELECT name FROM singer WHERE age > 30")
    scope.in_scope, scope.reasons          # True, []
    subset = select_subset(load_examples("dev"))

The command-line entry point is scripts/select_trc_subset.py. It writes the ids once to
reports/trc_subset/dev_trc_subset.json and refuses to change them afterwards, so the
subset is fixed before any TRC inference and every TRC / direct-SQL comparison uses the
same denominator.

Scope (slide 7, "Supported TRC subset v1"). A gold query is in scope when:

- it parses, and its structure tags (text2sql.sql_tagger.tag_sql) show no aggregation,
  GROUP BY, HAVING, ORDER BY, LIMIT or set operation, and nesting depth <= 1 (the outer
  query and its subqueries need at most 2 nested EXISTS levels);
- every subquery is a positive IN (SELECT ...) or EXISTS (SELECT ...): no NOT IN / NOT
  EXISTS (that is NOT EXISTS, out of scope with FOR ALL), no subquery in FROM, SELECT or
  a comparison;
- joins are inner joins (tuple-variable links); no LEFT / RIGHT / FULL OUTER JOIN;
- the SELECT list holds only columns or *: projection, no computed values;
- conditions are comparisons, LIKE, BETWEEN, IN (list), combined with AND / OR / NOT:
  no arithmetic, no function calls and no IS NULL tests.

These extra checks cover what the structure tags cannot see (negation, outer joins,
expressions). DISTINCT is allowed and recorded, since TRC returns a set but SQL without
DISTINCT returns a bag; the translator has to decide how to handle it.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError, TokenError

from text2sql.spider import Example
from text2sql.sql_tagger import tag_sql
from text2sql.structure_metrics import get_categories

SUBSET_VERSION = 1

# Every reason a gold query can be left out, with the text used in reports.
EXCLUSION_REASONS = {
    "unparseable": "gold SQL does not parse",
    "aggregation": "aggregate function (COUNT, SUM, AVG, MIN, MAX)",
    "group_by": "GROUP BY",
    "having": "HAVING",
    "order_by": "ORDER BY",
    "limit": "LIMIT",
    "set_operation": "UNION / INTERSECT / EXCEPT",
    "nesting_too_deep": "subquery nesting depth > 1 (more than 2 EXISTS levels)",
    "negated_subquery": "NOT IN / NOT EXISTS subquery (NOT EXISTS / FOR ALL)",
    "unsupported_subquery": "subquery outside a positive IN / EXISTS condition",
    "outer_join": "LEFT / RIGHT / FULL OUTER JOIN",
    "computed_projection": "SELECT list has something other than columns or *",
    "arithmetic": "arithmetic in a condition",
    "function_call": "non-aggregate function call",
    "null_test": "IS NULL / IS NOT NULL",
}

RULE_TEXT = [
    "gold SQL parses with sqlglot (sqlite dialect)",
    "structure tags: no aggregation, GROUP BY, HAVING, ORDER BY, LIMIT or set operation; nesting_depth <= 1",
    "subqueries only as positive IN (SELECT ...) or EXISTS (SELECT ...)",
    "inner joins only",
    "SELECT list: columns or * only",
    "conditions: comparisons, LIKE, BETWEEN, IN (list), AND / OR / NOT; no arithmetic, functions or IS NULL",
]

_TAG_REASONS = {
    "has_aggregation": "aggregation",
    "has_group_by": "group_by",
    "has_having": "having",
    "has_order_by": "order_by",
    "has_limit": "limit",
    "has_set_operation": "set_operation",
}
_ARITHMETIC = (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod, exp.DPipe)
MAX_NESTING_DEPTH = 1


@dataclass(frozen=True)
class ScopeResult:
    in_scope: bool
    reasons: tuple[str, ...]  # keys of EXCLUSION_REASONS, empty when in scope
    tags: dict[str, Any] | None  # structure tags, None when the SQL does not parse
    has_distinct: bool = False


def _is_allowed_subquery(select: exp.Select) -> bool:
    """A nested SELECT is fine only as the query of a positive IN or an EXISTS."""
    parent = select.parent
    if isinstance(parent, exp.SetOperation):  # a UNION branch; set_operation covers it
        return True
    if isinstance(parent, exp.Subquery):  # sqlglot may wrap the SELECT in parentheses
        parent = parent.parent
    if isinstance(parent, exp.Exists):
        return True
    return isinstance(parent, exp.In) and parent.args.get("query") is not None


def _ast_reasons(tree: exp.Expression) -> set[str]:
    reasons: set[str] = set()

    for node in tree.find_all(exp.Not):
        if node.find(exp.Select):
            reasons.add("negated_subquery")

    for select in tree.find_all(exp.Select):
        if select is not tree and not _is_allowed_subquery(select):
            reasons.add("unsupported_subquery")
        for item in select.expressions:
            target = item.this if isinstance(item, exp.Alias) else item
            if not isinstance(target, (exp.Column, exp.Star)):
                reasons.add("computed_projection")

    for join in tree.find_all(exp.Join):
        if join.side:  # LEFT, RIGHT or FULL
            reasons.add("outer_join")

    if any(True for _ in tree.find_all(*_ARITHMETIC)):
        reasons.add("arithmetic")

    for func in tree.find_all(exp.Func):
        # AND / OR are Func subclasses in sqlglot; aggregates have their own reason
        if not isinstance(func, (exp.AggFunc, exp.Exists, exp.Connector)):
            reasons.add("function_call")

    if any(True for _ in tree.find_all(exp.Is)):
        reasons.add("null_test")

    return reasons


def check_scope(sql: str) -> ScopeResult:
    """Decide whether one gold query is inside the TRC v1 subset, and why not."""
    try:
        tree = parse_one(sql, read="sqlite")
        tags = tag_sql(sql)
    except (ParseError, TokenError, ValueError):
        return ScopeResult(in_scope=False, reasons=("unparseable",), tags=None)

    reasons = {reason for tag, reason in _TAG_REASONS.items() if tags[tag]}
    if tags["nesting_depth"] > MAX_NESTING_DEPTH:
        reasons.add("nesting_too_deep")
    reasons |= _ast_reasons(tree)

    has_distinct = any(select.args.get("distinct") is not None for select in tree.find_all(exp.Select))
    ordered = tuple(r for r in EXCLUSION_REASONS if r in reasons)
    return ScopeResult(in_scope=not ordered, reasons=ordered, tags=tags, has_distinct=has_distinct)


# --------------------------------------------------------------------------- the subset


def ids_digest(ids: Iterable[str]) -> str:
    """sha256 of the ids, one per line, in order: a short fingerprint of the subset."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _hardness(example: Example) -> str:
    """Spider hardness from the dataset's own parsed SQL; no database needed."""
    from text2sql.vendor.test_suite_sql_eval.evaluation import Evaluator

    try:
        return Evaluator().eval_hardness(example.spider_sql)
    except Exception:
        return "unknown"


@dataclass
class Subset:
    split: str
    examples: list[dict[str, Any]] = field(default_factory=list)  # in-scope, official order
    excluded: dict[str, list[str]] = field(default_factory=dict)  # id -> reasons
    split_size: int = 0

    @property
    def ids(self) -> list[str]:
        return [e["id"] for e in self.examples]

    def to_json(self, created: str, git_commit: str | None) -> dict[str, Any]:
        reason_counts = Counter(r for reasons in self.excluded.values() for r in reasons)
        structure_counts = Counter(c for e in self.examples for c in e["structure_categories"])
        return {
            "version": SUBSET_VERSION,
            "split": self.split,
            "created": created,
            "git_commit": git_commit,
            "rule": RULE_TEXT,
            "ids_sha256": ids_digest(self.ids),
            "counts": {
                "split_examples": self.split_size,
                "in_scope": len(self.examples),
                "excluded": len(self.excluded),
                # an excluded query can have several reasons, so these add up to more
                "exclusion_reasons": {r: reason_counts[r] for r in EXCLUSION_REASONS if reason_counts[r]},
                "by_hardness": dict(sorted(Counter(e["hardness"] for e in self.examples).items())),
                "by_structure": dict(structure_counts.most_common()),
                "with_distinct": sum(e["has_distinct"] for e in self.examples),
            },
            "ids": self.ids,
            "examples": self.examples,
            "excluded": self.excluded,
        }


def select_subset(examples: list[Example]) -> Subset:
    """Check every example's gold SQL; keep the in-scope ones in official order."""
    split = examples[0].split if examples else "dev"
    subset = Subset(split=split, split_size=len(examples))
    for example in examples:
        scope = check_scope(example.gold_sql)
        if not scope.in_scope:
            subset.excluded[example.id] = list(scope.reasons)
            continue
        subset.examples.append(
            {
                "id": example.id,
                "db_id": example.db_id,
                "question": example.question,
                "gold_sql": example.gold_sql,
                "hardness": _hardness(example),
                "structure_categories": get_categories(scope.tags),
                "join_count": scope.tags["join_count"],
                "nesting_depth": scope.tags["nesting_depth"],
                "has_distinct": scope.has_distinct,
            }
        )
    return subset


# --------------------------------------------------------------------------- the frozen file


class SubsetFileError(ValueError):
    pass


def load_subset(path, examples: list[Example] | None = None) -> dict[str, Any]:
    """Read a subset file. With `examples`, also check it still matches Spider.

    Raises SubsetFileError if the ids were edited by hand (digest mismatch) or an id's
    db_id / gold SQL no longer matches the split.
    """
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = data.get("ids")
    if not isinstance(ids, list) or not ids:
        raise SubsetFileError(f"{path}: no ids")
    if len(set(ids)) != len(ids):
        raise SubsetFileError(f"{path}: duplicate ids")
    if data.get("ids_sha256") != ids_digest(ids):
        raise SubsetFileError(f"{path}: ids_sha256 does not match the ids; the list was changed by hand")

    if examples is not None:
        by_id = {e.id: e for e in examples}
        recorded = {e["id"]: e for e in data.get("examples", [])}
        problems = []
        for example_id in ids:
            example = by_id.get(example_id)
            if example is None:
                problems.append(f"{example_id} is not in the {data.get('split')} split")
                continue
            entry = recorded.get(example_id)
            if entry and (entry.get("db_id") != example.db_id or entry.get("gold_sql") != example.gold_sql):
                problems.append(f"{example_id}: db_id or gold SQL differs from Spider")
        if problems:
            raise SubsetFileError(f"{path}: " + "; ".join(problems[:10]))
    return data
