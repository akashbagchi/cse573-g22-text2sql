"""RQ1: how the systems fail, by failure category and by gold SQL structure.

    from text2sql.rq1_analysis import categorize, analyze_runs
    categorize(per_example_row)                # -> ["join", "schema_linking"], primary "join"
    result = analyze_runs({"heuristic": rows, "bilstm": rows, ...}, tags_by_id)

The command-line entry point is scripts/rq1_analysis.py. It reads each run's
eval/per_example.jsonl (written by scripts/evaluate.py) and writes reports/rq1/.

Failure categories (proposal, section IV.D), assigned to every prediction with EX = 0:

    syntax_execution      no SQL, syntax error, execution error or timeout
    schema_hallucination  a table, or a column that exists nowhere in the database
    schema_linking        real tables / columns, but not the ones gold uses: a wrong table at
                          the same join count, a wrong or missing column (anywhere, or in the
                          SELECT list), or a real column attached to a
                          table that does not have it ("no such column: T2.year" when `year`
                          is in another table)
    join                  a different number of JOINs, or joins on other key columns
    nested_query          a different nesting depth or set operation
    aggregation_grouping  different aggregates, GROUP BY or HAVING, or grouping by other columns
    condition             same tables and columns, different WHERE / HAVING values or operators
    other_structure       ORDER BY (key or direction), LIMIT (presence or value) or DISTINCT differs
    unexplained           none of the above found: the query needs reading

The first seven are the proposal's taxonomy; the last two keep the table honest about
what the rules could not explain. Structural labels come from the shared failure labeler
(text2sql/failure_labeler.py). Schema linking, condition, join keys, GROUP BY keys,
DISTINCT, ORDER BY direction and LIMIT values are detected here by comparing the
predicted query's tables, columns, literals and operators with gold.

A failure can have several categories. `primary` picks one, for tables that must
add up to 100%, in PRIMARY_ORDER: errors first, then structural causes (a missing JOIN also
changes the tables used, so structure outranks schema linking), then content.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from text2sql.failure_labeler import label_failure
from text2sql.structure_metrics import STRUCTURE_CATEGORIES, STRUCTURE_DISPLAY_NAMES, get_categories

CATEGORIES = (
    "syntax_execution",
    "schema_hallucination",
    "schema_linking",
    "join",
    "nested_query",
    "aggregation_grouping",
    "condition",
    "other_structure",
    "unexplained",
)
CATEGORY_DISPLAY_NAMES = {
    "syntax_execution": "Syntax / execution",
    "schema_hallucination": "Schema hallucination",
    "schema_linking": "Schema linking",
    "join": "Join",
    "nested_query": "Nested / set op",
    "aggregation_grouping": "Aggregation / grouping",
    "condition": "Condition",
    "other_structure": "ORDER BY / LIMIT / DISTINCT",
    "unexplained": "Unexplained",
}
PRIMARY_ORDER = (
    "syntax_execution",
    "schema_hallucination",
    "nested_query",
    "join",
    "aggregation_grouping",
    "schema_linking",
    "condition",
    "other_structure",
    "unexplained",
)
STRUCTURES = ("simple", *STRUCTURE_CATEGORIES)
_STRUCTURAL = {"join", "nested_query", "aggregation_grouping"}

# Shared labeler label -> category.
_LABEL_CATEGORY = {
    "no_sql": "syntax_execution",
    "syntax_error": "syntax_execution",
    "execution_error": "syntax_execution",
    "execution_timeout": "syntax_execution",
    "hallucinated_table": "schema_hallucination",
    "hallucinated_column": "schema_hallucination",
    "join_mismatch": "join",
    "nesting_mismatch": "nested_query",
    "set_operation_mismatch": "nested_query",
    "aggregation_mismatch": "aggregation_grouping",
    "group_by_mismatch": "aggregation_grouping",
    "having_mismatch": "aggregation_grouping",
    "order_by_mismatch": "other_structure",
    "limit_mismatch": "other_structure",
}


# --------------------------------------------------------------------------- SQL comparison


def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except (ParseError, TokenError, ValueError):
        return None


def _tables(tree: exp.Expression) -> set[str]:
    return {t.name.lower() for t in tree.find_all(exp.Table)}


def _columns(tree: exp.Expression) -> set[str]:
    """Column names used anywhere, without table qualifiers. Spider's "double-quoted"
    strings parse as columns, so unqualified quoted identifiers are skipped."""
    names = set()
    for col in tree.find_all(exp.Column):
        if not col.table and col.this.args.get("quoted"):
            continue
        names.add(col.name.lower())
    return names


def _projection(tree: exp.Expression) -> Counter:
    """Columns named in the outer SELECT list (`*` for a star), ignoring order and qualifiers."""
    select = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    names: Counter = Counter()
    if select is None:
        return names
    for item in select.expressions:
        cols = [c.name.lower() for c in item.find_all(exp.Column)]
        names.update(cols or (["*"] if item.find(exp.Star) else [item.sql().lower()]))
    return names


def _literal_text(node: exp.Expression) -> str:
    """A value as written. Case is kept: SQLite compares strings case-sensitively."""
    if isinstance(node, exp.Column) and not node.table and node.this.args.get("quoted"):
        return node.name  # a "double-quoted" string
    return node.this if isinstance(node, exp.Literal) else node.sql()


def _join_keys(tree: exp.Expression) -> Counter:
    """Column pairs linked by equalities in JOIN ... ON, ignoring table aliases and side."""
    pairs: Counter = Counter()
    for join in tree.find_all(exp.Join):
        on = join.args.get("on")
        if on is None:
            continue
        for eq in on.find_all(exp.EQ):
            if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                pairs[frozenset((eq.left.name.lower(), eq.right.name.lower()))] += 1
    return pairs


def _limits(tree: exp.Expression) -> list[str]:
    return [l.expression.sql() if l.expression is not None else l.sql() for l in tree.find_all(exp.Limit)]


def _group_keys(tree: exp.Expression) -> Counter:
    return Counter(c.name.lower() for g in tree.find_all(exp.Group) for c in g.find_all(exp.Column))


def _conditions(tree: exp.Expression) -> tuple[Counter, Counter]:
    """Literal values and comparison operators in WHERE and HAVING clauses."""
    literals: Counter = Counter()
    operators: Counter = Counter()
    for clause in [*tree.find_all(exp.Where), *tree.find_all(exp.Having)]:
        for node in clause.find_all(exp.Literal):
            literals[_literal_text(node)] += 1
        for node in clause.find_all(exp.Column):
            if not node.table and node.this.args.get("quoted"):
                literals[_literal_text(node)] += 1
        for node in clause.find_all(exp.Predicate, exp.Not, exp.Connector):
            if isinstance(node, (exp.Binary, exp.Not, exp.In, exp.Between, exp.Like)):
                operators[type(node).__name__] += 1  # includes AND / OR, which are Binary
    return literals, operators


def _order_directions(tree: exp.Expression) -> list[tuple[tuple[str, ...], bool]]:
    """Each ORDER BY key: the columns it sorts on and whether it is descending."""
    return [
        (tuple(sorted(c.name.lower() for c in o.find_all(exp.Column))), bool(o.args.get("desc")))
        for o in tree.find_all(exp.Ordered)
    ]


def _distinct(tree: exp.Expression) -> bool:
    return tree.args.get("distinct") is not None if isinstance(tree, exp.Select) else False


def compare_content(gold_sql: str, pred_sql: str, structural: bool = False) -> list[str]:
    """Categories the shared labeler does not detect: schema linking, condition, DISTINCT / order.

    `structural` says a JOIN / nesting / aggregation difference was already found. Then a
    different table set is its consequence, so schema linking needs a different table set
    with the same number of tables (a wrong table, not a missing one).
    """
    gold, pred = _parse(gold_sql), _parse(pred_sql)
    if gold is None or pred is None:
        return []
    found = []
    gold_tables, pred_tables = _tables(gold), _tables(pred)
    wrong_table = gold_tables != pred_tables and (not structural or len(gold_tables) == len(pred_tables))
    wrong_column = not structural and (_columns(gold) != _columns(pred) or _projection(gold) != _projection(pred))
    if wrong_table or wrong_column:
        found.append("schema_linking")
    if not structural and _join_keys(gold) != _join_keys(pred):
        found.append("join")  # same number of joins, linked on other columns
    if not structural and _group_keys(gold) != _group_keys(pred):
        found.append("aggregation_grouping")  # both group, but by different columns
    elif not structural and _conditions(gold) != _conditions(pred):
        found.append("condition")
    if (_distinct(gold) != _distinct(pred) or _order_directions(gold) != _order_directions(pred)
            or _limits(gold) != _limits(pred)):
        found.append("other_structure")
    return found


# --------------------------------------------------------------------------- categorizing


def _missing_column(error: str | None) -> str | None:
    match = re.search(r"no such column: ([^\s]+)", error or "")
    return match.group(1).split(".")[-1].strip('"`[]').lower() if match else None


def categorize(row: dict[str, Any], db_columns: set[str] | None = None) -> dict[str, Any]:
    """Failure labels and categories for one per_example row (EX = 0), plus the primary one.

    `db_columns` is every column name (lowercase) in the row's database. With it, a "no
    such column" error on a column that exists in another table is schema linking, not
    hallucination.
    """
    labels = label_failure(
        gold_sql=row["gold_sql"],
        pred_sql=row.get("pred_sql"),
        ex=row["ex"],
        exec_status=row.get("exec_status") or "ok",
        exec_error=row.get("exec_error"),
    )
    cats = {_LABEL_CATEGORY[l] for l in labels if l in _LABEL_CATEGORY}
    if "hallucinated_column" in labels and db_columns is not None and "hallucinated_table" not in labels:
        if _missing_column(row.get("exec_error")) in db_columns:
            cats.discard("schema_hallucination")  # a real column on the wrong table
            cats.add("schema_linking")
    if cats & {"schema_hallucination", "schema_linking"} and "syntax_error" not in labels:
        cats.discard("syntax_execution")  # "no such column" is the cause, the error its symptom
    if row.get("pred_sql") and row.get("exec_status") == "ok":
        cats.update(compare_content(row["gold_sql"], row["pred_sql"], structural=bool(cats & _STRUCTURAL)))
    if not cats:
        cats.add("unexplained")
    ordered = [c for c in CATEGORIES if c in cats]
    primary = next(c for c in PRIMARY_ORDER if c in cats)
    return {"labels": labels, "categories": ordered, "primary": primary}


def error_kind(row: dict[str, Any]) -> str:
    """A short name for why a query did not run: 'ambiguous column name', 'no SQL', ..."""
    if not row.get("pred_sql"):
        return "no SQL"
    if row.get("exec_status") == "timeout":
        return "timeout"
    error = (row.get("exec_error") or "").replace("OperationalError: ", "")
    if error.startswith("near "):
        return "syntax error"
    return error.split(":")[0].strip() or "unknown"


def analyze_runs(
    runs: dict[str, list[dict[str, Any]]],
    tags_by_id: dict[str, dict[str, Any] | None],
    columns_by_db: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Per system: EX by structure, failure category counts, category x structure tables."""
    out: dict[str, Any] = {}
    for system, rows in runs.items():
        n = len(rows)
        failures = []
        ex_by_structure = {s: [0, 0] for s in STRUCTURES}  # [correct, total]
        for row in rows:
            structures = get_categories(tags_by_id[row["id"]]) if tags_by_id.get(row["id"]) else []
            for s in structures:
                ex_by_structure[s][1] += 1
                ex_by_structure[s][0] += row["ex"]
            if row["ex"] == 1:
                continue
            db_columns = columns_by_db.get(row["db_id"]) if columns_by_db else None
            failures.append({**row, **categorize(row, db_columns), "structures": structures})

        any_counts = Counter(c for f in failures for c in f["categories"])
        error_kinds = Counter(
            error_kind(f) for f in failures if f["primary"] == "syntax_execution"
        )
        primary_counts = Counter(f["primary"] for f in failures)
        # cell = share of the failed queries with that gold structure that show the category
        by_structure: dict[str, dict[str, Any]] = {}
        for s in STRUCTURES:
            group = [f for f in failures if s in f["structures"]]
            by_structure[s] = {
                "failed": len(group),
                "any": {c: sum(c in f["categories"] for f in group) for c in CATEGORIES},
                "primary": {c: sum(f["primary"] == c for f in group) for c in CATEGORIES},
            }
        out[system] = {
            "evaluated": n,
            "failed": len(failures),
            "ex": sum(r["ex"] for r in rows) / n if n else None,
            "ex_by_structure": {
                s: {"count": t, "ex": c / t if t else None} for s, (c, t) in ex_by_structure.items()
            },
            "category_any": {c: any_counts.get(c, 0) for c in CATEGORIES},
            "category_primary": {c: primary_counts.get(c, 0) for c in CATEGORIES},
            "by_structure": by_structure,
            "syntax_execution_kinds": dict(error_kinds.most_common()),
            "failures": failures,
        }
    return out


def sample_for_review(analysis: dict[str, Any], per_cell: int = 2, seed: int = 573) -> list[dict[str, Any]]:
    """A few failures per (system, primary category), for checking the labels by hand."""
    sample = []
    for system, result in analysis.items():
        rng = random.Random(f"{seed}-{system}")  # per system: adding a run leaves the others' samples alone
        for category in PRIMARY_ORDER:
            pool = [f for f in result["failures"] if f["primary"] == category]
            for f in rng.sample(pool, min(per_cell, len(pool))):
                sample.append({
                    "system": system, "id": f["id"], "db_id": f["db_id"], "question": f["question"],
                    "gold_sql": f["gold_sql"], "pred_sql": f["pred_sql"], "exec_error": f.get("exec_error"),
                    "primary": f["primary"], "categories": f["categories"], "labels": f["labels"],
                    "structures": f["structures"],
                })
    return sample


# --------------------------------------------------------------------------- tables


def _pct(part: int, whole: int) -> str:
    return "–" if not whole else f"{100 * part / whole:.1f}"


def _rate(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


def format_tables(analysis: dict[str, Any]) -> str:
    systems = list(analysis)
    lines = ["# RQ1: failure categories × SQL structure", ""]

    lines += ["## Execution accuracy by gold SQL structure (%)", "",
              "| Structure | Count | " + " | ".join(systems) + " |",
              "|---|--:|" + "--:|" * len(systems)]
    first = analysis[systems[0]]["ex_by_structure"]
    for s in STRUCTURES:
        if not first[s]["count"]:
            continue
        cells = [_rate(analysis[x]["ex_by_structure"][s]["ex"]) for x in systems]
        lines.append(f"| {STRUCTURE_DISPLAY_NAMES[s]} | {first[s]['count']} | " + " | ".join(cells) + " |")
    lines.append(f"| **All** | {analysis[systems[0]]['evaluated']} | "
                 + " | ".join(_rate(analysis[x]["ex"]) for x in systems) + " |")

    lines += ["", "## Failure categories: share of failed queries (%)", "",
              "Primary = one category per failure (columns add up to 100). Any = the category appears at all "
              "(a failure can have several).", "",
              "| Category | " + " | ".join(f"{x} primary | {x} any" for x in systems) + " |",
              "|---|" + "--:|--:|" * len(systems)]
    for c in PRIMARY_ORDER:
        cells = []
        for x in systems:
            r = analysis[x]
            cells += [_pct(r["category_primary"][c], r["failed"]), _pct(r["category_any"][c], r["failed"])]
        lines.append(f"| {CATEGORY_DISPLAY_NAMES[c]} | " + " | ".join(cells) + " |")
    lines.append("| **Failed queries** | " + " | ".join(f"{analysis[x]['failed']} | " for x in systems).rstrip(" |")
                 + " |")

    lines += ["", "## Why queries did not run (primary = syntax / execution)", "",
              "| System | Kind | Count |", "|---|---|--:|"]
    for x in systems:
        for kind, n in analysis[x]["syntax_execution_kinds"].items():
            lines.append(f"| {x} | {kind} | {n} |")

    for x in systems:
        r = analysis[x]
        lines += ["", f"## {x}: failure category × gold SQL structure", "",
                  f"{r['failed']} failed of {r['evaluated']}. Each cell is the share (%) of the failed queries with "
                  "that gold structure that show the category (any; a failure can have several).", "",
                  "| Structure | Failed | " + " | ".join(CATEGORY_DISPLAY_NAMES[c] for c in CATEGORIES) + " |",
                  "|---|--:|" + "--:|" * len(CATEGORIES)]
        for s in STRUCTURES:
            cell = r["by_structure"][s]
            if not cell["failed"]:
                continue
            lines.append(f"| {STRUCTURE_DISPLAY_NAMES[s]} | {cell['failed']} | "
                         + " | ".join(_pct(cell["any"][c], cell["failed"]) for c in CATEGORIES) + " |")
    return "\n".join(lines) + "\n"
