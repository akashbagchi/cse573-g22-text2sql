"""Draft gold TRC from gold SQL for in-scope queries, and check it round-trips.

    python scripts/draft_gold_trc.py                      # all of dev
    python scripts/draft_gold_trc.py --ids subset_ids.txt # only these ids
    -> reports/trc_gold_draft/gold_trc_draft.jsonl, summary.json

Each in-scope gold query (SELECT [DISTINCT] cols FROM t JOIN ... ON a = b WHERE
selections with AND/OR/LIKE/BETWEEN, no aggregation, ORDER BY, LIMIT, set operations,
subqueries or NOT) is rewritten mechanically as TRC, compiled with text2sql.trc
(G1-G3 + translator) and scored against gold with the official EM/EX.

This is a DRAFT for the hand-checked gold TRC set: a person should read each line
(and may rewrite joins that only test existence as EXISTS). Lines with ex=1 are known
to round-trip; reason says why a query was skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sqlglot import exp, parse_one

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from text2sql.evaluation import SpiderEvaluator  # noqa: E402
from text2sql.spider import Schema, load_examples, load_schemas  # noqa: E402
from text2sql.trc import compile_trc  # noqa: E402


class OutOfScope(Exception):
    pass


_CMP = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<="}
_BANNED = (exp.AggFunc, exp.Group, exp.Having, exp.Order, exp.Limit, exp.Union, exp.Intersect,
           exp.Except, exp.Not, exp.Subquery, exp.Exists, exp.In)


def _var_name(table: str, taken: set[str]) -> str:
    parts = [p for p in re.split(r"[_\W]+", table.lower()) if p]
    base = "".join(p[0] for p in parts) or "t"
    if not base[0].isalpha():
        base = "t" + base
    name, i = base, 2
    while name in taken or name.upper() in {"AND", "OR", "NOT", "IN", "LIKE", "EXISTS", "FORALL", "BETWEEN", "DISTINCT"}:
        name, i = f"{base}{i}", i + 1
    taken.add(name)
    return name


def _ident(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else f"`{name}`"


def sql_to_trc(sql: str, schema: Schema) -> str:
    tree = parse_one(sql.strip().rstrip(";"), read="sqlite")
    if not isinstance(tree, exp.Select):
        raise OutOfScope("not a plain SELECT")
    for kind in _BANNED:
        if tree.find(kind) is not None:
            raise OutOfScope(f"has {kind.__name__}")

    tables = {t.name.lower(): t for t in schema.tables}
    taken: set[str] = set()
    alias_var: dict[str, str] = {}
    var_table: dict[str, str] = {}
    frm = tree.args.get("from") or tree.args.get("from_")  # renamed in newer sqlglot
    sources = [frm.this] + [j.this for j in tree.args.get("joins") or []]
    for src in sources:
        if not isinstance(src, exp.Table) or src.name.lower() not in tables:
            raise OutOfScope("FROM is not a list of known tables")
        table = tables[src.name.lower()]
        var = _var_name(table.name, taken)
        var_table[var] = table.name
        alias_var[(src.alias or src.name).lower()] = var
        alias_var.setdefault(src.name.lower(), var)

    def column(col: exp.Column) -> str:
        name = col.name
        if col.table:
            var = alias_var.get(col.table.lower())
            if var is None:
                raise OutOfScope(f"unknown alias {col.table}")
            return f"{var}.{_ident(name)}"
        owners = [v for v, t in var_table.items() if any(c.name.lower() == name.lower() for c in tables[t.lower()].columns)]
        if len(owners) != 1:
            raise OutOfScope(f"cannot resolve unqualified column {name}")
        return f"{owners[0]}.{_ident(name)}"

    def term(node: exp.Expression) -> str:
        if isinstance(node, exp.Column):
            if not node.table and node.this.args.get("quoted"):  # Spider's "double-quoted" strings
                return "'" + node.name.replace("'", "''") + "'"
            return column(node)
        if isinstance(node, exp.Literal):
            return "'" + node.this.replace("'", "''") + "'" if node.is_string else node.this
        if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
            return "-" + node.this.this
        raise OutOfScope(f"unsupported term {type(node).__name__}")

    def cond(node: exp.Expression, parent: str | None = None) -> str:
        if isinstance(node, exp.Paren):
            return cond(node.this, parent)
        if isinstance(node, (exp.And, exp.Or)):
            op = "AND" if isinstance(node, exp.And) else "OR"
            text = f"{cond(node.left, op)} {op} {cond(node.right, op)}"
            return f"({text})" if parent and parent != op else text
        if type(node) in _CMP:
            return f"{term(node.left)} {_CMP[type(node)]} {term(node.right)}"
        if isinstance(node, exp.Like):
            return f"{term(node.this)} LIKE {term(node.expression)}"
        if isinstance(node, exp.Between):
            return f"{term(node.this)} BETWEEN {term(node.args['low'])} AND {term(node.args['high'])}"
        raise OutOfScope(f"unsupported condition {type(node).__name__}")

    targets = []
    for e in tree.expressions:
        if isinstance(e, exp.Star):
            if len(var_table) != 1:
                raise OutOfScope("SELECT * over a join")
            targets.append(next(iter(var_table)))
        elif isinstance(e, exp.Column):
            targets.append(column(e))
        else:
            raise OutOfScope(f"unsupported projection {type(e).__name__}")

    parts = [f"{t}({v})" for v, t in var_table.items()]
    for j in tree.args.get("joins") or []:
        on = j.args.get("on")
        if on is not None:
            parts.append(cond(on, "AND"))
    where = tree.args.get("where")
    if where is not None:
        parts.append(cond(where.this, "AND"))
    distinct = "DISTINCT " if tree.args.get("distinct") else ""
    return "{ " + distinct + ", ".join(targets) + " | " + " AND ".join(parts) + " }"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ids", help="file with one example id per line (default: every example)")
    ap.add_argument("--out", default="reports/trc_gold_draft")
    args = ap.parse_args()

    examples = load_examples(args.split)
    if args.ids:
        wanted = {line.strip() for line in Path(args.ids).read_text().splitlines() if line.strip()}
        examples = [e for e in examples if e.id in wanted]
    schemas = load_schemas()
    evaluator = SpiderEvaluator()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    lines = []
    for e in examples:
        rec = {"id": e.id, "db_id": e.db_id, "question": e.question, "gold_sql": e.gold_sql}
        try:
            trc = sql_to_trc(e.gold_sql, schemas[e.db_id])
        except OutOfScope as exc:
            counts["out_of_scope"] += 1
            if args.ids:  # only worth listing when the caller asked for these ids
                lines.append({**rec, "trc": None, "reason": f"converter: {exc}"})
            continue
        except Exception as exc:  # sqlglot parse failure etc.
            counts["converter_error"] += 1
            lines.append({**rec, "trc": None, "reason": f"converter error: {type(exc).__name__}: {exc}"})
            continue
        result = compile_trc(trc, schemas[e.db_id], extract=False)
        if not result.ok:
            counts[f"gate_{result.gate}"] += 1
            lines.append({**rec, "trc": trc, "sql": None, "reason": result.error_message()})
            continue
        em, _ = evaluator.exact_match(e, result.sql)
        ex = evaluator.execution_match(e, result.sql)
        counts["converted"] += 1
        counts["ex"] += ex
        counts["em"] += em
        lines.append({**rec, "trc": trc, "sql": result.sql, "em": em, "ex": ex, "reason": None})

    with (out / "gold_trc_draft.jsonl").open("w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    summary = dict(counts, examples=len(examples))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
