"""Gates G2 (schema) and G3 (scope) for a parsed TRC query.

    resolved, failure = validate(query, schema)

`failure` is None when the query passes, else a GateFailure naming the first gate that
failed and every error that gate found (all of them, so one repair retry can fix
several at once). On success `resolved` maps each tuple variable to its relation.

Binding rule: the tuple variables of a scope (the whole query, or one EXISTS/FORALL
body) are the ones bound by membership atoms, like singer(s), among that scope's
top-level conjuncts. Names listed after EXISTS must be bound that way; a membership
atom inside OR or NOT is an error; every variable name may be bound only once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from text2sql.spider import Column, Schema, Table
from text2sql.trc.ast import (
    And,
    AttrRef,
    Between,
    Comparison,
    Formula,
    FuncCall,
    Literal,
    Membership,
    Not,
    Or,
    Quantifier,
    Query,
    Star,
    Term,
    VarRef,
    conjuncts,
)

MAX_EXISTS_DEPTH = 2


@dataclass
class GateFailure:
    gate: str  # "G1", "G2" or "G3"
    category: str  # "parse", "schema", "scope" or "nesting"
    errors: list[str]

    def message(self) -> str:
        return f"{self.gate} {self.category} check failed: " + "; ".join(self.errors)


@dataclass
class Resolved:
    """What the translator needs: each variable's relation, in binding order."""

    schema: Schema
    tables: dict[str, Table] = field(default_factory=dict)  # var -> relation
    order: list[str] = field(default_factory=list)  # binding order, top-level first
    top_vars: list[str] = field(default_factory=list)

    def column(self, ref: AttrRef) -> Column:
        return _find_column(self.tables[ref.var], ref.attr)  # type: ignore[return-value]


def _find_table(schema: Schema, name: str) -> Table | None:
    lowered = name.lower()
    return next((t for t in schema.tables if t.name.lower() == lowered), None)


def _find_column(table: Table, name: str) -> Column | None:
    lowered = name.lower()
    return next((c for c in table.columns if c.name.lower() == lowered), None)


def scope_vars(formula: Formula) -> list[str]:
    """Variables bound by top-level membership atoms of a scope body, in order."""
    out: list[str] = []
    for part in conjuncts(formula):
        if isinstance(part, Membership) and part.var not in out:
            out.append(part.var)
    return out


# --------------------------------------------------------------------------- G2


class _SchemaCheck:
    def __init__(self, schema: Schema):
        self.schema = schema
        self.res = Resolved(schema=schema)
        self.errors: list[str] = []
        self._fk_pairs = set()
        for fk in schema.foreign_keys:
            a = (fk.table.lower(), fk.column.lower())
            b = (fk.ref_table.lower(), fk.ref_column.lower())
            self._fk_pairs |= {(a, b), (b, a)}

    def err(self, message: str) -> None:
        if message not in self.errors:
            self.errors.append(message)

    def relations_hint(self) -> str:
        return ", ".join(t.name for t in self.schema.tables)

    # -- scopes
    def bind_scope(self, body: Formula, declared: tuple[str, ...], visible: set[str]) -> set[str]:
        """Bind this scope's variables; returns the variables visible inside it."""
        bound_here: list[str] = []
        for part in conjuncts(body):
            if not isinstance(part, Membership):
                continue
            if part.var in self.res.tables or part.var in bound_here:
                self.err(
                    f"tuple variable {part.var!r} is bound more than once; give each relation "
                    f"its own variable name"
                )
                continue
            table = _find_table(self.schema, part.relation)
            if table is None:
                self.err(f"unknown relation {part.relation!r}; relations are: {self.relations_hint()}")
                continue
            self.res.tables[part.var] = table
            self.res.order.append(part.var)
            bound_here.append(part.var)
        for name in declared:
            if name not in bound_here and name not in self.res.tables:
                self.err(
                    f"tuple variable {name!r} is quantified but never given a relation; add a "
                    f"conjunct like relation({name}) inside the quantifier body"
                )
        inner = visible | set(bound_here)
        for part in conjuncts(body):
            if not isinstance(part, Membership):
                self.formula(part, inner, top=True)
        return inner

    def formula(self, f: Formula, visible: set[str], top: bool = False) -> None:
        if isinstance(f, Membership):
            if not top:
                self.err(
                    f"relation atom {f.relation}({f.var}) cannot appear inside OR or NOT; bind "
                    f"{f.var!r} with a top-level conjunct or inside EXISTS"
                )
        elif isinstance(f, Comparison):
            self.comparison(f, visible)
        elif isinstance(f, Between):
            self.comparison(Comparison(f.term, ">=", f.low), visible)
            self.comparison(Comparison(f.term, "<=", f.high), visible)
        elif isinstance(f, (And, Or)):
            # top-level ANDs were already flattened by conjuncts(); anything here is nested
            for part in f.parts:
                self.formula(part, visible)
        elif isinstance(f, Not):
            self.formula(f.body, visible)
        elif isinstance(f, Quantifier):
            self.bind_scope(f.body, f.vars, visible)
        else:  # pragma: no cover
            raise TypeError(f)

    # -- terms
    def term(self, t: Term, visible: set[str]) -> Column | None:
        if isinstance(t, AttrRef):
            if t.var not in visible:
                if t.var in self.res.tables:
                    self.err(f"tuple variable {t.var!r} is used outside the EXISTS that binds it")
                else:
                    self.err(
                        f"tuple variable {t.var!r} is not bound; add a conjunct like relation({t.var})"
                    )
                return None
            table = self.res.tables[t.var]
            column = _find_column(table, t.attr)
            if column is None:
                attrs = ", ".join(c.name for c in table.columns)
                self.err(f"relation {table.name!r} (variable {t.var}) has no attribute {t.attr!r}; its attributes are: {attrs}")
            return column
        if isinstance(t, VarRef):
            if t.var not in visible:
                self.err(f"tuple variable {t.var!r} is not bound at the top level of the query")
            return None
        if isinstance(t, FuncCall):
            for arg in t.args:
                self.term(arg, visible)
        return None

    def comparison(self, c: Comparison, visible: set[str]) -> None:
        left, right = self.term(c.left, visible), self.term(c.right, visible)
        if isinstance(c.left, (VarRef, Star)) or isinstance(c.right, (VarRef, Star)):
            self.err("comparisons must be between attributes (var.attribute) or constants")
            return
        if c.op == "LIKE":
            if not (isinstance(c.right, Literal) and c.right.kind == "string"):
                self.err("LIKE needs a string pattern on its right, e.g. s.name LIKE '%Smith%'")
            return
        self._types(c, left, right)

    def _types(self, c: Comparison, left: Column | None, right: Column | None) -> None:
        def shown(t: Term) -> str:
            return f"{t.var}.{t.attr}" if isinstance(t, AttrRef) else getattr(t, "text", "?")

        for col, other_term, own_term in ((left, c.right, c.left), (right, c.left, c.right)):
            if col is None or col.type != "number" or not isinstance(other_term, Literal):
                continue
            if other_term.kind == "string" and not _looks_numeric(str(other_term.value)):
                self.err(f"{shown(own_term)} is a number but is compared with the string {other_term.text}")
        if left is not None and right is not None and {left.type, right.type} == {"number", "text"}:
            a = (self.res.tables[c.left.var].name.lower(), left.name.lower())  # type: ignore[union-attr]
            b = (self.res.tables[c.right.var].name.lower(), right.name.lower())  # type: ignore[union-attr]
            if (a, b) not in self._fk_pairs:
                self.err(
                    f"{shown(c.left)} ({left.type}) and {shown(c.right)} ({right.type}) have different "
                    f"types and are not linked by a foreign key"
                )

    # -- whole query
    def run(self, q: Query) -> None:
        top = self.bind_scope(q.body, (), set())
        self.res.top_vars = scope_vars(q.body)
        if not self.res.top_vars and not self.errors:
            self.err("the query binds no tuple variable at the top level; start with e.g. singer(s)")
        for t in q.targets:
            if isinstance(t, (AttrRef, VarRef)) and t.var in self.res.tables and t.var not in self.res.top_vars:
                self.err(f"projected variable {t.var!r} must be bound at the top level, not inside EXISTS")
            elif isinstance(t, Literal):
                self.err("projection targets must be var.attribute (or a whole tuple variable)")
            else:
                self.term(t, top)


def _looks_numeric(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- G3


def _scope_errors(q: Query) -> tuple[list[str], list[str]]:
    """(scope errors, nesting errors)."""
    scope: list[str] = []
    depth_seen = [0]

    def add(msg: str) -> None:
        if msg not in scope:
            scope.append(msg)

    def term(t: Term) -> None:
        if isinstance(t, FuncCall):
            add(
                f"function {t.name}(...) is not supported: TRC v1 has no aggregation, "
                f"GROUP BY, ORDER BY or LIMIT"
            )

    def walk(f: Formula, depth: int) -> None:
        if isinstance(f, Comparison):
            term(f.left)
            term(f.right)
        elif isinstance(f, Between):
            for t in (f.term, f.low, f.high):
                term(t)
        elif isinstance(f, (And, Or)):
            for p in f.parts:
                walk(p, depth)
        elif isinstance(f, Not):
            add("negation (NOT / ¬, including NOT EXISTS and NOT LIKE) is not supported in TRC v1")
            walk(f.body, depth)
        elif isinstance(f, Quantifier):
            if f.kind == "forall":
                add("universal quantification (FORALL / ∀) is not supported in TRC v1")
            depth_seen[0] = max(depth_seen[0], depth + 1)
            walk(f.body, depth + 1)

    for t in q.targets:
        term(t)
    walk(q.body, 0)
    nesting = []
    if depth_seen[0] > MAX_EXISTS_DEPTH:
        nesting.append(f"EXISTS is nested {depth_seen[0]} levels deep; TRC v1 allows at most {MAX_EXISTS_DEPTH}")
    return scope, nesting


def validate(q: Query, schema: Schema) -> tuple[Resolved | None, GateFailure | None]:
    check = _SchemaCheck(schema)
    check.run(q)
    if check.errors:
        return None, GateFailure("G2", "schema", check.errors)
    scope, nesting = _scope_errors(q)
    if scope:
        return None, GateFailure("G3", "scope", scope + nesting)
    if nesting:
        return None, GateFailure("G3", "nesting", nesting)
    return check.res, None
