"""Deterministic TRC v1 -> SQL (SQLite), for queries that passed G1-G3.

    sql = translate(query, resolved)

Mapping:
- top-level tuple variables -> FROM, aliased T1, T2, ... in binding order (Spider style)
- equalities between two of a scope's variables -> JOIN ... ON (each placed with the
  first variable it links to); a variable with no link is a plain JOIN (cross join)
- other top-level conjuncts -> WHERE, joined by AND (OR keeps its parentheses)
- EXISTS, exists_mode="join" (default): an EXISTS that is a top-level conjunct of a
  scope is unnested: its variables join the enclosing FROM and its conjuncts the
  enclosing WHERE. This is how Spider's gold writes "students who have a pet" (no
  in-scope dev gold uses a subquery), and the official EX strips DISTINCT, so a
  semi-join would lose gold's duplicate rows. An EXISTS under OR cannot be unnested
  and is translated as below.
- EXISTS, exists_mode="subquery" (or under OR): with an equality v.a = outer.b ->
  outer.b IN (SELECT v.a FROM ...); with no such equality -> EXISTS (SELECT * ...)
- projection -> SELECT [DISTINCT] T1.a, ...; a whole tuple variable -> * (or Tn.*)
"""

from __future__ import annotations

import re

from text2sql.trc.ast import (
    And,
    AttrRef,
    Between,
    Comparison,
    Formula,
    Literal,
    Membership,
    Or,
    Quantifier,
    Query,
    Term,
    VarRef,
    conjuncts,
)
from text2sql.trc.validator import Resolved, scope_vars

_PLAIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _ident(name: str) -> str:
    return name if _PLAIN.match(name) else f"`{name}`"


def _string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class _Translator:
    def __init__(self, res: Resolved, exists_mode: str = "join"):
        if exists_mode not in ("join", "subquery"):
            raise ValueError(f"exists_mode must be 'join' or 'subquery', not {exists_mode!r}")
        self.res = res
        self.exists_mode = exists_mode
        self.alias = {var: f"T{i}" for i, var in enumerate(res.order, start=1)}

    def term(self, t: Term) -> str:
        if isinstance(t, AttrRef):
            return f"{self.alias[t.var]}.{_ident(self.res.column(t).name)}"
        if isinstance(t, Literal):
            return t.text if t.kind == "number" else _string(str(t.value))
        if isinstance(t, VarRef):
            return f"{self.alias[t.var]}.*"
        raise TypeError(f"cannot translate {t!r}")  # validated queries never get here

    def formula(self, f: Formula, nested: bool = False) -> str:
        if isinstance(f, Comparison):
            return f"{self.term(f.left)} {f.op} {self.term(f.right)}"
        if isinstance(f, Between):
            return f"{self.term(f.term)} BETWEEN {self.term(f.low)} AND {self.term(f.high)}"
        if isinstance(f, And):
            inner = " AND ".join(self.formula(p, nested=True) for p in f.parts)
            return f"({inner})" if nested else inner
        if isinstance(f, Or):
            inner = " OR ".join(self.formula(p, nested=True) for p in f.parts)
            return f"({inner})" if nested else inner
        if isinstance(f, Quantifier):
            return self.exists(f)
        raise TypeError(f"cannot translate {f!r}")

    def from_clause(self, vars_: list[str], parts: list[Formula]) -> tuple[str, list[Formula]]:
        """FROM/JOIN for this scope's variables; returns the conjuncts left for WHERE."""
        in_scope = set(vars_)
        links, rest = [], []
        for p in parts:
            if isinstance(p, Membership):
                continue
            if (
                isinstance(p, Comparison)
                and p.op == "="
                and isinstance(p.left, AttrRef)
                and isinstance(p.right, AttrRef)
                and p.left.var != p.right.var
                and {p.left.var, p.right.var} <= in_scope
            ):
                links.append(p)
            else:
                rest.append(p)

        def unit(var: str) -> str:
            return f"{_ident(self.res.tables[var].name)} AS {self.alias[var]}"

        placed = [vars_[0]]
        sql = unit(vars_[0])
        remaining = vars_[1:]
        while remaining:
            # prefer the first remaining variable that links to something already placed
            nxt = next(
                (v for v in remaining if any({l.left.var, l.right.var} & {v} and {l.left.var, l.right.var} - {v} <= set(placed) for l in links)),
                remaining[0],
            )
            remaining.remove(nxt)
            on = [l for l in links if nxt in (l.left.var, l.right.var) and ({l.left.var, l.right.var} - {nxt}) <= set(placed)]
            for l in on:
                links.remove(l)
            placed.append(nxt)
            sql += f" JOIN {unit(nxt)}"
            if on:
                sql += " ON " + " AND ".join(self.formula(l) for l in on)
        return sql, rest + links

    def flatten(self, parts: list[Formula]) -> list[Formula]:
        if self.exists_mode != "join":
            return parts
        out: list[Formula] = []
        for p in parts:
            if isinstance(p, Quantifier) and p.kind == "exists":
                out.extend(self.flatten(conjuncts(p.body)))
            else:
                out.append(p)
        return out

    def block(self, select: str, body: Formula, distinct: bool = False) -> str:
        parts = self.flatten(conjuncts(body))
        vars_ = [p.var for p in parts if isinstance(p, Membership)]
        from_sql, where = self.from_clause(vars_, parts)
        sql = f"SELECT {'DISTINCT ' if distinct else ''}{select} FROM {from_sql}"
        if where:
            sql += " WHERE " + " AND ".join(self.formula(w, nested=len(where) > 1) for w in where)
        return sql

    def exists(self, q: Quantifier) -> str:
        inner = set(scope_vars(q.body))
        parts = conjuncts(q.body)
        for i, p in enumerate(parts):
            if not (isinstance(p, Comparison) and p.op == "=" and isinstance(p.left, AttrRef) and isinstance(p.right, AttrRef)):
                continue
            if p.left.var in inner and p.right.var not in inner:
                inner_ref, outer_ref = p.left, p.right
            elif p.right.var in inner and p.left.var not in inner:
                inner_ref, outer_ref = p.right, p.left
            else:
                continue
            rest = parts[:i] + parts[i + 1 :]
            sub = self.block(self.term(inner_ref), And(tuple(rest)))
            return f"{self.term(outer_ref)} IN ({sub})"
        return f"EXISTS ({self.block('*', q.body)})"

    def query(self, q: Query) -> str:
        top = self.res.top_vars
        targets = []
        for t in q.targets:
            if isinstance(t, VarRef):
                targets.append("*" if len(top) == 1 else self.term(t))
            else:
                targets.append(self.term(t))
        return self.block(", ".join(targets), q.body, distinct=q.distinct)


def translate(q: Query, res: Resolved, exists_mode: str = "join") -> str:
    return _Translator(res, exists_mode).query(q)
