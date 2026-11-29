"""Syntax tree for TRC v1. See docs/trc_spec.md for the language.

The parser accepts a little more than v1 allows (NOT, FORALL, function calls such as
count(...)) so that gate G3 can reject those with a scope error instead of G1 calling
them a parse error. Everything is immutable so trees can be shared and compared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


# ----------------------------------------------------------------------------- terms


@dataclass(frozen=True)
class AttrRef:
    """`s.name`: attribute `name` of tuple variable `s`."""

    var: str
    attr: str


@dataclass(frozen=True)
class VarRef:
    """`s` or `s.*` used as a projection target: the whole tuple."""

    var: str


@dataclass(frozen=True)
class Literal:
    value: Union[int, float, str]
    kind: str  # "number" or "string"
    text: str  # the number as written, so 2.50 stays 2.50


@dataclass(frozen=True)
class Star:
    """`*` inside a function call, as in count(*). Only there so G3 can reject it."""


@dataclass(frozen=True)
class FuncCall:
    """`count(s.id)`, `max(s.age)`, ... Parsed so G3 can say "aggregation unsupported"."""

    name: str
    args: tuple["Term", ...]


Term = Union[AttrRef, VarRef, Literal, Star, FuncCall]


# -------------------------------------------------------------------------- formulas


@dataclass(frozen=True)
class Membership:
    """`singer(s)`: tuple variable `s` ranges over relation `singer`."""

    relation: str
    var: str


@dataclass(frozen=True)
class Comparison:
    left: Term
    op: str  # one of COMPARISON_OPS
    right: Term


@dataclass(frozen=True)
class Between:
    """`s.capacity BETWEEN 5000 AND 10000` (inclusive), kept whole so EM matches Spider."""

    term: Term
    low: Term
    high: Term


@dataclass(frozen=True)
class And:
    parts: tuple["Formula", ...]


@dataclass(frozen=True)
class Or:
    parts: tuple["Formula", ...]


@dataclass(frozen=True)
class Not:
    body: "Formula"


@dataclass(frozen=True)
class Quantifier:
    """`EXISTS c (concert(c) AND ...)`. `EXISTS c IN concert (...)` is desugared to the
    same shape: the membership becomes the first conjunct of the body."""

    kind: str  # "exists" or "forall"
    vars: tuple[str, ...]
    body: "Formula"


Formula = Union[Membership, Comparison, Between, And, Or, Not, Quantifier]

COMPARISON_OPS = ("=", "!=", "<", "<=", ">", ">=", "LIKE")


@dataclass(frozen=True)
class Query:
    """`{ DISTINCT? targets | body }`."""

    distinct: bool
    targets: tuple[Term, ...]
    body: Formula


# --------------------------------------------------------------------------- helpers


def conjuncts(formula: Formula) -> list[Formula]:
    """The top-level conjuncts of a formula, with nested ANDs flattened."""
    if isinstance(formula, And):
        out: list[Formula] = []
        for part in formula.parts:
            out.extend(conjuncts(part))
        return out
    return [formula]


def term_vars(term: Term) -> set[str]:
    if isinstance(term, (AttrRef, VarRef)):
        return {term.var}
    if isinstance(term, FuncCall):
        out: set[str] = set()
        for arg in term.args:
            out |= term_vars(arg)
        return out
    return set()


def free_refs(formula: Formula) -> set[str]:
    """Tuple variables referenced in `formula` that it does not itself quantify."""
    if isinstance(formula, Membership):
        return {formula.var}
    if isinstance(formula, Comparison):
        return term_vars(formula.left) | term_vars(formula.right)
    if isinstance(formula, Between):
        return term_vars(formula.term) | term_vars(formula.low) | term_vars(formula.high)
    if isinstance(formula, (And, Or)):
        out: set[str] = set()
        for part in formula.parts:
            out |= free_refs(part)
        return out
    if isinstance(formula, Not):
        return free_refs(formula.body)
    if isinstance(formula, Quantifier):
        return free_refs(formula.body) - set(formula.vars)
    raise TypeError(formula)
