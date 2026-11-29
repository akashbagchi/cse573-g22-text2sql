"""Gate G1: parse TRC v1 text into a Query tree.

    query = parse_trc("{ s.name | singer(s) AND s.age > 30 }")

Raises TRCParseError (with a column number) on anything that does not parse. Both
ASCII keywords (AND, OR, NOT, EXISTS, FORALL, IN, LIKE, BETWEEN, DISTINCT; any case) and the
logic symbols (∧ ∨ ¬ ∃ ∀ ∈ ≠ ≤ ≥) are accepted. extract_trc pulls the query out of a
model's raw output (code fences, "TRC:" prefixes, trailing prose).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
)


class TRCParseError(ValueError):
    def __init__(self, message: str, pos: int | None = None):
        self.pos = pos
        super().__init__(message if pos is None else f"col {pos + 1}: {message}")


KEYWORDS = {"AND", "OR", "NOT", "EXISTS", "FORALL", "IN", "LIKE", "BETWEEN", "DISTINCT"}
_SYMBOLS = {
    "∧": "AND", "∨": "OR", "¬": "NOT", "∃": "EXISTS", "∀": "FORALL", "∈": "IN",
    "≠": "!=", "≤": "<=", "≥": ">=", "&&": "AND", "||": "OR",
}
_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<number>-?\d+(?:\.\d+)?)
  | (?P<string>'(?:[^']|'')*'|"(?:[^"]|"")*")
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*|`[^`]+`)
  | (?P<op>&&|\|\||!=|<>|<=|>=|[=<>{}()|,.*∧∨¬∃∀∈≠≤≥])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    kind: str  # number, string, ident, kw, op, eof
    value: str
    pos: int


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise TRCParseError(f"unexpected character {text[pos]!r}", pos)
        kind, value = m.lastgroup, m.group()
        if kind == "ident":
            if value.startswith("`"):
                value = value[1:-1]
            elif value.upper() in KEYWORDS:
                kind, value = "kw", value.upper()
        elif kind == "op":
            if value in _SYMBOLS:
                mapped = _SYMBOLS[value]
                kind, value = ("kw", mapped) if mapped in KEYWORDS else ("op", mapped)
            elif value == "<>":
                value = "!="
        if kind != "ws":
            tokens.append(Token(kind, value, pos))
        pos = m.end()
    tokens.append(Token("eof", "", len(text)))
    return tokens


_CMP = {"=", "!=", "<", "<=", ">", ">="}


class _Parser:
    def __init__(self, text: str):
        self.toks = tokenize(text)
        self.i = 0

    # -- helpers
    @property
    def tok(self) -> Token:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> Token:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def at(self, kind: str, value: str | None = None, k: int = 0) -> bool:
        t = self.peek(k) if k else self.tok
        return t.kind == kind and (value is None or t.value == value)

    def take(self, kind: str, value: str | None = None, what: str | None = None) -> Token:
        if not self.at(kind, value):
            want = what or (repr(value) if value else kind)
            found = "end of input" if self.tok.kind == "eof" else repr(self.tok.value)
            raise TRCParseError(f"expected {want} but found {found}", self.tok.pos)
        t = self.tok
        self.i += 1
        return t

    def ident(self, what: str) -> str:
        return self.take("ident", what=what).value

    # -- grammar
    def query(self) -> Query:
        self.take("op", "{", what="'{' to open the query")
        distinct = False
        if self.at("kw", "DISTINCT"):
            self.i += 1
            distinct = True
        targets = [self.target()]
        while self.at("op", ","):
            self.i += 1
            targets.append(self.target())
        self.take("op", "|", what="'|' between the projection and the formula")
        body = self.formula()
        self.take("op", "}", what="'}' to close the query")
        self.take("eof", what="end of input after '}'")
        return Query(distinct=distinct, targets=tuple(targets), body=body)

    def target(self) -> Term:
        if self.at("ident") and not self.at("op", ".", 1) and not self.at("op", "(", 1):
            return VarRef(self.ident("a tuple variable"))
        if self.at("ident") and self.at("op", ".", 1) and self.at("op", "*", 2):
            var = self.ident("a tuple variable")
            self.i += 2
            return VarRef(var)
        return self.term()

    def formula(self) -> Formula:
        parts = [self.conjunction()]
        while self.at("kw", "OR"):
            self.i += 1
            parts.append(self.conjunction())
        return parts[0] if len(parts) == 1 else Or(tuple(parts))

    def conjunction(self) -> Formula:
        parts = [self.unary()]
        while self.at("kw", "AND"):
            self.i += 1
            parts.append(self.unary())
        return parts[0] if len(parts) == 1 else And(tuple(parts))

    def unary(self) -> Formula:
        if self.at("kw", "NOT"):
            self.i += 1
            return Not(self.unary())
        if self.at("kw", "EXISTS") or self.at("kw", "FORALL"):
            return self.quantifier()
        if self.at("op", "("):
            self.i += 1
            inner = self.formula()
            self.take("op", ")", what="')'")
            return inner
        # relation(var) not followed by a comparison operator is a membership atom
        if (
            self.at("ident")
            and self.at("op", "(", 1)
            and self.at("ident", None, 2)
            and self.at("op", ")", 3)
            and not self._is_cmp(self.peek(4))
        ):
            relation = self.ident("a relation")
            self.i += 1
            var = self.ident("a tuple variable")
            self.i += 1
            return Membership(relation=relation, var=var)
        return self.comparison()

    def quantifier(self) -> Formula:
        kind = "exists" if self.take("kw").value == "EXISTS" else "forall"
        names = [self.ident("a tuple variable after the quantifier")]
        while self.at("op", ","):
            self.i += 1
            names.append(self.ident("a tuple variable"))
        relation = None
        if self.at("kw", "IN"):
            if len(names) > 1:
                raise TRCParseError("'IN relation' needs exactly one tuple variable", self.tok.pos)
            self.i += 1
            relation = self.ident("a relation after IN")
        self.take("op", "(", what="'(' to open the quantifier body")
        body = self.formula()
        self.take("op", ")", what="')' to close the quantifier body")
        if relation is not None:
            body = And((Membership(relation, names[0]), *_parts(body)))
        return Quantifier(kind=kind, vars=tuple(names), body=body)

    def _is_cmp(self, t: Token) -> bool:
        return (t.kind == "op" and t.value in _CMP) or (t.kind == "kw" and t.value in ("LIKE", "NOT", "BETWEEN"))

    def comparison(self) -> Formula:
        left = self.term()
        negate = False
        if self.at("kw", "NOT") and self.at("kw", "LIKE", 1):
            self.i += 1
            negate = True
        if self.at("kw", "BETWEEN") and not negate:
            self.i += 1
            low = self.term()
            self.take("kw", "AND", what="AND in 'x BETWEEN low AND high'")
            return Between(term=left, low=low, high=self.term())
        if self.at("kw", "LIKE"):
            self.i += 1
            op = "LIKE"
        elif self.at("op") and self.tok.value in _CMP:
            op = self.take("op").value
        else:
            found = "end of input" if self.tok.kind == "eof" else repr(self.tok.value)
            raise TRCParseError(
                f"expected a comparison operator (=, !=, <, <=, >, >=, LIKE, BETWEEN) but found {found}", self.tok.pos
            )
        cmp = Comparison(left=left, op=op, right=self.term())
        return Not(cmp) if negate else cmp

    def term(self) -> Term:
        t = self.tok
        if t.kind == "number":
            self.i += 1
            value = float(t.value) if "." in t.value else int(t.value)
            return Literal(value=value, kind="number", text=t.value)
        if t.kind == "string":
            self.i += 1
            quote = t.value[0]
            return Literal(value=t.value[1:-1].replace(quote * 2, quote), kind="string", text=t.value)
        if t.kind == "ident" and self.at("op", "(", 1):
            name = self.ident("a function name")
            self.i += 1
            args: list[Term] = []
            if not self.at("op", ")"):
                args.append(self._arg())
                while self.at("op", ","):
                    self.i += 1
                    args.append(self._arg())
            self.take("op", ")", what="')' to close the function call")
            return FuncCall(name=name.lower(), args=tuple(args))
        if t.kind == "ident":
            var = self.ident("a tuple variable")
            if not self.at("op", "."):
                raise TRCParseError(
                    f"expected '.' after {var!r}: attributes are written var.attribute", self.tok.pos
                )
            self.i += 1
            return AttrRef(var=var, attr=self.ident("an attribute name after '.'"))
        found = "end of input" if t.kind == "eof" else repr(t.value)
        raise TRCParseError(f"expected var.attribute, a number or a string but found {found}", t.pos)

    def _arg(self) -> Term:
        if self.at("op", "*"):
            self.i += 1
            return Star()
        if self.at("kw", "DISTINCT"):  # count(DISTINCT s.x): keep parsing, G3 rejects it anyway
            self.i += 1
        return self.term()


def _parts(formula: Formula) -> tuple[Formula, ...]:
    return formula.parts if isinstance(formula, And) else (formula,)


def parse_trc(text: str) -> Query:
    """Parse one TRC query. Raises TRCParseError."""
    if text is None or not text.strip():
        raise TRCParseError("empty TRC")
    return _Parser(text.strip()).query()


_FENCE_RE = re.compile(r"```[a-zA-Z]*\s*\n?(.*?)```", re.DOTALL)


def extract_trc(raw: str | None) -> str | None:
    """Pull the first balanced { ... } out of model output. None if there is none."""
    if not raw:
        return None
    fence = _FENCE_RE.search(raw)
    text = fence.group(1) if fence else raw
    start = text.find("{")
    if start < 0:
        return None
    depth, quote = 0, None
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:].strip()  # unbalanced: let G1 report it
