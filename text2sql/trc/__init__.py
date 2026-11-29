"""TRC v1: grammar, validation gates G1-G3 and the deterministic TRC -> SQL translator.

    from text2sql.trc import compile_trc
    result = compile_trc(model_output, schemas[db_id])
    if result.ok:
        run_query(db_path(db_id), result.sql)   # G4 is the caller's: execute the SQL
    else:
        result.gate, result.category            # "G2", "schema"
        result.error_message()                  # feed this to the one repair retry

The language is specified in docs/trc_spec.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from text2sql.spider import Schema
from text2sql.trc.ast import Query
from text2sql.trc.parser import TRCParseError, extract_trc, parse_trc
from text2sql.trc.translator import translate
from text2sql.trc.validator import GateFailure, Resolved, validate

GATES = ("G1", "G2", "G3")
CATEGORIES = ("parse", "schema", "scope", "nesting")


@dataclass
class TRCResult:
    ok: bool
    trc: str | None  # the TRC text that was checked (after extraction)
    sql: str | None = None
    gate: str | None = None  # first failing gate: G1, G2 or G3
    category: str | None = None  # parse, schema, scope or nesting
    errors: list[str] = field(default_factory=list)
    query: Query | None = None

    def error_message(self) -> str:
        if self.ok:
            return ""
        return f"{self.gate} {self.category} check failed: " + "; ".join(self.errors)

    def to_json(self) -> dict:
        return {"trc": self.trc, "ok": self.ok, "gate": self.gate, "category": self.category, "errors": self.errors, "sql": self.sql}


def compile_trc(text: str | None, schema: Schema, extract: bool = True, exists_mode: str = "join") -> TRCResult:
    """Run G1-G3 and translate. Never raises for bad input. exists_mode: see translator.py."""
    trc = extract_trc(text) if extract else text
    if trc is None:
        return TRCResult(ok=False, trc=None, gate="G1", category="parse", errors=["no TRC query ({ ... | ... }) found in the output"])
    try:
        q = parse_trc(trc)
    except TRCParseError as exc:
        return TRCResult(ok=False, trc=trc, gate="G1", category="parse", errors=[str(exc)])
    resolved, failure = validate(q, schema)
    if failure is not None:
        return TRCResult(ok=False, trc=trc, gate=failure.gate, category=failure.category, errors=failure.errors, query=q)
    return TRCResult(ok=True, trc=trc, sql=translate(q, resolved, exists_mode), query=q)


__all__ = [
    "CATEGORIES", "GATES", "GateFailure", "Resolved", "TRCParseError", "TRCResult",
    "compile_trc", "extract_trc", "parse_trc", "translate", "validate",
]
