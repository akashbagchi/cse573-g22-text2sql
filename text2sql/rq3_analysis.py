"""RQ3: direct Text-to-SQL vs Text-to-TRC-to-SQL on the frozen TRC subset.

    from text2sql.rq3_analysis import compare
    result = compare(trc_rows, direct_rows, trc_records, columns)

The command-line entry point is scripts/rq3_analysis.py. Both runs must first be scored
on the subset with scripts/evaluate_trc.py, which writes eval_trc/per_example.jsonl.
The counting rules (whole-subset denominator, a gate failure scores 0 and is invalid,
repairs and fallback reported separately) are those of text2sql/trc_evaluation.py.

What it adds on top of evaluate_trc:

- a paired comparison on the same queries (both right / only TRC / only direct /
  neither) with an exact McNemar test, on the whole subset and on the queries that
  passed every TRC gate;
- EX, coverage and gate failures by gold SQL structure;
- what kind of mistake stopped each gate failure (GATE_ERROR_TYPES, from the message);
- the RQ1 failure categories of both systems on the same subset, with TRC's gate
  failures as their own rows, to see which failure modes TRC removes or adds.

The TRC prompt was developed on the first DEV_IDS_COUNT subset ids, so the script reports
the remaining (held-out) ids first and all ids second.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from text2sql.rq1_analysis import CATEGORIES, CATEGORY_DISPLAY_NAMES, categorize
from text2sql.sql_tagger import tag_sql
from text2sql.structure_metrics import get_categories

# The first 15 subset ids were used to develop the trc_v2 prompt (docs/trc_prompt_development.md),
# so only the rest are held out.
DEV_IDS_COUNT = 15

STRUCTURES = ("simple", "join", "multiple_joins", "nested_query")

GATE_ERROR_TYPES = {
    "comma_for_and": "G1: conjuncts separated by commas instead of AND",
    "malformed_binding": "G1: malformed table binding (a column, two arguments or a prefix in rel(v))",
    "sql_in_trc": "G1: SQL syntax inside TRC (a (SELECT ...) subquery, IN (...), a call as a value, NOT after a term)",
    "unclosed": "G1: unbalanced parentheses or braces",
    "other_parse": "G1: other syntax error",
    "misattributed_attribute": "G2: attribute exists, but on another relation",
    "hallucinated_attribute": "G2: attribute exists nowhere in the database",
    "unknown_relation": "G2: relation does not exist",
    "binding_in_or": "G2: relation binding inside OR (usually A AND B OR C without parentheses)",
    "variable_binding": "G2: tuple variable unbound, bound twice or used out of scope",
    "type_clash": "G2: comparison between incompatible types",
    "other_schema": "G2: other schema error",
    "scope": "G3: construct outside TRC v1",
    "nesting": "G3: EXISTS nested deeper than 2",
    "execute": "G4: translated SQL failed to run",
    "no_output": "model returned no TRC",
}


# --------------------------------------------------------------------------- statistics


def mcnemar_exact(only_a: int, only_b: int) -> float | None:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = only_a + only_b
    if n == 0:
        return None
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(a: list[int], b: list[int]) -> dict[str, Any]:
    both = sum(x and y for x, y in zip(a, b))
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    neither = len(a) - both - only_a - only_b
    return {"n": len(a), "both": both, "only_trc": only_a, "only_direct": only_b, "neither": neither,
            "mcnemar_p": mcnemar_exact(only_a, only_b)}


# --------------------------------------------------------------------------- gate errors


# A membership atom given a column, two arguments or a prefix: rel(v.a), rel.attr(...), rel(a, b)
_MALFORMED_BINDING = re.compile(
    r"\b[A-Za-z_]\w*\s*\(\s*\w+\.\w+|\b(?!EXISTS\b)\w+\.\w+\s*\(|\b[A-Za-z_]\w*\(\s*\w+\s*,\s*\w+\s*\)")


def _outside_quotes(text: str) -> str:
    return re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", "''", text or "")


def _unclosed(trc: str | None) -> bool:
    text = (trc or "").rstrip()
    return bool(text) and (not text.endswith("}") or text.count("(") > text.count(")"))


def classify_gate_error(gate: str | None, error: str | None, trc: str | None,
                        db_columns: set[str] | None = None) -> str:
    """One GATE_ERROR_TYPES key for the final try's failure, from the gate's own message.

    Messages list several errors joined by '; '; the first one decides.
    """
    if gate is None:
        return "no_output"
    if gate in ("scope", "nesting", "execute", "no_output"):
        return gate
    first = (error or "").split(";")[0]
    if gate == "parse":
        # Same order as scripts/analyze_trc_run.py, so both reports count the same: a TRC
        # with a comma error and a more specific problem gets the specific label.
        if not trc:
            return "no_output"
        text = _outside_quotes(trc)
        if re.search(r"\(\s*SELECT\b", text, re.I):
            return "sql_in_trc"
        if _MALFORMED_BINDING.search(text):
            return "malformed_binding"
        if text.count("(") != text.count(")") or text.count("{") != text.count("}"):
            return "unclosed"
        if re.search(r"\bIN\s*[\(\[]", text, re.I):
            return "sql_in_trc"
        if "found ','" in first:
            return "comma_for_and"
        if "var.attribute" in first or "found '('" in first or "found 'NOT'" in first:
            return "sql_in_trc"
        return "other_parse"
    # schema
    match = re.search(r"has no attribute '([^']+)'", first)
    if match:
        name = match.group(1).lower()
        if db_columns is not None and name in db_columns:
            return "misattributed_attribute"
        return "hallucinated_attribute"
    if "unknown relation" in first:
        return "unknown_relation"
    if "inside OR" in first:
        return "binding_in_or"
    if "tuple variable" in first or "bound" in first or "outside the EXISTS" in first or "membership" in first:
        return "variable_binding"
    if "compare" in first or "type" in first:
        return "type_clash"
    return "other_schema"


# --------------------------------------------------------------------------- comparison


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _structures(gold_sql: str) -> list[str]:
    try:
        return get_categories(tag_sql(gold_sql))
    except Exception:
        return []


def compare(
    trc_rows: list[dict[str, Any]],
    direct_rows: list[dict[str, Any]],
    trc_records: dict[str, dict[str, Any]],
    columns_by_db: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Direct vs TRC on the same ids. Rows are eval_trc/per_example.jsonl lines."""
    direct_by_id = {r["id"]: r for r in direct_rows}
    if set(direct_by_id) != {r["id"] for r in trc_rows}:
        raise ValueError("the two runs do not cover the same subset ids")
    n = len(trc_rows)
    ids = [r["id"] for r in trc_rows]
    trc = {r["id"]: r for r in trc_rows}
    d = direct_by_id

    def metric(rows, key):
        return _rate(sum(r[key] for r in rows), n)

    passed = [i for i in ids if trc[i]["passed_gates"]]
    out: dict[str, Any] = {"n": n, "passed": len(passed)}
    out["headline"] = {
        "direct": {k: metric(direct_rows, k) for k in ("em", "ex", "val")},
        "trc": {**{k: metric(trc_rows, k) for k in ("em", "ex", "val")}, "cov": _rate(len(passed), n)},
    }
    # secondary rows: without repair successes, and with direct SQL on the gate failures
    first_try = {i: 0 if trc[i]["repaired"] else 1 for i in ids}
    out["secondary"] = {
        "without_repair": {k: _rate(sum(trc[i][k] * first_try[i] for i in ids), n) for k in ("em", "ex", "val")},
        "cov_first_try": _rate(sum(trc[i]["passed_gates"] and first_try[i] for i in ids), n),
        "fallback": {k: _rate(sum(trc[i][k] if trc[i]["passed_gates"] else d[i][k] for i in ids), n)
                     for k in ("em", "ex", "val")},
    }
    out["paired_ex"] = paired([trc[i]["ex"] for i in ids], [d[i]["ex"] for i in ids])
    out["paired_ex_on_passed"] = paired([trc[i]["ex"] for i in passed], [d[i]["ex"] for i in passed])
    out["paired_em"] = paired([trc[i]["em"] for i in ids], [d[i]["em"] for i in ids])

    # by gold structure
    structures = {i: _structures(trc[i]["gold_sql"]) for i in ids}
    by_structure = {}
    for s in STRUCTURES:
        group = [i for i in ids if s in structures[i]]
        if not group:
            continue
        ok = [i for i in group if trc[i]["passed_gates"]]
        by_structure[s] = {
            "count": len(group),
            "direct_ex": _rate(sum(d[i]["ex"] for i in group), len(group)),
            "trc_ex": _rate(sum(trc[i]["ex"] for i in group), len(group)),
            "trc_cov": _rate(len(ok), len(group)),
            "passed": len(ok),
            "trc_ex_on_passed": _rate(sum(trc[i]["ex"] for i in ok), len(ok)),
            "direct_ex_on_passed": _rate(sum(d[i]["ex"] for i in ok), len(ok)),
        }
    out["by_structure"] = by_structure

    # gate failures, repair
    out["gate_failures"] = dict(Counter(trc[i]["failure"] for i in ids if not trc[i]["passed_gates"]))
    out["first_try_failures"] = dict(Counter(trc[i]["first_failure"] for i in ids if trc[i]["first_failure"]))
    retried = [i for i in ids if trc[i]["attempts"] > 1]
    out["repair"] = {
        "retried": len(retried),
        "succeeded": sum(trc[i]["repaired"] for i in retried),
        "by_first_gate": {
            g: {"retried": sum(trc[i]["first_failure"] == g for i in retried),
                "succeeded": sum(trc[i]["first_failure"] == g and trc[i]["repaired"] for i in retried)}
            for g in sorted({trc[i]["first_failure"] for i in retried if trc[i]["first_failure"]})
        },
        "ex_on_repaired": _rate(sum(trc[i]["ex"] for i in retried if trc[i]["repaired"]),
                                sum(trc[i]["repaired"] for i in retried)),
    }

    # what stopped each gate failure
    error_types: Counter = Counter()
    gate_examples: list[dict[str, Any]] = []
    for i in ids:
        if trc[i]["passed_gates"]:
            continue
        record = trc_records[i]
        tries = (record.get("intermediate") or {}).get("tries") or []
        last = tries[-1] if tries else {}
        kind = classify_gate_error(trc[i]["failure"], last.get("error"), last.get("trc"),
                                   columns_by_db.get(record["db_id"]) if columns_by_db else None)
        error_types[kind] += 1
        gate_examples.append({"id": i, "type": kind, "gate": trc[i]["failure"], "question": record["question"],
                              "trc": last.get("trc"), "error": last.get("error"),
                              "direct_ex": d[i]["ex"], "attempts": trc[i]["attempts"]})
    out["gate_error_types"] = dict(error_types.most_common())
    out["gate_error_examples"] = gate_examples

    # RQ1 categories on the subset: TRC answers that were wrong, and its gate failures
    cats_direct: Counter = Counter()
    cats_trc: Counter = Counter()
    for i in ids:
        db_cols = columns_by_db.get(d[i]["db_id"]) if columns_by_db else None
        if not d[i]["ex"]:
            cats_direct[categorize(d[i], db_cols)["primary"]] += 1
        if not trc[i]["ex"]:
            if trc[i]["passed_gates"]:
                cats_trc[categorize({**trc[i], "exec_status": trc[i]["exec_status"]}, db_cols)["primary"]] += 1
            else:
                cats_trc[f"gate:{trc[i]['failure']}"] += 1
    out["primary_categories"] = {"direct": dict(cats_direct), "trc": dict(cats_trc)}

    # disagreements, for reading
    out["only_trc_right"] = [i for i in ids if trc[i]["ex"] and not d[i]["ex"]]
    out["only_direct_right"] = [i for i in ids if d[i]["ex"] and not trc[i]["ex"]]
    return out


def fewshot_control(trc_rows: list[dict[str, Any]], zero_rows: list[dict[str, Any]],
                    few_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """TRC vs direct SQL zero-shot vs direct SQL with the same few-shot examples as the TRC prompt."""
    trc = {r["id"]: r for r in trc_rows}
    zero = {r["id"]: r for r in zero_rows}
    few = {r["id"]: r for r in few_rows}
    if not (set(trc) == set(zero) == set(few)):
        raise ValueError("the three runs do not cover the same ids")
    ids = [r["id"] for r in trc_rows]
    n = len(ids)
    passed = [i for i in ids if trc[i]["passed_gates"]]

    def rates(rows):
        return {k: _rate(sum(rows[i][k] for i in ids), n) for k in ("em", "ex", "val")}

    return {
        "n": n,
        "zero_shot": rates(zero),
        "few_shot": rates(few),
        "trc": {**rates(trc), "cov": _rate(len(passed), n)},
        "paired_ex": {
            "trc_vs_few_shot": paired([trc[i]["ex"] for i in ids], [few[i]["ex"] for i in ids]),
            "trc_vs_few_shot_on_passed": paired([trc[i]["ex"] for i in passed], [few[i]["ex"] for i in passed]),
            "few_shot_vs_zero_shot": paired([few[i]["ex"] for i in ids], [zero[i]["ex"] for i in ids]),
        },
    }


def format_fewshot_control(groups: list[tuple[str, dict[str, Any]]], few_name: str) -> str:
    lines = ["## Matched few-shot control", "",
             f"`{few_name}`: direct SQL from the same model, shown the same 8 examples as each TRC prompt "
             "(the TRC run's `fewshot_ids`) written as gold SQL, with no repair retry.", "",
             "| Queries | System | EM (%) | EX (%) | VAL (%) | COV (%) |", "|---|---|--:|--:|--:|--:|"]
    for label, c in groups:
        lines += [
            f"| {label} ({c['n']}) | Direct SQL, zero-shot | {_pct(c['zero_shot']['em'])} | {_pct(c['zero_shot']['ex'])} | "
            f"{_pct(c['zero_shot']['val'])} | – |",
            f"| | Direct SQL, 8-shot | {_pct(c['few_shot']['em'])} | {_pct(c['few_shot']['ex'])} | "
            f"{_pct(c['few_shot']['val'])} | – |",
            f"| | TRC → SQL, 8-shot | {_pct(c['trc']['em'])} | {_pct(c['trc']['ex'])} | {_pct(c['trc']['val'])} | "
            f"{_pct(c['trc']['cov'])} |",
        ]
    lines += ["", "Paired EX. 'Only A' and 'Only B' follow the order in the comparison's name.", "",
              "| Queries | Comparison | N | Both right | Only A | Only B | Neither | McNemar p |",
              "|---|---|--:|--:|--:|--:|--:|--:|"]
    names = {"trc_vs_few_shot": "TRC vs 8-shot", "trc_vs_few_shot_on_passed": "TRC vs 8-shot, TRC passed every gate",
             "few_shot_vs_zero_shot": "8-shot vs zero-shot"}
    for label, c in groups:
        for key, title in names.items():
            p = c["paired_ex"][key]
            lines.append(f"| {label} | {title} | {p['n']} | {p['both']} | {p['only_trc']} | {p['only_direct']} | "
                         f"{p['neither']} | {_p(p['mcnemar_p'])} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- tables


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


def _p(value: float | None) -> str:
    if value is None:
        return "–"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def format_tables(r: dict[str, Any], names: tuple[str, str], title: str, compact: bool = False) -> str:
    """Markdown tables for one comparison. `compact` keeps only the headline and paired rows."""
    trc_name, direct_name = names
    h, sec = r["headline"], r["secondary"]
    lines = [
        f"## {title}", "",
        f"{r['n']} queries. Same model: `{direct_name}` (direct SQL) and `{trc_name}` (TRC). "
        "Gate failures score 0 on EM / EX and count as invalid; the denominator is always all of these queries.", "",
        "### Headline", "",
        "| System | EM (%) | EX (%) | VAL (%) | COV (%) |", "|---|--:|--:|--:|--:|",
        f"| Direct SQL | {_pct(h['direct']['em'])} | {_pct(h['direct']['ex'])} | {_pct(h['direct']['val'])} | – |",
        f"| TRC → SQL | {_pct(h['trc']['em'])} | {_pct(h['trc']['ex'])} | {_pct(h['trc']['val'])} | {_pct(h['trc']['cov'])} |",
        f"| TRC → SQL without repair successes | {_pct(sec['without_repair']['em'])} | "
        f"{_pct(sec['without_repair']['ex'])} | {_pct(sec['without_repair']['val'])} | {_pct(sec['cov_first_try'])} |",
        f"| TRC → SQL, direct SQL on gate failures (secondary) | {_pct(sec['fallback']['em'])} | "
        f"{_pct(sec['fallback']['ex'])} | {_pct(sec['fallback']['val'])} | – |",
    ]

    lines += ["", "### Paired comparison (same queries)", "",
              "| Queries | N | Both right | Only TRC | Only direct | Neither | McNemar p |",
              "|---|--:|--:|--:|--:|--:|--:|"]
    for label, key in [("All, EX", "paired_ex"), ("All, EM", "paired_em"),
                       ("Passed every TRC gate, EX", "paired_ex_on_passed")]:
        p = r[key]
        lines.append(f"| {label} | {p['n']} | {p['both']} | {p['only_trc']} | {p['only_direct']} | {p['neither']} | "
                     f"{_p(p['mcnemar_p'])} |")
    if compact:
        return "\n".join(lines) + "\n"

    lines += ["", "### By gold SQL structure", "",
              "| Structure | N | Direct EX (%) | TRC EX (%) | TRC COV (%) | Passed | TRC EX on passed (%) | "
              "Direct EX on the same (%) |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for s, v in r["by_structure"].items():
        lines.append(f"| {s} | {v['count']} | {_pct(v['direct_ex'])} | {_pct(v['trc_ex'])} | {_pct(v['trc_cov'])} | "
                     f"{v['passed']} | {_pct(v['trc_ex_on_passed'])} | {_pct(v['direct_ex_on_passed'])} |")

    rep = r["repair"]
    lines += ["", "### Gate failures and the repair retry", "",
              "| Gate | Final failures | % of queries | First-try failures | Retried | Repaired |",
              "|---|--:|--:|--:|--:|--:|"]
    for gate in ["parse", "schema", "scope", "nesting", "execute"]:
        final = r["gate_failures"].get(gate, 0)
        first = r["first_try_failures"].get(gate, 0)
        by = rep["by_first_gate"].get(gate, {"retried": 0, "succeeded": 0})
        lines.append(f"| {gate} | {final} | {_pct(final / r['n'])} | {first} | {by['retried']} | {by['succeeded']} |")
    total = sum(r["gate_failures"].values())
    lines.append(f"| **total** | {total} | {_pct(total / r['n'])} | {sum(r['first_try_failures'].values())} | "
                 f"{rep['retried']} | {rep['succeeded']} |")
    lines.append(f"\nEX on the {rep['succeeded']} repaired queries: {_pct(rep['ex_on_repaired'])}%.")

    lines += ["", "### What stopped the gate failures (final try)", "", "| Error | Count | % of failures |",
              "|---|--:|--:|"]
    for kind, count in r["gate_error_types"].items():
        lines.append(f"| {GATE_ERROR_TYPES[kind]} | {count} | {_pct(count / total if total else None)} |")

    lines += ["", "### Failure categories (primary, count of queries)", "",
              "RQ1 categories for wrong answers; TRC's gate failures are their own rows.", "",
              "| Category | Direct SQL | TRC → SQL |", "|---|--:|--:|"]
    cats = r["primary_categories"]
    for c in CATEGORIES:
        lines.append(f"| {CATEGORY_DISPLAY_NAMES[c]} | {cats['direct'].get(c, 0)} | {cats['trc'].get(c, 0)} |")
    for gate in ["parse", "schema", "scope", "nesting", "execute"]:
        if cats["trc"].get(f"gate:{gate}"):
            lines.append(f"| Gate failure: {gate} | – | {cats['trc'][f'gate:{gate}']} |")
    lines.append(f"| **Wrong (EX = 0)** | {sum(cats['direct'].values())} | {sum(cats['trc'].values())} |")
    return "\n".join(lines) + "\n"
