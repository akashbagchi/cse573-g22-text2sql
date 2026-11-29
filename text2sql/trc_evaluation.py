"""Score TRC runs (and direct-SQL runs) on the frozen TRC subset.

    from text2sql.trc_evaluation import evaluate_on_subset
    result = evaluate_on_subset(records, subset_ids, by_id, evaluator, fallback=None)
    result["metrics"]["overall"]["ex"], result["metrics"]["coverage"], ...

The command-line entry point is scripts/evaluate_trc.py.

Counting rules (slide 9, "How TRC failures are counted"):

- The denominator is the whole subset. Failures are never dropped.
- A query that fails any gate (parse, schema, scope, nesting, execute) scores 0 on EM
  and EX and counts as invalid (VAL 0), even if SQL was produced before the failing gate.
- COV is the share of the subset that passed every gate (status "ok").
- Failures are reported per gate, by the gate that stopped the final try. A model error,
  timeout or empty reply is its own row (not a gate).
- Repair successes (failed the first try, passed on the retry) are counted separately,
  and EM / EX / VAL are also given without them, so the effect of the retry is visible.
- An optional fallback to a direct-SQL run replaces the failed queries with that run's
  predictions. It is a secondary number only; the headline metrics never use it.

What a TRC prediction line carries, on top of the shared format (Darren's loop writes it):

    "status":       "ok" if every gate passed, else "gate_failed" (or error / timeout / no_sql
                    when the model call itself failed)
    "pred_sql":     the translated SQL, or null if no gate let it through to translation
    "attempts":     1, or 2 after the one repair retry
    "intermediate": {
        "trc":         final TRC text (null if none),
        "gate_failed": null, or the gate that stopped the final try: one of GATES,
        "tries": [     optional, one per attempt, in order
            {"trc": "...", "gate_failed": "schema", "error": "unbound tuple variable s"},
            {"trc": "...", "gate_failed": null, "error": null}
        ]
    }

A direct-SQL line has "intermediate": null; it is scored on the same subset without the
TRC columns, so the two systems can be compared on the same denominator.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import Any

from text2sql.evaluation import ExampleScore, SpiderEvaluator
from text2sql.spider import Example
from text2sql.sql_tagger import tag_sql
from text2sql.structure_metrics import STRUCTURE_CATEGORIES, get_categories, summarize_by_structure

# G1 parse, G2 schema, G3 scope and its nesting limit, G4 execute.
GATES = ("parse", "schema", "scope", "nesting", "execute")
GATE_DISPLAY_NAMES = {
    "parse": "G1 parse",
    "schema": "G2 schema",
    "scope": "G3 scope",
    "nesting": "G3 nesting (EXISTS depth > 2)",
    "execute": "G4 execute",
    "no_output": "no TRC output (model reply empty)",
    "error": "model / pipeline error",
    "timeout": "model timeout",
}
# Failures that are not a gate: the line's status when the model call itself failed.
NON_GATE_FAILURES = {"no_sql": "no_output", "error": "error", "timeout": "timeout"}
FAILURE_KINDS = (*GATES, *NON_GATE_FAILURES.values())
MAX_ATTEMPTS = 2  # the first try plus one repair retry


@dataclass(frozen=True)
class TrcOutcome:
    passed: bool  # every gate passed on the final try
    failure: str | None  # the gate (or non-gate failure kind) that stopped the final try
    first_failure: str | None  # what stopped the first try; None if the first try passed
    attempts: int
    repaired: bool  # first try failed, retry passed


class TrcRecordError(ValueError):
    pass


def trc_outcome(record: dict[str, Any]) -> TrcOutcome:
    """Read pass / fail, the failing gate and repair status from one prediction line.

    Raises TrcRecordError when the line contradicts itself (status vs gate_failed, an
    unknown gate name, too many attempts, tries that disagree with attempts).
    """
    status = record["status"]
    attempts = record["attempts"]
    intermediate = record.get("intermediate") or {}
    if not isinstance(intermediate, dict):
        raise TrcRecordError("intermediate must be an object or null")
    gate = intermediate.get("gate_failed")
    tries = intermediate.get("tries")

    if gate is not None and gate not in GATES:
        raise TrcRecordError(f"unknown gate {gate!r}; expected one of {list(GATES)}")
    if status == "gate_failed" and gate is None:
        raise TrcRecordError('status is "gate_failed" but intermediate.gate_failed is null')
    if gate is not None and status != "gate_failed":
        raise TrcRecordError(f'intermediate.gate_failed is {gate!r} but status is {status!r}')
    if attempts > MAX_ATTEMPTS:
        raise TrcRecordError(f"attempts is {attempts}; the loop allows {MAX_ATTEMPTS} (one repair retry)")

    if status == "ok":
        failure = None
    elif status == "gate_failed":
        failure = gate
    else:
        failure = NON_GATE_FAILURES[status]

    first_failure: str | None
    if tries is not None:
        if not isinstance(tries, list) or not tries or not all(isinstance(t, dict) for t in tries):
            raise TrcRecordError("intermediate.tries must be a non-empty list of objects")
        if len(tries) != attempts:
            raise TrcRecordError(f"{len(tries)} tries listed but attempts is {attempts}")
        for i, t in enumerate(tries):
            if t.get("gate_failed") is not None and t["gate_failed"] not in GATES:
                raise TrcRecordError(f"tries[{i}]: unknown gate {t['gate_failed']!r}")
        first_failure = tries[0].get("gate_failed")
        if attempts > 1 and first_failure is None:
            raise TrcRecordError("a repair retry was made but the first try passed every gate")
        if tries[-1].get("gate_failed") != gate and status in ("ok", "gate_failed"):
            raise TrcRecordError("the last try's gate_failed does not match intermediate.gate_failed")
    elif attempts == 1:
        first_failure = failure
    else:
        # A retry only follows a failure; without tries we know it failed, not where.
        first_failure = "unknown"

    passed = status == "ok"
    return TrcOutcome(
        passed=passed,
        failure=failure,
        first_failure=first_failure,
        attempts=attempts,
        repaired=passed and attempts > 1,
    )


def is_trc_run(records: list[dict[str, Any]]) -> bool:
    """A run is a TRC run if any line carries an intermediate object."""
    return any(isinstance(r.get("intermediate"), dict) for r in records)


# --------------------------------------------------------------------------- scoring


def _zero(score: ExampleScore) -> ExampleScore:
    return replace(score, em=0, ex=0, val=0)


def _rates(scores: list[ExampleScore], denominator: int | None = None) -> dict[str, Any]:
    n = len(scores) if denominator is None else denominator
    return {
        "count": n,
        "em": sum(s.em for s in scores) / n if n else None,
        "ex": sum(s.ex for s in scores) / n if n else None,
        "val": sum(s.val for s in scores) / n if n else None,
    }


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def evaluate_on_subset(
    records: list[dict[str, Any]],
    by_id: dict[str, Example],
    evaluator: SpiderEvaluator,
    *,
    subset_size: int | None = None,
    fallback: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score prediction lines already restricted to the subset.

    `subset_size` is the full subset size (defaults to len(records)); pass it so a
    partial file is reported as partial. `fallback` maps id -> a direct-SQL prediction
    line used only for the secondary fallback number.
    """
    trc = is_trc_run(records)
    n = len(records)
    subset_size = subset_size if subset_size is not None else n

    per_example: list[dict[str, Any]] = []
    final_scores: list[ExampleScore] = []
    first_try_scores: list[ExampleScore] = []
    fallback_scores: list[ExampleScore] = []
    outcomes: list[TrcOutcome] = []

    for record in records:
        example = by_id[record["id"]]
        raw = evaluator.score(example, record)
        outcome = trc_outcome(record) if trc else TrcOutcome(
            passed=record["status"] == "ok",
            failure=None if record["status"] == "ok" else NON_GATE_FAILURES.get(record["status"], record["status"]),
            first_failure=None,
            attempts=record["attempts"],
            repaired=False,
        )
        # Gate failure: 0 on EM and EX, and invalid, whatever SQL was produced.
        final = raw if (outcome.passed or not trc) else _zero(raw)
        first_try = _zero(final) if outcome.repaired else final
        final_scores.append(final)
        first_try_scores.append(first_try)
        outcomes.append(outcome)

        used_fallback = False
        if fallback is not None:
            if trc and not outcome.passed and record["id"] in fallback:
                fallback_scores.append(evaluator.score(example, fallback[record["id"]]))
                used_fallback = True
            else:
                fallback_scores.append(final)

        per_example.append(
            {
                **asdict(final),
                "raw_em": raw.em,
                "raw_ex": raw.ex,
                "raw_val": raw.val,
                "passed_gates": outcome.passed,
                "failure": outcome.failure,
                "first_failure": outcome.first_failure,
                "attempts": outcome.attempts,
                "repaired": outcome.repaired,
                "used_fallback": used_fallback,
                "trc": (record.get("intermediate") or {}).get("trc") if trc else None,
            }
        )

    metrics: dict[str, Any] = {
        "is_trc_run": trc,
        "subset_size": subset_size,
        "evaluated": n,
        "overall": _rates(final_scores),
        "status_counts": dict(Counter(r["status"] for r in records)),
    }

    passed = sum(o.passed for o in outcomes)
    if trc:
        repaired = [o for o in outcomes if o.repaired]
        retried = [o for o in outcomes if o.attempts > 1]
        repaired_scores = [s for s, o in zip(final_scores, outcomes) if o.repaired]
        first_pass = sum(o.passed and not o.repaired for o in outcomes)
        final_failures = Counter(o.failure for o in outcomes if not o.passed)
        first_failures = Counter(o.first_failure for o in outcomes if o.first_failure is not None)
        kinds = list(FAILURE_KINDS) + (["unknown"] if first_failures.get("unknown") else [])
        metrics.update(
            {
                "coverage": _rate(passed, n),
                "coverage_first_try": _rate(first_pass, n),
                "passed": passed,
                "failed": n - passed,
                "gate_failures": {k: final_failures.get(k, 0) for k in FAILURE_KINDS},
                "first_try_failures": {k: first_failures.get(k, 0) for k in kinds},
                "repair": {
                    "retried": len(retried),
                    "succeeded": len(repaired),
                    "success_rate": _rate(len(repaired), len(retried)),
                    "em_on_repaired": _rate(sum(s.em for s in repaired_scores), len(repaired)),
                    "ex_on_repaired": _rate(sum(s.ex for s in repaired_scores), len(repaired)),
                },
                "without_repair": _rates(first_try_scores),
                # EM / EX among queries that passed every gate. Not a headline number:
                # it hides the failures, which the overall rates count as 0.
                "on_passed": _rates([s for s, o in zip(final_scores, outcomes) if o.passed]),
            }
        )
        if fallback is not None:
            metrics["fallback"] = {
                **_rates(fallback_scores),
                "used": sum(e["used_fallback"] for e in per_example),
                "note": "secondary number: gate failures replaced by the direct-SQL run's predictions",
            }

    # By Spider hardness and by gold SQL structure, on the final (gate-zeroed) scores.
    levels = ("easy", "medium", "hard", "extra", "unknown")
    metrics["by_hardness"] = {
        level: _rates([s for s in final_scores if s.hardness == level])
        for level in levels
        if any(s.hardness == level for s in final_scores)
    }
    tags = {}
    for s in final_scores:
        try:
            tags[s.id] = {"structure_tags": tag_sql(s.gold_sql)}
        except Exception:
            tags[s.id] = {"structure_tags": None}
    metrics["by_structure"] = summarize_by_structure({s.id: s for s in final_scores}, tags)["by_structure"]

    if trc:
        # Which gold structures each gate stops: rows = structure, columns = failure kind.
        table: dict[str, dict[str, int]] = {c: Counter() for c in ["simple", *STRUCTURE_CATEGORIES]}
        for s, o in zip(final_scores, outcomes):
            structure = tags[s.id]["structure_tags"]
            if o.passed or structure is None:
                continue
            for category in get_categories(structure):
                table[category][o.failure] += 1
        metrics["gate_failures_by_structure"] = {
            c: {k: counts.get(k, 0) for k in FAILURE_KINDS} for c, counts in table.items()
        }

    return {"metrics": metrics, "per_example": per_example}


# --------------------------------------------------------------------------- reporting


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.1f}"


def format_trc_report(run_id: str, metrics: dict[str, Any]) -> str:
    m = metrics
    n = m["evaluated"]
    partial = " (partial)" if n < m["subset_size"] else ""
    lines = [f"## {run_id}{partial}", "", f"TRC subset: {n} of {m['subset_size']} queries scored", ""]

    lines += [
        "### Overall (denominator = whole subset; gate failures score 0)",
        "",
        "| Metric | Value (%) |",
        "|--------|----------:|",
        f"| EM     | {_pct(m['overall']['em']):>9} |",
        f"| EX     | {_pct(m['overall']['ex']):>9} |",
        f"| VAL    | {_pct(m['overall']['val']):>9} |",
    ]
    if m["is_trc_run"]:
        lines.append(f"| COV    | {_pct(m['coverage']):>9} |")
        r = m["repair"]
        lines += [
            "",
            "### Gate failures (final try)",
            "",
            "| Gate | Final failures | % of subset | First-try failures |",
            "|------|---------------:|------------:|-------------------:|",
        ]
        for kind in m["first_try_failures"]:
            final = m["gate_failures"].get(kind, 0)
            first = m["first_try_failures"].get(kind, 0)
            lines.append(f"| {GATE_DISPLAY_NAMES.get(kind, kind)} | {final} | {_pct(_rate(final, n))} | {first} |")
        lines.append(f"| **total** | {m['failed']} | {_pct(_rate(m['failed'], n))} | {sum(m['first_try_failures'].values())} |")
        lines += [
            "",
            "### Repair retry (counted separately)",
            "",
            f"- Passed all gates on the first try: {_pct(m['coverage_first_try'])}% of the subset",
            f"- Retried: {r['retried']}; repaired (passed on the retry): {r['succeeded']}"
            f" ({_pct(r['success_rate'])}% of retries)",
            f"- EM / EX on repaired queries: {_pct(r['em_on_repaired'])} / {_pct(r['ex_on_repaired'])}",
            f"- Without repair successes: EM {_pct(m['without_repair']['em'])}, "
            f"EX {_pct(m['without_repair']['ex'])}, VAL {_pct(m['without_repair']['val'])}",
            "",
            "### Secondary numbers",
            "",
            f"- EM / EX on the {m['passed']} queries that passed every gate: "
            f"{_pct(m['on_passed']['em'])} / {_pct(m['on_passed']['ex'])} (excludes failures; not comparable)",
        ]
        if "fallback" in m:
            f = m["fallback"]
            lines.append(
                f"- With fallback to direct SQL on {f['used']} gate failures: "
                f"EM {_pct(f['em'])}, EX {_pct(f['ex'])}, VAL {_pct(f['val'])}"
            )

    lines += ["", "### By hardness", "", "| Hardness | Count | EM (%) | EX (%) | VAL (%) |",
              "|----------|------:|-------:|-------:|--------:|"]
    for level, v in m["by_hardness"].items():
        lines.append(f"| {level:<8} | {v['count']:>5} | {_pct(v['em']):>6} | {_pct(v['ex']):>6} | {_pct(v['val']):>7} |")

    lines += ["", "### By gold SQL structure", "", "| Structure | Count | EM (%) | EX (%) | VAL (%) |",
              "|-----------|------:|-------:|-------:|--------:|"]
    for category, v in m["by_structure"].items():
        if v["count"]:
            lines.append(f"| {category} | {v['count']} | {_pct(v['em'])} | {_pct(v['ex'])} | {_pct(v['val'])} |")

    if m["is_trc_run"]:
        kinds = [k for k in FAILURE_KINDS if m["gate_failures"].get(k)]
        if kinds:
            lines += ["", "### Gate failures by gold SQL structure", "",
                      "| Structure | " + " | ".join(kinds) + " |",
                      "|-----------|" + "|".join("---:" for _ in kinds) + "|"]
            for category, counts in m["gate_failures_by_structure"].items():
                if any(counts[k] for k in kinds):
                    lines.append(f"| {category} | " + " | ".join(str(counts[k]) for k in kinds) + " |")
    return "\n".join(lines)


def format_trc_comparison(results: list[dict[str, Any]]) -> str:
    """Side by side: direct SQL vs TRC on the same subset."""
    lines = [
        "## Comparison on the TRC subset",
        "",
        "| Run | N | EM (%) | EX (%) | VAL (%) | COV (%) | Repaired | EX w/o repair (%) |",
        "|-----|--:|-------:|-------:|--------:|--------:|---------:|------------------:|",
    ]
    for result in results:
        m = result["metrics"]
        trc = m["is_trc_run"]
        lines.append(
            f"| {result['run_id']} | {m['evaluated']} | {_pct(m['overall']['em'])} | {_pct(m['overall']['ex'])} "
            f"| {_pct(m['overall']['val'])} | {_pct(m['coverage']) if trc else '-'} "
            f"| {m['repair']['succeeded'] if trc else '-'} | {_pct(m['without_repair']['ex']) if trc else '-'} |"
        )
    return "\n".join(lines)
