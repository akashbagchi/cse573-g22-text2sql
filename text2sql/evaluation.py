"""Score a predictions.jsonl file with Spider's official metrics plus our own validity check.

    examples = load_examples("dev")
    records, warnings = load_predictions("runs/<run_id>/predictions.jsonl", examples)
    evaluator = SpiderEvaluator()
    by_id = {e.id: e for e in examples}
    scores = [evaluator.score(by_id[r["id"]], r) for r in records]
    metrics = summarize(scores)          # metrics["levels"]["all"]["ex"], ...

Or from the command line: python scripts/evaluate.py runs/<run_id>

Three metrics per example:

- EM (exact set match): the official Spider component match from test-suite-sql-eval,
  with values ignored, as in the leaderboard. Needs the official parser to accept the
  prediction.
- EX (execution accuracy): the official denotation comparison (`result_eq`) from
  test-suite-sql-eval. The queries run through `sql_runner.run_query` instead of the
  official executor, because the official one opens the database writable and would
  let a predicted DROP TABLE change Spider. Every *.sqlite file in the database's
  folder is checked, so pointing `db_dir` at the test-suite databases gives test-suite
  accuracy.
- VAL (validity): the prediction runs without error on the database. Our own metric.

The official code is vendored, pinned and only lightly patched, in
text2sql/vendor/test_suite_sql_eval/.
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from text2sql.spider import Example, data_root
from text2sql.sql_runner import DEFAULT_TIMEOUT_S, QueryResult, run_query
from text2sql.vendor.test_suite_sql_eval import evaluation as official
from text2sql.vendor.test_suite_sql_eval.exec_eval import postprocess, replace_cur_year, result_eq
from text2sql.vendor.test_suite_sql_eval.parse import remove_distinct
from text2sql.vendor.test_suite_sql_eval.process_sql import Schema as OfficialSchema
from text2sql.vendor.test_suite_sql_eval.process_sql import get_schema, get_sql

HARDNESS_LEVELS = ("easy", "medium", "hard", "extra")
STATUSES = ("ok", "no_sql", "gate_failed", "error", "timeout")
SYSTEMS = ("heuristic", "bilstm", "flant5", "mistral7b-base", "mistral7b-fewshot", "mistral7b-qlora", "mistral7b-trc")
# Written by scripts/make_sanity_runs.py to check the evaluator itself.
SANITY_SYSTEMS = ("sanity-gold", "sanity-broken")

# Field name -> allowed JSON types. Extra fields are allowed and ignored.
REQUIRED_FIELDS: dict[str, tuple[type, ...]] = {
    "id": (str,),
    "db_id": (str,),
    "question": (str,),
    "system": (str,),
    "run_id": (str,),
    "status": (str,),
    "pred_sql": (str, type(None)),
    "raw_output": (str,),
    "intermediate": (dict, type(None)),
    "attempts": (int,),
    "latency_ms": (int, float),
}

# What the official script scores a prediction against when its parser rejects it.
_EMPTY_SQL = {
    "except": None,
    "from": {"conds": [], "table_units": []},
    "groupBy": [],
    "having": [],
    "intersect": None,
    "limit": None,
    "orderBy": [],
    "select": [False, []],
    "union": None,
    "where": [],
}

_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`)""")


class PredictionFileError(ValueError):
    """The predictions file breaks the shared format. `problems` lists every reason."""

    def __init__(self, path: Path | str, problems: list[str]):
        self.path = Path(path)
        self.problems = problems
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__(f"{path}: {len(problems)} problem(s)\n  {shown}{more}")


# --------------------------------------------------------------------------- loading


def load_predictions(
    path: Path | str,
    examples: list[Example],
    *,
    partial: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read and check a predictions file against the examples of its split.

    Returns (records in official example order, warnings). Raises PredictionFileError
    if any line is malformed, any id is duplicated or unknown, or, unless `partial`
    is set, any example of the split has no line.
    """
    path = Path(path)
    by_id = {example.id: example for example in examples}
    problems: list[str] = []
    warnings: list[str] = []
    records: dict[str, dict[str, Any]] = {}
    file_order: list[str] = []

    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                problems.append(f"line {line_no}: blank line")
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {line_no}: not valid JSON ({exc.msg})")
                continue
            if not isinstance(record, dict):
                problems.append(f"line {line_no}: not a JSON object")
                continue
            line_problems = _check_record(record, by_id)
            problems.extend(f"line {line_no}: {p}" for p in line_problems)
            if line_problems:
                continue
            if record["id"] in records:
                problems.append(f"line {line_no}: duplicate id {record['id']}")
                continue
            records[record["id"]] = record
            file_order.append(record["id"])

    for field in ("run_id", "system"):
        values = {r[field] for r in records.values()}
        if len(values) > 1:
            problems.append(f"lines disagree on {field}: {sorted(values)}")

    missing = [example.id for example in examples if example.id not in records]
    if missing and not partial:
        listed = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
        problems.append(f"{len(missing)} of {len(examples)} examples have no prediction: {listed}")

    if problems:
        raise PredictionFileError(path, problems)

    if missing:
        warnings.append(f"partial file: scoring {len(records)} of {len(examples)} examples")
    expected_order = [example.id for example in examples if example.id in records]
    if file_order != expected_order:
        warnings.append("lines are not in official example order")
    systems = {r["system"] for r in records.values()}
    unknown = systems - set(SYSTEMS) - set(SANITY_SYSTEMS)
    if unknown:
        warnings.append(f"unknown system name {sorted(unknown)[0]!r}; expected one of {list(SYSTEMS)}")
    mismatched = sum(r["question"] != by_id[r["id"]].question for r in records.values())
    if mismatched:
        warnings.append(f"{mismatched} question(s) differ from Spider's text")

    return [records[example_id] for example_id in expected_order], warnings


def _check_record(record: dict[str, Any], by_id: dict[str, Example]) -> list[str]:
    problems = []
    for field, types in REQUIRED_FIELDS.items():
        if field not in record:
            problems.append(f"missing field {field!r}")
        elif not isinstance(record[field], types) or (types == (int,) and isinstance(record[field], bool)):
            names = " or ".join("null" if t is type(None) else t.__name__ for t in types)
            problems.append(f"{field!r} should be {names}, got {type(record[field]).__name__}")
    if problems:
        return problems

    example = by_id.get(record["id"])
    if example is None:
        problems.append(f"unknown id {record['id']!r} for this split")
    elif record["db_id"] != example.db_id:
        problems.append(f"db_id {record['db_id']!r} does not match Spider's {example.db_id!r} for {record['id']}")
    if record["status"] not in STATUSES:
        problems.append(f"status {record['status']!r} is not one of {list(STATUSES)}")
    if record["pred_sql"] is not None and not record["pred_sql"].strip():
        problems.append('pred_sql is an empty string; use null when there is no SQL')
    if record["status"] == "ok" and record["pred_sql"] is None:
        problems.append('status is "ok" but pred_sql is null')
    if record["attempts"] < 1:
        problems.append(f"attempts must be at least 1, got {record['attempts']}")
    return problems


def load_run_info(run_dir: Path | str) -> dict[str, Any] | None:
    path = Path(run_dir) / "run.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def infer_split(records_path: Path | str, run_info: dict[str, Any] | None) -> str:
    """Use run.json's split, else the prefix of the first id in the file."""
    if run_info and run_info.get("split"):
        return run_info["split"]
    with Path(records_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    return str(json.loads(line)["id"]).split("_", 1)[0]
                except (json.JSONDecodeError, KeyError, TypeError):
                    break
    raise PredictionFileError(records_path, ["cannot tell the split: no run.json and no readable first id"])


# --------------------------------------------------------------------------- scoring


def clean_sql(sql: str | None) -> str | None:
    """Model-independent cleanup: one line, single spaces, no trailing semicolons.

    Whitespace inside quoted literals is left alone so values are not changed.
    """
    if sql is None:
        return None
    parts = _QUOTED.split(sql)
    for i in range(0, len(parts), 2):  # even indexes are outside quotes
        parts[i] = re.sub(r"\s+", " ", parts[i])
    cleaned = "".join(parts).strip()
    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    return cleaned or None


@dataclass(frozen=True)
class ExampleScore:
    id: str
    db_id: str
    hardness: str  # easy, medium, hard, extra, or unknown if the gold does not parse
    status: str  # copied from the prediction line
    em: int
    ex: int
    val: int
    parse_ok: bool  # the official parser accepted the prediction (EM needs this)
    exec_status: str | None  # "ok", "error" or "timeout"; None when there was no SQL
    exec_error: str | None
    pred_sql: str | None  # after clean_sql
    gold_sql: str
    question: str


class SpiderEvaluator:
    """Holds the parsed gold queries, schemas and foreign-key maps between examples."""

    def __init__(
        self,
        root: Path | str | None = None,
        db_dir: Path | str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        self.root = data_root(root)
        self.db_dir = Path(db_dir) if db_dir is not None else self.root / "database"
        self.timeout_s = timeout_s
        entries = json.loads((self.root / "tables.json").read_text(encoding="utf-8"))
        self._kmaps = {entry["db_id"]: official.build_foreign_key_map(entry) for entry in entries}
        self._evaluator = official.Evaluator()
        self._schemas: dict[str, OfficialSchema] = {}
        self._gold: dict[str, tuple[dict[str, Any] | None, str]] = {}

    def db_files(self, db_id: str) -> list[Path]:
        """The main database first, then any other test-suite databases beside it."""
        folder = self.db_dir / db_id
        main = folder / f"{db_id}.sqlite"
        others = sorted(p for p in folder.glob("*.sqlite") if p.name != main.name)
        return ([main] if main.is_file() else []) + others

    def _schema(self, db_id: str) -> OfficialSchema:
        if db_id not in self._schemas:
            self._schemas[db_id] = OfficialSchema(get_schema(str(self.db_dir / db_id / f"{db_id}.sqlite")))
        return self._schemas[db_id]

    def _gold_parse(self, example: Example) -> tuple[dict[str, Any] | None, str]:
        if example.id not in self._gold:
            try:
                gold = get_sql(self._schema(example.db_id), example.gold_sql)
                hardness = self._evaluator.eval_hardness(gold)
            except Exception:  # a handful of train gold queries break the official parser
                gold, hardness = None, "unknown"
            self._gold[example.id] = (gold, hardness)
        return self._gold[example.id]

    def hardness(self, example: Example) -> str:
        return self._gold_parse(example)[1]

    def exact_match(self, example: Example, pred_sql: str) -> tuple[int, bool]:
        """Official exact set match, as in test-suite-sql-eval's evaluate(). Returns (em, parse_ok)."""
        gold, _ = self._gold_parse(example)
        if gold is None:
            return 0, False
        schema = self._schema(example.db_id)
        pred_sql = pred_sql.replace("value", "1")  # the official script does this too
        try:
            pred = get_sql(schema, pred_sql)
            parse_ok = True
        except Exception:
            pred, parse_ok = copy.deepcopy(_EMPTY_SQL), False

        kmap = self._kmaps[example.db_id]
        gold = copy.deepcopy(gold)  # the rebuild functions edit in place
        gold_units = official.build_valid_col_units(gold["from"]["table_units"], schema)
        gold = official.rebuild_sql_col(gold_units, official.rebuild_sql_val(gold), kmap)
        pred_units = official.build_valid_col_units(pred["from"]["table_units"], schema)
        pred = official.rebuild_sql_col(pred_units, official.rebuild_sql_val(pred), kmap)
        try:
            em = int(bool(self._evaluator.eval_exact_match(pred, gold)))
        except Exception:
            em = 0
        return em, parse_ok

    def execution_match(self, example: Example, pred_sql: str) -> int:
        """Official execution match (eval_exec_match, without value plugging), run safely."""
        pred_sql = pred_sql.replace("value", "1")  # the official script does this too
        try:
            p_str = replace_cur_year(remove_distinct(postprocess(pred_sql)))
            g_str = replace_cur_year(remove_distinct(postprocess(example.gold_sql)))
        except Exception:
            return 0
        order_matters = "order by" in g_str.lower()

        files = self.db_files(example.db_id)
        if not files:
            return 0
        for path in files:
            gold = run_query(path, g_str, timeout_s=self.timeout_s)
            if not gold.ok:  # the official script asserts here; a few train golds fail
                return 0
            pred = run_query(path, p_str, timeout_s=self.timeout_s)
            if not pred.ok or pred.truncated or not result_eq(gold.rows, pred.rows, order_matters=order_matters):
                return 0
        return 1

    def validity(self, example: Example, pred_sql: str) -> QueryResult:
        return run_query(self.db_dir / example.db_id / f"{example.db_id}.sqlite", pred_sql, timeout_s=self.timeout_s)

    def score(self, example: Example, record: dict[str, Any]) -> ExampleScore:
        pred_sql = clean_sql(record["pred_sql"])
        fields = dict(
            id=example.id,
            db_id=example.db_id,
            hardness=self.hardness(example),
            status=record["status"],
            pred_sql=pred_sql,
            gold_sql=example.gold_sql,
            question=example.question,
        )
        if pred_sql is None:
            return ExampleScore(em=0, ex=0, val=0, parse_ok=False, exec_status=None, exec_error=None, **fields)

        run = self.validity(example, pred_sql)
        em, parse_ok = self.exact_match(example, pred_sql)
        # Not gated on VAL: the official EX strips DISTINCT before running, so a query
        # like "SELECT DISTINCT DISTINCT a ..." fails VAL but can still pass EX.
        ex = self.execution_match(example, pred_sql)
        return ExampleScore(
            em=em,
            ex=ex,
            val=int(run.ok),
            parse_ok=parse_ok,
            exec_status=run.status,
            exec_error=run.error,
            **fields,
        )


# --------------------------------------------------------------------------- reporting


def summarize(scores: Iterable[ExampleScore]) -> dict[str, Any]:
    """Counts and EM/EX/VAL rates (0-1) for each hardness level and overall."""
    scores = list(scores)
    levels = list(HARDNESS_LEVELS)
    if any(s.hardness == "unknown" for s in scores):
        levels.append("unknown")

    def rates(group: list[ExampleScore]) -> dict[str, Any]:
        n = len(group)
        return {
            "count": n,
            "em": sum(s.em for s in group) / n if n else None,
            "ex": sum(s.ex for s in group) / n if n else None,
            "val": sum(s.val for s in group) / n if n else None,
        }

    by_level = {level: rates([s for s in scores if s.hardness == level]) for level in levels}
    by_level["all"] = rates(scores)
    return {
        "levels": by_level,
        "status_counts": dict(Counter(s.status for s in scores)),
        "exec_status_counts": dict(Counter(s.exec_status or "no_sql" for s in scores)),
        "parse_ok": sum(s.parse_ok for s in scores),
    }


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.1f}"


def format_metrics_table(metrics: dict[str, Any]) -> str:
    lines = [
        "| Hardness | Count | EM (%) | EX (%) | VAL (%) |",
        "|----------|------:|-------:|-------:|--------:|",
    ]

    for level, values in metrics["levels"].items():

        name = "Overall" if level == "all" else level.capitalize()

        lines.append(
            f"| {name:<8} "
            f"| {values['count']:>5} "
            f"| {_pct(values['em']):>6} "
            f"| {_pct(values['ex']):>6} "
            f"| {_pct(values['val']):>7} |"
        )

    return "\n".join(lines)



def format_comparison_table(
    results: list[dict[str, Any]],
) -> str:
    """Compare overall accuracy and execution accuracy by hardness."""

    if not results:
        return "No evaluation results available."

    # Dynamic column width for different run names.
    run_width = max(
        12,
        max(len(result["run_id"]) for result in results),
    )

    count_width = max(
        5,
        max(
            len(str(result["metrics"]["levels"]["all"]["count"]))
            for result in results
        ),
    )

    # --------------------------------------------------
    # Overall performance
    # --------------------------------------------------

    lines = [
        "### Overall Performance",
        "",
        f"| {'Run':<{run_width}} "
        f"| {'Count':>{count_width}} "
        "| EM (%) | EX (%) | VAL (%) |",

        f"|{'-' * (run_width + 2)}"
        f"|{'-' * (count_width + 1)}:"
        "|-------:|-------:|--------:|",
    ]

    for result in results:

        overall = result["metrics"]["levels"]["all"]

        lines.append(
            f"| {result['run_id']:<{run_width}} "
            f"| {overall['count']:>{count_width}} "
            f"| {_pct(overall['em']):>6} "
            f"| {_pct(overall['ex']):>6} "
            f"| {_pct(overall['val']):>7} |"
        )

    # --------------------------------------------------
    # Execution accuracy by hardness
    # --------------------------------------------------

    lines.extend([
        "",
        "### Execution Accuracy by Hardness",
        "",
        f"| {'Run':<{run_width}} "
        "| Easy (%) | Medium (%) | Hard (%) | Extra (%) |",

        f"|{'-' * (run_width + 2)}"
        "|---------:|-----------:|---------:|----------:|",
    ])

    for result in results:

        levels = result["metrics"]["levels"]

        lines.append(
            f"| {result['run_id']:<{run_width}} "
            f"| {_pct(levels['easy']['ex']):>8} "
            f"| {_pct(levels['medium']['ex']):>10} "
            f"| {_pct(levels['hard']['ex']):>8} "
            f"| {_pct(levels['extra']['ex']):>9} |"
        )

    return "\n".join(lines)



def official_txt_lines(scores: Iterable[ExampleScore]) -> tuple[list[str], list[str]]:
    """Lines for the official script's --pred and --gold files, for cross-checking by hand.

    A missing prediction becomes a query that fails, since a blank line would be read
    as a session break.
    """
    preds, golds = [], []
    for s in scores:
        preds.append(s.pred_sql if s.pred_sql is not None else "SELECT no_prediction")
        golds.append(f"{clean_sql(s.gold_sql)}\t{s.db_id}")
    return preds, golds


def score_to_json(score: ExampleScore) -> str:
    return json.dumps(asdict(score), ensure_ascii=False)
