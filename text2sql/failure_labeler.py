from collections import Counter

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from text2sql.sql_tagger import tag_sql

STRUCTURE_MISMATCH_LABELS = {
    "join_count": "join_mismatch",
    "has_aggregation": "aggregation_mismatch",
    "has_group_by": "group_by_mismatch",
    "has_having": "having_mismatch",
    "nesting_depth": "nesting_mismatch",
    "has_set_operation": "set_operation_mismatch",
    "has_order_by": "order_by_mismatch",
    "has_limit": "limit_mismatch",
}

FAILURE_DISPLAY_NAMES = {
    "no_sql": "No SQL",
    "syntax_error": "Syntax Error",
    "hallucinated_table": "Hallucinated Table",
    "hallucinated_column": "Hallucinated Column",
    "execution_error": "Execution Error",
    "execution_timeout": "Execution Timeout",
    "join_mismatch": "JOIN Mismatch",
    "aggregation_mismatch": "Aggregation Mismatch",
    "group_by_mismatch": "GROUP BY Mismatch",
    "having_mismatch": "HAVING Mismatch",
    "nesting_mismatch": "Nesting Mismatch",
    "set_operation_mismatch": "Set Operation Mismatch",
    "order_by_mismatch": "ORDER BY Mismatch",
    "limit_mismatch": "LIMIT Mismatch",
    "manual_review": "Manual Review",
}

def validate_sql_syntax(
    sql: str | None,
) -> tuple[bool, str | None]:
    """Check whether SQL can be parsed by SQLGlot."""

    if not sql or not sql.strip():
        return False, "Empty SQL"

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")

        if tree is None:
            return False, "Empty SQL expression"

        return True, None

    except (ParseError, TokenError) as exc:
        return False, str(exc)


def classify_execution_error(
    exec_status: str,
    exec_error: str | None = None,
) -> list[str]:
    """Classify SQL execution errors using runner feedback."""

    labels = []

    error = (exec_error or "").lower()

    if exec_status == "timeout":
        return ["execution_timeout"]

    if exec_status != "error":
        return []

    labels.append("execution_error")

    if "no such table" in error:
        labels.append("hallucinated_table")

    if "no such column" in error:
        labels.append("hallucinated_column")

    if (
        "syntax error" in error
        or "incomplete input" in error
        or "unrecognized token" in error
    ):
        labels.append("syntax_error")

    return labels

def extract_aggregate_functions(sql: str) -> Counter:
    """Extract aggregate function types and occurrence counts."""

    tree = sqlglot.parse_one(sql, read="sqlite")

    return Counter(
        node.sql_name().upper()
        for node in tree.find_all(exp.AggFunc)
    )


def compare_sql_structures(
    gold_sql: str,
    pred_sql: str,
) -> list[str]:
    """Identify structural differences between gold and predicted SQL."""

    gold_tags = tag_sql(gold_sql)
    pred_tags = tag_sql(pred_sql)

    labels = []

    for feature, label in STRUCTURE_MISMATCH_LABELS.items():
        if gold_tags[feature] != pred_tags[feature]:
            labels.append(label)

    # Compare aggregate function types and counts.
    gold_aggregates = extract_aggregate_functions(gold_sql)
    pred_aggregates = extract_aggregate_functions(pred_sql)

    if gold_aggregates != pred_aggregates:
        if "aggregation_mismatch" not in labels:
            labels.append("aggregation_mismatch")

    return labels

def label_failure(
    gold_sql: str,
    pred_sql: str | None,
    ex: int,
    exec_status: str,
    exec_error: str | None = None,
) -> list[str]:
    """Automatically assign failure labels to incorrect predictions."""

    # Correct predictions do not require failure labels.
    if ex == 1:
        return []

    # No SQL was generated.
    if not pred_sql or not pred_sql.strip():
        return ["no_sql"]

    # Detect database execution errors.
    labels = classify_execution_error(
        exec_status,
        exec_error,
    )

    # Validate predicted SQL before structure comparison.
    pred_valid, _ = validate_sql_syntax(pred_sql)

    if not pred_valid:
        if "syntax_error" not in labels:
            labels.append("syntax_error")

        return labels

    # Compare structures only when the gold SQL is parseable.
    gold_valid, _ = validate_sql_syntax(gold_sql)

    if gold_valid and "syntax_error" not in labels:
        try:
            structure_labels = compare_sql_structures(
                gold_sql,
                pred_sql,
            )

            labels.extend(structure_labels)

        except (ParseError, TokenError):
            labels.append("manual_review")

    elif not gold_valid:
        labels.append("manual_review")

    # Remove duplicate labels while preserving their order.
    labels = list(dict.fromkeys(labels))

    # Unclassified failures require manual inspection.
    if not labels:
        labels.append("manual_review")

    return labels


def generate_failure_report(records: list[dict]) -> dict:
    """Generate failure statistics and manual review records."""

    failures = []
    manual_review = []
    label_counts = Counter()

    correct = 0

    for record in records:

        if record["ex"] == 1:
            correct += 1
            continue

        labels = label_failure(
            gold_sql=record["gold_sql"],
            pred_sql=record.get("pred_sql"),
            ex=record["ex"],
            exec_status=record["exec_status"],
            exec_error=record.get("exec_error"),
        )

        failure_record = {
            **record,
            "failure_labels": labels,
        }

        # Generic execution errors alone do not explain
        # the underlying cause.
        needs_review = (
            "manual_review" in labels
            or labels == ["execution_error"]
        )

        if needs_review:
            if "manual_review" not in labels:
                labels.append("manual_review")

            manual_review.append(failure_record)

        failures.append(failure_record)

        label_counts.update(labels)

    evaluated = len(records)
    failed = len(failures)
    review_count = len(manual_review)
    auto_labeled = failed - review_count

    return {
        "summary": {
            "evaluated": evaluated,
            "correct": correct,
            "failed": failed,
            "auto_labeled": auto_labeled,
            "manual_review": review_count,
            "failure_rate": (
                failed / evaluated
                if evaluated else None
            ),
            "labeling_coverage": (
                auto_labeled / failed
                if failed else None
            ),
        },
        "label_counts": dict(label_counts.most_common()),
        "failures": failures,
        "manual_review": manual_review,
    }

def format_failure_report(report: dict) -> str:
    """Format failure analysis as an aligned Markdown report."""

    def format_percentage(value):
        return f"{value * 100:.1f}%" if value is not None else "N/A"

    def display_name(label):
        return FAILURE_DISPLAY_NAMES.get(label, label)

    summary = report["summary"]
    label_counts = report["label_counts"]
    manual_review = report["manual_review"]

    failed = summary["failed"]

    lines = [
        "### Failure Analysis",
        "",
        "Failure Summary",
        "---------------",
        f"Evaluated examples : {summary['evaluated']}",
        f"Correct predictions: {summary['correct']}",
        f"Failed predictions : {failed}",
        f"Failure rate       : "
        f"{format_percentage(summary['failure_rate'])}",
        f"Auto labeled       : {summary['auto_labeled']}",
        f"Manual review      : {summary['manual_review']}",
        f"Labeling coverage  : "
        f"{format_percentage(summary['labeling_coverage'])}",
        "",
        "### Failure Distribution",
        "",
        "| Failure Label          | Count | Share (%) |",
        "|------------------------|------:|----------:|",
    ]

    for label, count in label_counts.items():

        name = display_name(label)

        share = count / failed * 100 if failed else 0

        lines.append(
            f"| {name:<22} "
            f"| {count:>5} "
            f"| {share:>9.1f} |"
        )

    if not label_counts:
        lines.append(
            f"| {'No failures':<22} "
            f"| {0:>5} "
            f"| {'N/A':>9} |"
        )

    lines.extend([
        "",
        "### Manual Review",
        "",
    ])

    if manual_review:

        review_rows = [
            (
                record["id"],
                ", ".join(
                    display_name(label)
                    for label in record["failure_labels"]
                ),
            )
            for record in manual_review
        ]

        id_width = max(
            12,
            max(len(row[0]) for row in review_rows),
        )

        label_width = max(
            32,
            max(len(row[1]) for row in review_rows),
        )

        lines.extend([
            f"| {'Example ID':<{id_width}} "
            f"| {'Failure Labels':<{label_width}} |",
            f"|{'-' * (id_width + 2)}"
            f"|{'-' * (label_width + 2)}|",
        ])

        for example_id, labels in review_rows:
            lines.append(
                f"| {example_id:<{id_width}} "
                f"| {labels:<{label_width}} |"
            )

    else:
        lines.append("No examples require manual review.")

    lines.extend([
        "",
    ])

    return "\n".join(lines)
