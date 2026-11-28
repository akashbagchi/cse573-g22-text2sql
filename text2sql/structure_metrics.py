import json
from pathlib import Path

STRUCTURE_CATEGORIES = {
    "join": lambda t: t["join_count"] > 0,
    "multiple_joins": lambda t: t["join_count"] >= 2,
    "aggregation": lambda t: t["has_aggregation"],
    "group_by": lambda t: t["has_group_by"],
    "having": lambda t: t["has_having"],
    "nested_query": lambda t: t["nesting_depth"] > 0,
    "deep_nesting": lambda t: t["nesting_depth"] >= 2,
    "set_operation": lambda t: t["has_set_operation"],
    "order_by": lambda t: t["has_order_by"],
    "limit": lambda t: t["has_limit"],
}

STRUCTURE_DISPLAY_NAMES = {
    "simple": "Simple",
    "join": "JOIN",
    "multiple_joins": "Multiple JOINs",
    "aggregation": "Aggregation",
    "group_by": "GROUP BY",
    "having": "HAVING",
    "nested_query": "Nested Query",
    "deep_nesting": "Deep Nesting",
    "set_operation": "Set Operations",
    "order_by": "ORDER BY",
    "limit": "LIMIT",
}


def get_categories(tags: dict) -> list[str]:
    """Return all structure categories for one SQL query."""

    categories = [
        name
        for name, condition in STRUCTURE_CATEGORIES.items()
        if condition(tags)
    ]

    return categories or ["simple"]

def load_tagged_records(path: Path | str) -> dict:
    """Load tagged examples indexed by their shared IDs."""

    records = {}

    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            record_id = record["id"]

            if record_id in records:
                raise ValueError(
                    f"Duplicate tagged ID: {record_id}"
                )

            records[record_id] = record

    return records

def summarize_by_structure(
    scores_by_id: dict,
    tagged_records: dict,
) -> dict:
    """Calculate EM, EX and VAL by gold SQL structure."""

    categories = {
        name: []
        for name in ["simple", *STRUCTURE_CATEGORIES]
    }

    unmatched_ids = []
    untagged_ids = []

    for example_id, score in scores_by_id.items():

        if example_id not in tagged_records:
            unmatched_ids.append(example_id)
            continue

        tags = tagged_records[example_id]["structure_tags"]

        if tags is None:
            untagged_ids.append(example_id)
            continue

        for category in get_categories(tags):
            categories[category].append(score)

    metrics = {}

    for category, scores in categories.items():

        count = len(scores)

        metrics[category] = {
            "count": count,
            "em": sum(s.em for s in scores) / count
            if count else None,
            "ex": sum(s.ex for s in scores) / count
            if count else None,
            "val": sum(s.val for s in scores) / count
            if count else None,
        }

    return {
        "by_structure": metrics,
        "structure_coverage": {
            "evaluated": len(scores_by_id),
            "matched": (
                len(scores_by_id)
                - len(unmatched_ids)
                - len(untagged_ids)
            ),
            "unmatched_ids": unmatched_ids,
            "untagged_ids": untagged_ids,
        },
    }

def format_structure_table(
    metrics: dict,
    hide_empty: bool = False,
) -> str:
    """Format structure metrics as an aligned Markdown table."""

    def format_value(value):
        return f"{value * 100:.1f}" if value is not None else "N/A"

    lines = [
        "### Accuracy by SQL Structure",
        "",
        "| Structure       | Count | EM (%) | EX (%) | VAL (%) |",
        "|-----------------|------:|-------:|-------:|--------:|",
    ]

    for category, values in metrics["by_structure"].items():

        if hide_empty and values["count"] == 0:
            continue

        name = STRUCTURE_DISPLAY_NAMES.get(category, category)

        lines.append(
            f"| {name:<15} "
            f"| {values['count']:>5} "
            f"| {format_value(values['em']):>6} "
            f"| {format_value(values['ex']):>6} "
            f"| {format_value(values['val']):>7} |"
        )

    coverage = metrics["structure_coverage"]

    evaluated = coverage["evaluated"]
    matched = coverage["matched"]
    unmatched = len(coverage["unmatched_ids"])
    untagged = len(coverage["untagged_ids"])

    coverage_rate = (
        matched / evaluated * 100
        if evaluated else None
    )

    coverage_text = (
        f"{coverage_rate:.1f}%"
        if coverage_rate is not None else "N/A"
    )

    status = (
        "NO DATA" if evaluated == 0
        else "COMPLETE" if matched == evaluated
        else "INCOMPLETE"
    )

    lines.extend([
        "",
        "Structure Coverage",
        "------------------",
        f"Evaluated examples : {evaluated}",
        f"Matched examples   : {matched}",
        f"Coverage           : {coverage_text}",
        f"Unmatched IDs      : {unmatched}",
        f"Untagged IDs       : {untagged}",
        f"Status             : {status}",
        "",
    ])

    return "\n".join(lines)

