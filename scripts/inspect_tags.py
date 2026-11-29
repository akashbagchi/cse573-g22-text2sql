import argparse
import json
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["dev", "train"],
        default="dev",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    path = (
        ROOT / "data" / "processed"
        / f"{args.split}_tagged.jsonl"
    )

    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    groups = defaultdict(list)

    for record in records:
        tags = record["structure_tags"]

        if tags is None:
            continue

        if tags["join_count"] > 0:
            groups["JOIN"].append(record)

        if tags["has_aggregation"]:
            groups["Aggregation"].append(record)

        if tags["has_group_by"] or tags["has_having"]:
            groups["GROUP BY / HAVING"].append(record)

        if tags["nesting_depth"] > 0:
            groups["Nested Query"].append(record)

        if tags["has_set_operation"]:
            groups["Set Operations"].append(record)

        if tags["has_order_by"] or tags["has_limit"]:
            groups["ORDER BY / LIMIT"].append(record)

    for category, examples in groups.items():
        print(f"\n===== {category} ({len(examples)}) =====")

        for record in examples[:args.limit]:
            print("ID:", record["id"])
            print("Question:", record["question"])
            print("SQL:", record["gold_sql"])
            print("Tags:", record["structure_tags"])
            print()


if __name__ == "__main__":
    main()
