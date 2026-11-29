import json
import argparse
from pathlib import Path

from sqlglot.errors import ParseError
from text2sql.spider import load_examples, load_schemas
from text2sql.schema_serializer import serialize_schema
from text2sql.sql_tagger import tag_sql


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed"

def prepare_split(split, schemas):

    examples = load_examples(split)

    output_path = OUTPUT_DIR / f"{split}_tagged.jsonl"

    error_count = 0

    with output_path.open("w", encoding="utf-8") as output:

        for example in examples:

            try:
                tags = tag_sql(example.gold_sql)
                parse_error = None

            except ParseError as exc:
                tags = None
                parse_error = str(exc)
                error_count += 1

            record = {
                "id": example.id,
                "db_id": example.db_id,
                "question": example.question,
                "gold_sql": example.gold_sql,
                "serialized_schema": serialize_schema(
                    schemas[example.db_id]
                ),
                "structure_tags": tags,
                "parse_error": parse_error,
            }

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"Split: {split}")
    print(f"Processed: {len(examples)} examples")
    print(f"Parse errors: {error_count}")
    print(f"Saved to: {output_path}")
    print()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["dev", "train", "all"],
        default="all",
        help="Spider dataset split to process",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    schemas = load_schemas()

    splits = (
        ["dev", "train"]
        if args.split == "all"
        else [args.split]
    )

    for split in splits:
        prepare_split(split, schemas)


if __name__ == "__main__":
    main()