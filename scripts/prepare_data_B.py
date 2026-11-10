import json
from pathlib import Path

from sqlglot.errors import ParseError
from text2sql.schema_serializer import serialize_schema
from text2sql.sql_tagger import tag_sql


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "spider"
OUTPUT_DIR = ROOT / "data" / "processed"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (DATA_DIR / "tables.json").open(encoding="utf-8") as f:
        schemas = {
            schema["db_id"]: schema
            for schema in json.load(f)
        }

    with (DATA_DIR / "dev.json").open(encoding="utf-8") as f:
        examples = json.load(f)

    output_path = OUTPUT_DIR / "dev_tagged.jsonl"
    error_count = 0

    with output_path.open("w", encoding="utf-8") as output:
        for index, example in enumerate(examples):
            db_id = example["db_id"]
            sql = example["query"]

            try:
                tags = tag_sql(sql)
                parse_error = None
            except ParseError as exc:
                tags = None
                parse_error = str(exc)
                error_count += 1

            record = {
                "id": index,
                "db_id": db_id,
                "question": example["question"],
                "gold_sql": sql,
                "serialized_schema": serialize_schema(
                    schemas[db_id]
                ),
                "structure_tags": tags,
                "parse_error": parse_error,
            }

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"Processed: {len(examples)} examples")
    print(f"Parse errors: {error_count}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()