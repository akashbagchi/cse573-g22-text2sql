"""Load Spider examples and schemas into one consistent shape.

    examples = load_examples("dev")       # list[Example], official file order
    schemas = load_schemas()              # dict[db_id, Schema]
    path = db_path(examples[0].db_id)     # pass to sql_runner.run_query

The data root is data/spider/ in the repo, or $SPIDER_DIR if set.

Example ids are the shared key for prediction files: `dev_0042` is the row at
index 42 of dev.json. The train split is train_spider.json followed by
train_others.json, numbered continuously.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPLIT_FILES = {
    "train": ("train_spider.json", "train_others.json"),
    "dev": ("dev.json",),
}

_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    index: int
    source_file: str
    db_id: str
    question: str
    gold_sql: str
    spider_sql: dict[str, Any]  # Spider's parsed form of gold_sql


@dataclass(frozen=True)
class Column:
    name: str  # as spelled in the database; use this in SQL
    display_name: str  # Spider's normalized English name
    type: str  # text, number, time, boolean or others
    is_primary_key: bool


@dataclass(frozen=True)
class Table:
    name: str  # as spelled in the database; use this in SQL
    display_name: str
    columns: tuple[Column, ...]


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str
    ref_table: str
    ref_column: str


@dataclass(frozen=True)
class Schema:
    db_id: str
    tables: tuple[Table, ...]
    foreign_keys: tuple[ForeignKey, ...]


def data_root(root: Path | str | None = None) -> Path:
    if root is not None:
        return Path(root)
    return Path(os.environ.get("SPIDER_DIR", _REPO_ROOT / "data" / "spider"))


def load_examples(split: str, root: Path | str | None = None) -> list[Example]:
    """Return every example in `split` ("train" or "dev") in official order."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_FILES)}")

    examples: list[Example] = []
    for filename in SPLIT_FILES[split]:
        records = json.loads((data_root(root) / filename).read_text(encoding="utf-8"))
        for record in records:
            index = len(examples)
            examples.append(
                Example(
                    id=f"{split}_{index:04d}",
                    split=split,
                    index=index,
                    source_file=filename,
                    db_id=record["db_id"],
                    question=record["question"],
                    gold_sql=record["query"],
                    spider_sql=record["sql"],
                )
            )
    return examples


def _parse_schema(entry: dict[str, Any]) -> Schema:
    # Index 0 of the column arrays is Spider's placeholder for `*`, which belongs
    # to no table. Foreign and primary keys index into these same arrays.
    original = entry["column_names_original"]
    display = entry["column_names"]
    types = entry["column_types"]
    primary = set(entry["primary_keys"])
    table_names = entry["table_names_original"]

    columns_by_table: list[list[Column]] = [[] for _ in table_names]
    for i, (table_index, name) in enumerate(original):
        if table_index < 0:
            continue
        columns_by_table[table_index].append(
            Column(name=name, display_name=display[i][1], type=types[i], is_primary_key=i in primary)
        )

    tables = tuple(
        Table(name=name, display_name=shown, columns=tuple(columns))
        for name, shown, columns in zip(table_names, entry["table_names"], columns_by_table)
    )
    foreign_keys = tuple(
        ForeignKey(
            table=table_names[original[source][0]],
            column=original[source][1],
            ref_table=table_names[original[target][0]],
            ref_column=original[target][1],
        )
        for source, target in entry["foreign_keys"]
    )
    return Schema(db_id=entry["db_id"], tables=tables, foreign_keys=foreign_keys)


def load_schemas(root: Path | str | None = None) -> dict[str, Schema]:
    """Return every schema in tables.json, keyed by db_id."""
    entries = json.loads((data_root(root) / "tables.json").read_text(encoding="utf-8"))
    return {entry["db_id"]: _parse_schema(entry) for entry in entries}


def db_path(db_id: str, root: Path | str | None = None) -> Path:
    """Return the path of the SQLite file for `db_id`."""
    return data_root(root) / "database" / db_id / f"{db_id}.sqlite"
