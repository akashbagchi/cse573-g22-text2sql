# cse573-g22-text2sql

Repository for Group 22's CSE573 Semantic Web Mining Project — Text2SQL

### Data Setup

1. Rebuild venv and install packages

```bash
uv venv --clear --python 3.12 .venv
# macOS/Linux:
uv pip install --python .venv/bin/python -e '.[download, dev]'
```

2. Download spider dataset

```bash
.venv/bin/python scripts/download_spider.py
```

3. (Optional) Run tests to verify the sql runner works, and the spider gold
   dataset is correctly loaded.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_gold.py
```

#### Usage
#### SQL Runner
Example of how to use the sql runner:

```py
from text2sql.spider import load_examples, load_schemas, db_path
from text2sql.sql_runner import run_query

dev = load_examples("dev")          # e.id, e.db_id, e.question, e.gold_sql
schemas = load_schemas()            # schemas["pets_1"].tables, .foreign_keys

result = run_query(db_path(dev[0].db_id), some_sql)
result.status                       # "ok", "error" or "timeout"
result.rows, result.error           # the rows, or why it failed
```
#### Schema Serialization

Converts Spider database schemas into a consistent text format, including tables, columns, data types, primary keys, and foreign keys.

```python
import json
from text2sql.schema_serializer import serialize_schema

with open("data/spider/tables.json") as f:
    schemas = json.load(f)

schema_text = serialize_schema(schemas[0])
print(schema_text)
```

#### SQL Structure Tagging

Uses SQLGlot to extract structural features from SQL queries, including JOINs, aggregations, GROUP BY, HAVING, nested queries, set operations, ORDER BY, and LIMIT.

```python
from text2sql.sql_tagger import tag_sql

sql = "SELECT country, COUNT(*) FROM singer GROUP BY country"
tags = tag_sql(sql)

print(tags)
```

Example output:

```python
{
    'join_count': 0,
    'has_aggregation': True,
    'has_group_by': True,
    'has_having': False,
    'nesting_depth': 0,
    'has_set_operation': False,
    'has_order_by': False,
    'has_limit': False
}
```

#### Generate Tagged Dataset

Generate serialized schemas and SQL structure tags for all Spider development examples:

```bash
.venv/bin/python scripts/prepare_data_B.py
```

Output: `data/processed/dev_tagged.jsonl`

Each record includes the question, gold SQL, serialized schema, structure tags, and parsing error information.