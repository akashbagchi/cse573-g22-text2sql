# cse573-g22-text2sql

Repository for Group 22's CSE573 Semantic Web Mining Project — Text2SQL

### Data Setup

1. Rebuild venv and install packages

```bash
uv venv --clear --python 3.12 .venv
# macOS/Linux:
uv pip install --python .venv/bin/python -e '.[download, dev]'
# Windows:
uv pip install --python .\.venv\Scripts\python.exe -e ".[download,dev]"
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
