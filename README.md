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

Converts Spider database schemas into a consistent text format for model input, including tables, columns, data types, primary keys, and foreign keys.

```python
from text2sql.spider import load_schemas
from text2sql.schema_serializer import serialize_schema

schemas = load_schemas()
schema_text = serialize_schema(schemas["concert_singer"])

print(schema_text)
```

#### SQL Structure Tagging

Uses SQLGlot to extract structural features from SQL queries, including JOIN counts, aggregation, GROUP BY, HAVING, nesting depth, set operations, ORDER BY, and LIMIT.

```python
from text2sql.sql_tagger import tag_sql

sql = "SELECT country, COUNT(*) FROM singer GROUP BY country"
tags = tag_sql(sql)

print(tags)
```

Example output:

```python
{
    "join_count": 0,
    "has_aggregation": True,
    "has_group_by": True,
    "has_having": False,
    "nesting_depth": 0,
    "has_set_operation": False,
    "has_order_by": False,
    "has_limit": False
}
```

#### Generate Tagged Datasets

Generate serialized schemas and SQL structure tags for both Spider development and training splits.

```bash
# Generate both splits
.venv/bin/python -m scripts.prepare_data --split all

# Generate development split only
.venv/bin/python -m scripts.prepare_data --split dev

# Generate training split only
.venv/bin/python -m scripts.prepare_data --split train
```

Output files:

| Split | Examples | Output |
| --- | ---: | --- |
| Dev | 1,034 | `data/processed/dev_tagged.jsonl` |
| Train | 8,659 | `data/processed/train_tagged.jsonl` |

Each record contains:

- `id`: Shared example ID (e.g., `dev_0000`, `train_0000`)
- `db_id`: Database identifier
- `question`: Natural language question
- `gold_sql`: Reference SQL query
- `serialized_schema`: Database schema in text format
- `structure_tags`: Extracted SQL structural features
- `parse_error`: SQL parsing error information, if any

Example IDs are consistent with the Spider loader and can be used to match tagged examples with model predictions and evaluation results.

#### Evaluation

Scores a run's `predictions.jsonl` (the shared format: one line per example with
`id, db_id, question, system, run_id, status, pred_sql, raw_output, intermediate,
attempts, latency_ms`) and prints EM, EX and VAL overall and by Spider hardness.

- **EM**: official exact set match from
  [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval), values ignored.
- **EX**: official execution match. The queries run through our read-only `sql_runner`,
  because the official executor would let a predicted `DROP TABLE` change Spider.
- **VAL**: the prediction runs without error.

The official code is vendored in `text2sql/vendor/test_suite_sql_eval/`, pinned to one
commit (see its README).

```bash
.venv/bin/python scripts/evaluate.py runs/<run_id>
.venv/bin/python scripts/evaluate.py runs/<run_a> runs/<run_b>   # adds a comparison table
```

Results go to `runs/<run_id>/eval/`: `metrics.json`, `metrics.md`, `per_example.jsonl`
(with gold SQL, for failure labeling), and `pred.txt`/`gold.txt` in the official
script's format for cross-checking.

A file with a missing, duplicate or unknown `id`, a bad field, `pred_sql: ""`, or a
`db_id` that doesn't match Spider is rejected with every problem listed. Pass
`--partial` for smoke tests that cover only some examples. Pass `--db-dir` to point at
the test-suite databases and get test-suite accuracy.

Evaluator sanity check (gold should score 100%, and each broken case scores what it
should):

```bash
.venv/bin/python scripts/make_sanity_runs.py
.venv/bin/python scripts/evaluate.py runs/sanity-gold_<date>_a runs/sanity-broken_<date>_a
```

#### Heuristic baseline

A rule-based system (`text2sql/heuristic.py`, CPU only, no training) that gives the lower
bound for every model. It links question words to columns, tables and cell values, joins
the linked tables along foreign keys, and picks the query shape from cue words ("how
many" → COUNT, "each" → GROUP BY, "with the most" → ORDER BY … LIMIT 1, "older than 40" →
WHERE, "without any" → NOT IN). It runs through the same script as the models, so its
output is in the shared format:

```bash
.venv/bin/python scripts/run_inference.py --system heuristic --split dev --limit 0   # 0 = whole split, ~1 s
.venv/bin/python scripts/evaluate.py runs/heuristic_<date>_a
```

#### BiLSTM baseline

The classical baseline (`text2sql/bilstm.py`): a seq2seq model with a bidirectional LSTM
encoder and an LSTM decoder with attention and a copy mechanism, trained from scratch on
Spider's train split. The input is `question <sep> serialize_schema(entry)`, the same
schema text the other models get. The copy mechanism lets it write table, column and value
names it never saw in training, which matters because dev databases are unseen. It is a
reference point, not a tuned system.

- Small enough for a CPU or a laptop GPU (CUDA or Apple MPS are picked automatically).
- About 5% of the train databases are held out to pick the best epoch (early stopping); dev
  is never used for training or model selection.
- Decoding is greedy. Checkpoints go to `models/` (git-ignored).

```bash
uv pip install --python .venv/bin/python -e '.[bilstm]'   # torch (see the GPU note below)
.venv/bin/python scripts/train_bilstm.py                   # ~1 min/epoch on an RTX 3050
.venv/bin/python scripts/run_inference.py --system bilstm --split dev --limit 0
.venv/bin/python scripts/evaluate.py runs/bilstm_<date>_a
```

`scripts/train_bilstm.py --help` lists every setting (epochs, sizes, learning rate, ...).
`--limit 500 --epochs 2` is a quick smoke test.

#### Inference

`scripts/run_inference.py` runs Mistral-7B (through Ollama) or FLAN-T5 on the first N examples of a split and saves `runs/<run_id>/predictions.jsonl` and `run.json`. Run the two models one after the other (Windows PowerShell):

```powershell
python -m uv pip install --python .venv\Scripts\python.exe -e ".[infer]"
# On an NVIDIA GPU, replace the CPU-only torch that pip installs:
python -m uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124 --reinstall-package torch
.venv\Scripts\python.exe scripts\run_inference.py --system mistral7b-base --limit 20
.venv\Scripts\python.exe scripts\run_inference.py --system flant5 --limit 20
.venv\Scripts\python.exe scripts\evaluate.py --partial runs\mistral7b-base_<date>_a runs\flant5_<date>_a
```
