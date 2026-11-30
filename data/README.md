# DATA

The data is not stored in git: Spider is about 1 GB. Two scripts recreate this folder.

| Path | What | How to get it |
| --- | --- | --- |
| `data/spider/` | Spider 1.0 ([Yu et al., 2018](https://yale-lily.github.io/spider)): `train_spider.json` + `train_others.json` (8,659 train questions), `dev.json` (1,034), `tables.json` (schemas), `database/<db_id>/<db_id>.sqlite` (166 SQLite databases: 146 train + 20 dev) | `python scripts/download_spider.py` |
| `data/processed/dev_tagged.jsonl`, `train_tagged.jsonl` | each question with its serialized schema and the structure tags of its gold SQL (joins, aggregation, GROUP BY, HAVING, nesting, set operations, ORDER BY, LIMIT) | `python -m scripts.prepare_data --split all` |

## Splits and preprocessing

- **Train**, 8,659 questions over 146 databases. It trains the BiLSTM and the QLoRA adapter. 5% of the train databases are held out to pick the BiLSTM's best epoch.
- **Dev**, 1,034 questions over 20 databases. It is the shared evaluation set, and none of its databases appear in training.
- **Example ids:** `dev_0042` is row 42 of `dev.json`. Every prediction file uses these ids (`text2sql/spider.py`).
- **Schema serialization** (`text2sql/schema_serializer.py`): tables, columns, types, primary and foreign keys as text, the same for every model. FLAN-T5 uses its model card's compact format.
- **Structure tags** (`text2sql/sql_tagger.py`, sqlglot): the per-structure results in RQ1–RQ3 are grouped by these tags.
- **TRC subset** (`reports/trc_subset/`): the 259 dev questions the TRC language can express, chosen from gold SQL before any TRC run and frozen with a sha256.
- **Gold TRC** (`reports/trc_gold/`): hand-written TRC for all 259 subset questions, checked to match gold SQL on EX and EM.

Model outputs (`runs/`) are not in git either. The committed `reports/demo/predictions.jsonl` holds every system's prediction and score for each dev question.
