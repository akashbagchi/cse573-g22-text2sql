# cse573-g22-text2sql

Repository for Group 22's CSE573 Semantic Web Mining Project: **Failure-Aware Text2SQL: Fine-Tuning and Tuple Relational Calculus for Improved SQL Generation**. Akshaya Nadathur, Akash Bagchi, Bruce Dong, Darren Ferrao.

The project answers three questions on Spider:
- **RQ1:** how classical and modern Text-to-SQL systems fail, broken down by SQL structure.
- **RQ2:** which failure categories QLoRA fine-tuning fixes.
- **RQ3:** whether a Tuple Relational Calculus (TRC) intermediate step beats direct SQL generation.

## Repository layout

| Part | Where | What |
| --- | --- | --- |
| **CODE** | `text2sql/` | the library: data loading, SQL runner, evaluator, failure labeler, the heuristic / BiLSTM / FLAN-T5 / Mistral / QLoRA backends, the TRC language (`text2sql/trc/`) and pipeline, the RQ analyses |
| | `scripts/` | command-line entry points: download, prepare, train, run inference, evaluate, analyses, figures |
| | `app/` | the demo app (`app/streamlit_app.py`) |
| | `text2sql/notebooks/` | the QLoRA training and inference notebooks (Colab) |
| | `tests/` | unit and end-to-end tests (`pytest`) |
| **DATA** | `data/` | Spider and the tagged splits; not in git, recreated by two scripts (see [`data/README.md`](data/README.md)) |
| | `reports/trc_subset/`, `reports/trc_gold/` | the frozen TRC subset and the hand-written gold TRC |
| **EVALUATIONS** | `reports/rq1/`, `reports/rq2/`, `reports/rq3/` | tables, metrics, hand checks and written findings for each research question |
| | `reports/demo/predictions.jsonl` | every system's prediction and score for each dev question |
| | `reports/figures/` | the result charts (PNG) |
| | `experiments/` | QLoRA pilot and full-training logs, configs and the base-vs-QLoRA comparison |
| | `docs/` | the TRC language spec and the TRC prompt development notes |

## Results at a glance

| System (Spider dev) | EX | EM | VAL |
| --- | --: | --: | --: |
| Heuristic (rules) | 46.7 | 39.7 | 100.0 |
| BiLSTM seq2seq | 7.2 | 4.2 | 28.2 |
| FLAN-T5 (text-to-SQL checkpoint) | 50.4 | 48.4 | 63.2 |
| Mistral-7B, zero-shot (Ollama) | 55.3 | 27.3 | 81.8 |
| Mistral-7B base, 4-bit (HF) | 58.1 | 30.7 | 84.8 |
| Mistral-7B + QLoRA | 75.0 | 70.2 | 90.7 |

On the 244 held-out TRC questions, Mistral-7B scores 65.6% EX with zero-shot direct SQL, 60.7% with 8-shot direct SQL, 48.4% with TRC → SQL (63.5% of TRCs pass the gates) and 78.7% with QLoRA. The findings are in `reports/rq*/findings.md` and the charts in `reports/figures/`.

The steps below follow the order needed to reproduce these results: **setup → prepare data → run systems → evaluate → analyses**. To just explore the results, skip to [Demo](#demo).

## 1. Setup

1. Create the venv and install packages:

```bash
uv venv --clear --python 3.12 .venv
# macOS/Linux:
uv pip install --python .venv/bin/python -e '.[download, dev]'
```

2. Download the Spider dataset:

```bash
.venv/bin/python scripts/download_spider.py
```

3. (Optional) Run the tests to verify the SQL runner works and the Spider gold dataset is correctly loaded:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_gold.py
```

## 2. Prepare data

### Tagged datasets

Generate serialized schemas and SQL structure tags for the Spider dev and train splits. The evaluator needs these for the by-structure metrics.

```bash
# Generate both splits
.venv/bin/python -m scripts.prepare_data --split all

# Generate development split only
.venv/bin/python -m scripts.prepare_data --split dev

# Generate training split only
.venv/bin/python -m scripts.prepare_data --split train
```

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

### TRC subset

`scripts/select_trc_subset.py` picks the dev queries the TRC pipeline is meant to handle, using only the gold SQL, and freezes their ids in `reports/trc_subset/dev_trc_subset.json` (tracked in git). A query is in scope when its structure tags show no aggregation, GROUP BY, HAVING, ORDER BY, LIMIT or set operation, nesting depth is at most 1, every subquery is a positive `IN (SELECT ...)` or `EXISTS`, joins are inner joins, the SELECT list holds only columns, and conditions use no arithmetic, functions or `IS NULL`. The rule is in `text2sql/trc_subset.py`.

```bash
.venv/bin/python scripts/select_trc_subset.py           # write it (once, before any TRC inference)
.venv/bin/python scripts/select_trc_subset.py --check   # confirm it still matches
```

The file holds the ids, each query's question, gold SQL, hardness and structure, the reasons every other query was left out, and a sha256 of the ids. Running the script again does not rewrite the file. If the ids would change, it stops with exit code 1 unless you pass `--force`.

The current dev subset has 259 of 1,034 queries (73 easy, 160 medium, 18 hard, 8 extra; 102 with JOINs). None are nested: every nested dev query uses either NOT IN (¬∃, out of scope) or aggregation.

### Gold TRC set

`reports/trc_gold/gold_trc.jsonl` has hand-written TRC (see `docs/trc_spec.md`) for every distinct gold query in the TRC subset: 138 lines covering all 259 subset ids across 20 databases. Paraphrased questions that share a gold query share a line (`covers`). The TRC is written the way a model should write it: free variables for the projected relations, `EXISTS` for relations that are only tested for existence, links along foreign keys, and values as gold has them.

```bash
.venv/bin/python scripts/check_gold_trc.py   # compile all lines, require EX = EM = 1 vs gold for every id
```

All 138 lines pass G1–G3, and their translations match gold on EX and EM for all 259 ids. The check writes `reports/trc_gold/check.json`; `tests/test_trc_gold.py` runs the same check.

- **Translator tests:** the check above is the translator's acceptance test.
- **Few-shot pool:** use `fewshot_pool(load_gold_trc(), exclude_db=db_id)` from `text2sql/trc_gold.py`. It skips the 8 lines marked `fewshot_ok: false`, where gold disagrees with its question (for example a lowercase literal that matches no rows, or a column the question asks for that gold leaves out; `note` says which). It also skips the question's own database. The dev subset is the evaluation set, so examples from the same database would leak its schema, and the ids used should be reported.
- Each line's `features` gives its relation count, `EXISTS` depth (91 lines at depth 0, 45 at 1, 2 at 2), and whether it uses DISTINCT, OR, LIKE, BETWEEN or `!=`, for picking varied examples.

## 3. Run systems

Every system writes `runs/<run_id>/predictions.jsonl` and `run.json` in the shared prediction format.

### Heuristic baseline

A rule-based system (`text2sql/heuristic.py`, CPU only, no training) that gives the lower
bound for every model. It links question words to columns, tables and cell values, joins
the linked tables along foreign keys, and picks the query shape from cue words ("how
many" → COUNT, "each" → GROUP BY, "with the most" → ORDER BY … LIMIT 1, "older than 40" →
WHERE, "without any" → NOT IN). It runs through the same script as the models:

```bash
.venv/bin/python scripts/run_inference.py --system heuristic --split dev --limit 0   # 0 = whole split, ~1 s
```

### BiLSTM baseline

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
uv pip install --python .venv/bin/python -e '.[bilstm]'   # torch (see the GPU note under FLAN-T5 and Mistral-7B)
.venv/bin/python scripts/train_bilstm.py                   # ~1 min/epoch on an RTX 3050
.venv/bin/python scripts/run_inference.py --system bilstm --split dev --limit 0
```

`scripts/train_bilstm.py --help` lists every setting (epochs, sizes, learning rate, ...).
`--limit 500 --epochs 2` is a quick smoke test.

### FLAN-T5 and Mistral-7B

`scripts/run_inference.py` runs Mistral-7B (through Ollama) or FLAN-T5 on the first N examples of a split. Run the two models one after the other (Windows PowerShell):

```powershell
python -m uv pip install --python .venv\Scripts\python.exe -e ".[infer]"
# On an NVIDIA GPU, replace the CPU-only torch that pip installs:
python -m uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124 --reinstall-package torch
.venv\Scripts\python.exe scripts\run_inference.py --system mistral7b-base --limit 20
.venv\Scripts\python.exe scripts\run_inference.py --system flant5 --limit 20
```

### Mistral-7B + QLoRA

A QLoRA adapter for Mistral-7B-Instruct-v0.3 (4-bit NF4, rank 16, 2 epochs on all of Spider train). The training config, logs and pilot are in `experiments/qlora_full` and `experiments/qlora_pilot`, the training and inference notebooks (Colab) in `text2sql/notebooks/`, and the `mistral7b-qlora` backend in `text2sql/inference.py`.

The base and QLoRA predictions for all 1,034 dev queries are saved in `experiments/analysis/paired_transitions.jsonl`. Both come from the same Hugging Face pipeline and prompt; only the adapter differs.

### Text → TRC → SQL pipeline

`scripts/run_trc_inference.py` runs Text → TRC → SQL with Mistral-7B through Ollama over the frozen subset. The prompt is `trc_v2` in `text2sql/trc_pipeline.py`. Each question is shown 8 gold TRC examples from other databases, picked by `features`. The TRC goes through gates G1–G3, the translator, and G4 (execution), with one repair retry on a gate failure. The TRC and every try go in `intermediate`, and the try count in `attempts`.

`scripts/run_fewshot_direct.py` is the matched control. It runs direct SQL with the same model, showing each question the same 8 examples as its TRC prompt (the TRC run's `fewshot_ids`), written as gold SQL. Both scripts need Ollama running with `mistral` pulled.

```bash
.venv/bin/python scripts/run_trc_inference.py --suffix full                     # all 259 subset ids
.venv/bin/python scripts/run_trc_inference.py --limit 15 --suffix dry           # a quick try
.venv/bin/python scripts/run_fewshot_direct.py --shots-from runs/mistral7b-trc_<date>_full --suffix subset259
```

`docs/trc_prompt_development.md` explains how the prompt was developed. The first 15 subset ids were used for that, so they are not held out. `scripts/analyze_trc_run.py` and `scripts/compare_fewshot.py` are read-only cross-checks of the same runs.

## 4. Evaluate

### Full-dev evaluation

`scripts/evaluate.py` scores a run's `predictions.jsonl` and reports EM, EX, and VAL overall, by Spider hardness, and by SQL structure.

- **EM**: official exact set match from [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval), values ignored.
- **EX**: official execution match using the read-only `sql_runner`.
- **VAL**: the prediction runs without error.

The official evaluation code is vendored in `text2sql/vendor/test_suite_sql_eval/`.

```bash
# Evaluate a single run
.venv/bin/python scripts/evaluate.py runs/<run_id>

# Compare multiple runs
.venv/bin/python scripts/evaluate.py runs/heuristic_<date>_a runs/bilstm_<date>_a

# Partial runs (e.g. --limit 20, or the few-shot control on the TRC subset)
.venv/bin/python scripts/evaluate.py --partial runs/mistral7b-base_<date>_a runs/flant5_<date>_a
.venv/bin/python scripts/evaluate.py --partial runs/mistral7b-fewshot_<date>_subset259
```

Invalid prediction records are rejected. Use `--partial` for incomplete runs or `--db-dir` to specify test-suite databases.

#### Accuracy by SQL structure

Reports EM, EX, and VAL across 11 SQL structure categories using `text2sql/structure_metrics.py`.

| Category       | Description                          |
| -------------- | ------------------------------------ |
| Simple         | No tracked structural features       |
| JOIN           | At least one JOIN                    |
| Multiple JOINs | Two or more JOINs                    |
| Aggregation    | Contains aggregate functions         |
| GROUP BY       | Contains GROUP BY                    |
| HAVING         | Contains HAVING                      |
| Nested Query   | Nesting depth >= 1                   |
| Deep Nesting   | Nesting depth >= 2                   |
| Set Operations | UNION, INTERSECT, or EXCEPT          |
| ORDER BY       | Contains ORDER BY                    |
| LIMIT          | Contains LIMIT                       |

The evaluator loads tags from `data/processed/` (see [Tagged datasets](#tagged-datasets)) and matches records by example ID, database ID, and gold SQL. If the tagged dataset is missing, evaluation continues with a warning.

Categories may overlap, and empty categories display `N/A`. Structure coverage tracks matched, unmatched, and untagged examples.

#### Automatic failure labeling

The failure labeler (`text2sql/failure_labeler.py`) analyzes predictions with `EX = 0` using execution results and SQLGlot-based structural comparisons.

| Failure Label            | Description                        |
| ------------------------ | ---------------------------------- |
| `no_sql`                 | Missing or empty SQL               |
| `syntax_error`           | SQL syntax or parsing error        |
| `execution_error`        | SQL execution failed               |
| `execution_timeout`      | Execution timed out                |
| `hallucinated_table`     | Nonexistent table                  |
| `hallucinated_column`    | Nonexistent column                 |
| `join_mismatch`          | Different JOIN counts              |
| `aggregation_mismatch`   | Different aggregation usage        |
| `group_by_mismatch`      | Different GROUP BY usage           |
| `having_mismatch`        | Different HAVING usage             |
| `nesting_mismatch`       | Different nesting depths           |
| `set_operation_mismatch` | Different set operation presence   |
| `order_by_mismatch`      | Different ORDER BY usage           |
| `limit_mismatch`         | Different LIMIT usage              |
| `manual_review`          | Unable to reliably classify        |

Failed predictions may receive multiple labels. Correct predictions (`EX = 1`) are excluded.

The report includes failure rates, labeling coverage, label distributions, and manual review cases. Structural labels describe observed differences rather than definitive root causes.

#### Evaluation outputs

Results are saved to `runs/<run_id>/eval/`:

| File                  | Description                                |
| --------------------- | ------------------------------------------ |
| `metrics.json`        | Evaluation metrics and failure summary     |
| `metrics.md`          | Human-readable evaluation report           |
| `per_example.jsonl`   | Per-example scores and SQL execution data  |
| `failure_report.json` | Detailed failure labels and statistics     |
| `manual_review.jsonl` | Predictions requiring manual review        |
| `pred.txt`            | Predictions in official evaluator format   |
| `gold.txt`            | Gold SQL in official evaluator format      |

Multiple runs produce overall performance and execution accuracy comparisons by hardness.

#### Evaluator sanity checks

Generate and evaluate gold and deliberately broken predictions:

```bash
.venv/bin/python scripts/make_sanity_runs.py --split dev

.venv/bin/python scripts/evaluate.py \
    runs/sanity-gold_<date>_a \
    runs/sanity-broken_<date>_a
```

Replace `<date>` with the generated run date. Gold predictions should achieve 100% accuracy, while broken predictions should receive appropriate failure labels or be sent to manual review.

### TRC subset evaluation

`scripts/evaluate_trc.py` scores TRC runs and direct-SQL runs on the TRC subset only, using the same denominator for both:

```bash
.venv/bin/python scripts/evaluate_trc.py runs/mistral7b-trc_<date>_full runs/mistral7b-base_<date>_full \
    runs/mistral7b-fewshot_<date>_subset259 --fallback runs/mistral7b-base_<date>_full
```

- The denominator is the whole subset. A query that fails any gate scores 0 on EM and EX and counts as invalid (VAL 0).
- **COV** is the share of the subset that passed every gate.
- Failures are reported per gate (G1 parse, G2 schema, G3 scope / nesting, G4 execute), both for the final try and for the first try. Model errors, timeouts and empty replies get their own rows.
- Repair successes (the first try failed and the retry passed) are counted separately. EM, EX and VAL are also reported without them.
- `--fallback` adds a secondary number where gate failures use the direct-SQL run's predictions. The headline numbers never include it.
- A full-dev direct run is cut down to the subset. A run that is missing subset ids is rejected unless you pass `--partial`.

Results go to `<run>/eval_trc/` (`metrics.json`, `metrics.md`, `per_example.jsonl`). In a TRC prediction line, `status` is `"gate_failed"` when a gate stopped the final try. `intermediate` is `{"trc": ..., "gate_failed": null | "parse" | "schema" | "scope" | "nesting" | "execute", "tries": [{"trc", "gate_failed", "error"}, ...]}`, and `attempts` is 1 or 2. The module docstring of `text2sql/trc_evaluation.py` has the full contract.

## 5. Analyses

### RQ1: failure analysis

`scripts/rq1_analysis.py` compares how the systems fail. It reads each scored run's `eval/per_example.jsonl` (score the run with `scripts/evaluate.py` first) and assigns every failed query (EX = 0) the proposal's failure categories. It then crosses those categories with the gold query's SQL structure.

```bash
.venv/bin/python scripts/rq1_analysis.py heuristic=runs/heuristic_<date>_a bilstm=runs/bilstm_<date>_a \
    flant5=runs/flant5_<date>_full mistral7b=runs/mistral7b-base_<date>_full
```

| Category | Assigned when |
| --- | --- |
| Syntax / execution | no SQL, syntax error, execution error or timeout (for example `ambiguous column name`) |
| Schema hallucination | a table, or a column that exists nowhere in the database |
| Schema linking | real tables or columns, but the wrong ones: a wrong table, a wrong or missing selected column, or a real column on a table that lacks it |
| Join | a different number of JOINs, or joins on other key columns |
| Nested / set op | a different nesting depth or set operation |
| Aggregation / grouping | different aggregates, GROUP BY or HAVING, or grouping by other columns |
| Condition | same tables and columns, but different WHERE / HAVING values, operators or AND/OR |
| ORDER BY / LIMIT / DISTINCT | sort key or direction, LIMIT presence or value, or DISTINCT differs |
| Unexplained | none of the above; the query has to be read |

The structural labels come from the shared failure labeler; the rest are detected in `text2sql/rq1_analysis.py`. A failure can fall in several categories. The **primary** category picks one per failure, so a table can add up to 100%. Errors come first, then structural causes, then content: a missing JOIN also changes the tables used, so it counts as a join failure, not schema linking.

Output goes to `reports/rq1/`:

| File | Contents |
| --- | --- |
| `rq1_tables.md` | EX by structure, category shares per system, why queries did not run, and category × structure per system |
| `rq1_metrics.json` | the same numbers |
| `failures.jsonl` | every failure with its labels and categories |
| `review_sample.jsonl` | three random failures per system and primary category |
| `hand_check.md` | the hand-checked verdicts for that sample (`hand_check.jsonl` for code) |
| `findings.md` | the written RQ1 findings (hand-written, not generated) |

### RQ2: base vs QLoRA

`scripts/rq2_analysis.py` re-scores both sides of `experiments/analysis/paired_transitions.jsonl` (see [Mistral-7B + QLoRA](#mistral-7b--qlora)) with the shared evaluator, checking each score against the file, and writes `reports/rq2/`:

```bash
.venv/bin/python scripts/rq2_analysis.py
```

| File | Contents |
| --- | --- |
| `rq2_tables.md` | EM/EX/VAL, paired transitions (fixed / broken) with McNemar p, fix rate by the base failure's RQ1 category, categories before and after, by structure, by hardness |
| `rq2_metrics.json` | the same numbers |
| `per_query.jsonl` | each query's base / QLoRA EX and primary failure category |
| `review_sample.jsonl`, `hand_check.md` | 12 fixed and 12 broken queries, hand-checked |
| `findings.md` | the written result |

### RQ3: direct SQL vs TRC

`scripts/rq3_analysis.py` compares a direct-SQL run, a TRC run and, optionally, the matched 8-shot control, all from the same model, on the frozen TRC subset. Score them with `scripts/evaluate_trc.py` first (see [TRC subset evaluation](#trc-subset-evaluation)):

```bash
.venv/bin/python scripts/rq3_analysis.py --trc runs/mistral7b-trc_<date>_full --direct runs/mistral7b-base_<date>_full \
    --fewshot runs/mistral7b-fewshot_<date>_subset259
```

With `--fewshot`, the tables end with the matched control: zero-shot, 8-shot and TRC side by side, and paired EX tests (TRC vs 8-shot, both overall and on gate-passing queries, and 8-shot vs zero-shot). The script checks that the 8-shot run used the TRC run's examples on every query.

The first 15 subset ids were used to develop the TRC prompt (`docs/trc_prompt_development.md`), so `reports/rq3/rq3_tables.md` reports three groups:
- the 244 held-out ids first (the numbers to report);
- all 259 ids;
- the 15 development ids, headline and paired rows only.

`--dev-ids` changes how many leading ids count as development ids. For each group the tables contain:
- EM / EX / VAL / COV, with TRC without repair successes and with fallback as secondary rows;
- a paired comparison on the same queries with an exact McNemar test, both for all queries in the group and for the ones that passed every gate;
- results by gold structure;
- per-gate failures and repair successes;
- the kind of mistake behind each gate failure (commas for AND, SQL inside TRC, an attribute on the wrong relation, ...);
- both systems' RQ1 failure categories.

`gate_failures.jsonl` and `disagreements.jsonl` list the individual queries. `hand_check.md` reads the 35 gate-passing queries where only one system is right, and `findings.md` is the written result.

## Demo

```bash
uv pip install --python .venv/bin/python -e '.[demo]'
.venv/bin/streamlit run app/streamlit_app.py        # Windows: .venv\Scripts\streamlit run app\streamlit_app.py
```

The app has four pages:
- **Question explorer:** every system's SQL for any dev question side by side, with result rows, failure category and, on the TRC subset, each TRC try and the gate that stopped it.
- **Ask a new question:** live answers. The heuristic always answers; Mistral direct SQL and Text → TRC → SQL answer when Ollama is serving `mistral`.
- **TRC playground:** edit TRC and watch gates G1–G4 and the translation.
- **Results dashboard:** interactive RQ1–RQ3 charts.

It works offline once Spider is downloaded. To rebuild its data and the figures after new runs:

```bash
.venv/bin/python scripts/build_demo_data.py   # reports/demo/predictions.jsonl (needs the scored runs/)
.venv/bin/python scripts/make_figures.py      # reports/figures/*.png
```

## Library usage

### SQL runner

```py
from text2sql.spider import load_examples, load_schemas, db_path
from text2sql.sql_runner import run_query

dev = load_examples("dev")          # e.id, e.db_id, e.question, e.gold_sql
schemas = load_schemas()            # schemas["pets_1"].tables, .foreign_keys

result = run_query(db_path(dev[0].db_id), some_sql)
result.status                       # "ok", "error" or "timeout"
result.rows, result.error           # the rows, or why it failed
```

### Schema serialization

Converts Spider database schemas into a consistent text format for model input, including tables, columns, data types, primary keys, and foreign keys.

```python
from text2sql.spider import load_schemas
from text2sql.schema_serializer import serialize_schema

schemas = load_schemas()
schema_text = serialize_schema(schemas["concert_singer"])

print(schema_text)
```

### SQL structure tagging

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
