# cse573-g22-text2sql

Code for Group 22's CSE573 project, **Failure-Aware Text2SQL: Fine-Tuning and Tuple Relational Calculus for Improved SQL Generation** (Akshaya Nadathur, Akash Bagchi, Bruce Dong, Darren Ferrao). It runs several Text-to-SQL systems on Spider, scores them, and produces the analyses for the three research questions: failure analysis (RQ1), base vs QLoRA (RQ2) and direct SQL vs Text → TRC → SQL (RQ3).

## Repository layout

| Path | Contents |
| --- | --- |
| `text2sql/` | the library: Spider loading, SQL runner, evaluator, failure labeler, system backends, TRC language and pipeline, RQ analyses |
| `text2sql/notebooks/` | QLoRA training and inference notebooks (Colab) |
| `scripts/` | command-line entry points (every step below) |
| `app/` | Streamlit demo app |
| `tests/` | `pytest` suite |
| `data/` | Spider and the tagged splits, not in git (see [`data/README.md`](data/README.md)) |
| `reports/` | frozen TRC subset and gold TRC, RQ1–RQ3 outputs, demo data, figures |
| `experiments/` | QLoRA training configs and logs, base vs QLoRA predictions |
| `docs/` | TRC language spec and prompt development notes |
| `runs/` | model outputs, not in git (created by the steps below) |

## Requirements

- Python 3.12 (3.10+ works) and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) with `mistral` pulled (`ollama pull mistral`), for the Mistral-7B and TRC runs
- Optional: a CUDA GPU or Apple MPS for FLAN-T5 and BiLSTM (both also run on CPU)
- Optional: Google Colab with a GPU, to retrain the QLoRA adapter

Optional dependency groups in `pyproject.toml`:

| Extra | For |
| --- | --- |
| `download` | downloading Spider |
| `dev` | tests |
| `infer` | FLAN-T5 (`transformers`, `torch`) |
| `bilstm` | BiLSTM training and inference (`torch`) |
| `demo` | the demo app and figures |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[download,dev]'

.venv/bin/python scripts/download_spider.py          # Spider into data/spider/ (~1 GB)
.venv/bin/python -m scripts.prepare_data --split all # data/processed/{dev,train}_tagged.jsonl

# Optional checks
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_gold.py
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

**GPU torch:** pip installs a CPU-only `torch` on Windows. For an NVIDIA GPU, reinstall it after installing `infer` or `bilstm`:

```bash
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124 --reinstall-package torch
```

The TRC subset (`reports/trc_subset/`) and gold TRC (`reports/trc_gold/`) are committed. To confirm they are intact:

```bash
.venv/bin/python scripts/select_trc_subset.py --check
.venv/bin/python scripts/check_gold_trc.py
```

## Reproducing the results

Each run writes to `runs/<system>_<date>_<suffix>/`. Replace `<date>` and the suffix in the commands below with the folder name the run actually created.

### 1. Run the systems

```bash
# Heuristic baseline (CPU, ~1 s)
.venv/bin/python scripts/run_inference.py --system heuristic --split dev --limit 0

# BiLSTM baseline (needs .[bilstm]; ~1 min/epoch on a laptop GPU)
.venv/bin/python scripts/train_bilstm.py
.venv/bin/python scripts/run_inference.py --system bilstm --split dev --limit 0

# FLAN-T5 (needs .[infer]) and Mistral-7B zero-shot (needs Ollama)
.venv/bin/python scripts/run_inference.py --system flant5 --split dev --limit 0 --suffix full
.venv/bin/python scripts/run_inference.py --system mistral7b-base --split dev --limit 0 --suffix full

# Text -> TRC -> SQL on the TRC subset, then the matched 8-shot direct-SQL control (need Ollama)
.venv/bin/python scripts/run_trc_inference.py --suffix full
.venv/bin/python scripts/run_fewshot_direct.py --shots-from runs/mistral7b-trc_<date>_full --suffix subset259
```

`--limit 0` runs the whole split; a small `--limit` (e.g. 20) is a quick smoke test. `scripts/train_bilstm.py --help` lists the training settings.

**QLoRA:** the adapter is trained and run in the Colab notebooks in `text2sql/notebooks/` (config and logs in `experiments/qlora_full/`). Its predictions, together with the matching base-model predictions, are committed in `experiments/analysis/paired_transitions.jsonl`, so RQ2 can be rerun without a GPU.

### 2. Evaluate

```bash
# EM / EX / VAL overall, by hardness and by SQL structure, plus failure labels -> runs/<run>/eval/
.venv/bin/python scripts/evaluate.py runs/heuristic_<date>_a runs/bilstm_<date>_a \
    runs/flant5_<date>_full runs/mistral7b-base_<date>_full
.venv/bin/python scripts/evaluate.py --partial runs/mistral7b-fewshot_<date>_subset259

# TRC-subset scoring (same denominator for TRC and direct SQL) -> runs/<run>/eval_trc/
.venv/bin/python scripts/evaluate_trc.py runs/mistral7b-trc_<date>_full runs/mistral7b-base_<date>_full \
    runs/mistral7b-fewshot_<date>_subset259 --fallback runs/mistral7b-base_<date>_full
```

Use `--partial` for runs that don't cover the whole split. To sanity-check the evaluator, `scripts/make_sanity_runs.py --split dev` creates a gold run (should score 100%) and a deliberately broken run to score the same way.

### 3. Analyses

```bash
# RQ1 -> reports/rq1/
.venv/bin/python scripts/rq1_analysis.py heuristic=runs/heuristic_<date>_a bilstm=runs/bilstm_<date>_a \
    flant5=runs/flant5_<date>_full mistral7b=runs/mistral7b-base_<date>_full

# RQ2 -> reports/rq2/ (reads experiments/analysis/paired_transitions.jsonl)
.venv/bin/python scripts/rq2_analysis.py

# RQ3 -> reports/rq3/
.venv/bin/python scripts/rq3_analysis.py --trc runs/mistral7b-trc_<date>_full \
    --direct runs/mistral7b-base_<date>_full --fewshot runs/mistral7b-fewshot_<date>_subset259
```

### 4. Figures and demo data

```bash
uv pip install --python .venv/bin/python -e '.[demo]'
.venv/bin/python scripts/build_demo_data.py   # reports/demo/predictions.jsonl
.venv/bin/python scripts/make_figures.py      # reports/figures/*.png
```

### Expected numbers (Spider dev)

| System | EX | EM | VAL |
| --- | --: | --: | --: |
| Heuristic | 46.7 | 39.7 | 100.0 |
| BiLSTM | 7.2 | 4.2 | 28.2 |
| FLAN-T5 | 50.4 | 48.4 | 63.2 |
| Mistral-7B zero-shot (Ollama) | 55.3 | 27.3 | 81.8 |
| Mistral-7B base, 4-bit (HF) | 58.1 | 30.7 | 84.8 |
| Mistral-7B + QLoRA | 75.0 | 70.2 | 90.7 |

LLM outputs can vary slightly between machines and Ollama versions.

## Demo app

```bash
uv pip install --python .venv/bin/python -e '.[demo]'
.venv/bin/streamlit run app/streamlit_app.py
```

The app works offline from the committed `reports/demo/predictions.jsonl` once Spider is downloaded. The "Ask a new question" page needs Ollama serving `mistral` for the LLM answers.
