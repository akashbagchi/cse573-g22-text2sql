"""Train the BiLSTM seq2seq baseline on Spider's train split.

Usage:
    python scripts/train_bilstm.py                       # defaults: 30 epochs max, early stopping
    python scripts/train_bilstm.py --epochs 2 --limit 500  # quick smoke test
    python scripts/train_bilstm.py --device cpu          # force CPU (default: cuda, then mps, then cpu)

Input is `question <sep> serialize_schema(entry)`, the same schema text the other models
get. About 5% of the train databases are held out to pick the best epoch; dev is never
touched here. The best checkpoint goes to models/bilstm/bilstm.pt (or --out), with a
training log next to it. Then run it on dev and score it:

    python scripts/run_inference.py --system bilstm --split dev --limit 0
    python scripts/evaluate.py runs/bilstm_<date>_a

Needs torch:  uv pip install -e ".[bilstm]"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

from text2sql.bilstm import DEFAULT_CHECKPOINT, TrainConfig, train
from text2sql.inference import load_schema_entries
from text2sql.schema_serializer import serialize_schema
from text2sql.spider import load_examples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT, help=f"checkpoint path (default {DEFAULT_CHECKPOINT})")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit", type=int, default=0, help="train on the first N train examples only (0 = all)")
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(getattr(defaults, f.name)), default=getattr(defaults, f.name))
    args = parser.parse_args()

    config = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    entries = load_schema_entries()
    schema_text = {db_id: serialize_schema(entry) for db_id, entry in entries.items()}
    examples = load_examples("train")
    if args.limit:
        examples = examples[: args.limit]
    data = [(e.db_id, e.question, schema_text[e.db_id], e.gold_sql) for e in examples]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".log.jsonl")
    with log_path.open("w", encoding="utf-8") as log_file:

        def log(message: str) -> None:
            print(message, flush=True)
            log_file.write(json.dumps({"message": message}) + "\n")
            log_file.flush()

        log(f"config {json.dumps(asdict(config), sort_keys=True)}")
        summary = train(data, config, args.out, device=args.device, log=log)
        log(f"summary {json.dumps(summary)}")

    best = summary["best"]
    print(f"\nbest epoch {best['epoch']} (validation exact token match {best['val_match']:.3f}) saved to {args.out}")
    print(f"log: {log_path}")
    print("next:  python scripts/run_inference.py --system bilstm --split dev --limit 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
