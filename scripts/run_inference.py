"""Run one model over the first N examples of a Spider split and write a run folder.

Usage:
    python scripts/run_inference.py --system mistral7b-base --split dev --limit 20
    python scripts/run_inference.py --system flant5 --split dev --limit 20
    python scripts/run_inference.py --system heuristic --split dev --limit 0   # whole split, CPU only
    python scripts/run_inference.py --system bilstm --split dev --limit 0      # after scripts/train_bilstm.py

Writes runs/<system>_<date>_<suffix>/predictions.jsonl and run.json, then score with:
    python scripts/evaluate.py --partial runs/<run_id>

mistral7b-base needs Ollama running with the "mistral" model pulled.
flant5 needs the optional extra:  uv pip install -e ".[infer]"
bilstm needs a checkpoint from scripts/train_bilstm.py and:  uv pip install -e ".[bilstm]"
Run the two systems one after the other, not at the same time (they share RAM and GPU).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from text2sql.inference import make_backend, run_inference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", required=True, choices=["mistral7b-base", "mistral7b-qlora", "flant5", "heuristic", "bilstm"])
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--limit", type=int, default=20, help="first N examples, in order (default 20; 0 = the whole split)")
    parser.add_argument("--suffix", default="a", help="last part of the run_id (default a)")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--ollama-model", default="mistral", help="model name in Ollama (mistral7b-base only)")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per Ollama request (mistral7b-base only)")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/bilstm/bilstm.pt"), help="trained model (bilstm only)")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (bilstm only; default: best available)")

    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="trained LoRA adapter directory (mistral7b-qlora only)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="maximum generated tokens (mistral7b-qlora only)",
    )

    args = parser.parse_args()

    options = {}
    if args.system == "mistral7b-base":
        options = {"model": args.ollama_model, "timeout_s": args.timeout}
    elif args.system == "bilstm":
        options = {"checkpoint": args.checkpoint, "device": args.device}

    elif args.system == "mistral7b-qlora":
        if args.adapter is None:
            parser.error("--adapter is required for mistral7b-qlora")

        if args.max_new_tokens <= 0:
            parser.error("--max-new-tokens must be positive")

        options = {
            "adapter": args.adapter,
            "max_new_tokens": args.max_new_tokens,
        }

    backend = make_backend(args.system, **options)
    result = run_inference(args.system, backend, args.split, args.limit or None, args.suffix, args.runs_dir)

    stats = result["stats"]
    print(f"\nwrote {result['run_dir']}")
    print(f"statuses: {stats['status_counts']}")
    print(f"mean seconds/example: {stats['mean_seconds']:.2f}")
    if stats["mean_seconds_after_first"] is not None:
        print(f"mean seconds/example without the first (model load): {stats['mean_seconds_after_first']:.2f}")
    print(f"median seconds/example: {stats['median_seconds']:.2f}")
    print(f"score it:  python scripts/evaluate.py --partial {result['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
