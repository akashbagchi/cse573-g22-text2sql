"""Collect every system's prediction for each dev question into one file for the demo.

Usage:
    python scripts/build_demo_data.py [--out reports/demo/predictions.jsonl]

runs/ is not in git, so the demo app (app/streamlit_app.py) reads this committed file
instead. One line per dev question:

    id, db_id, question, gold_sql, hardness, structures, in_trc_subset, held_out, gold_trc
    systems: {name: {sql, em, ex, val, exec_error, category, ...}}

Sources (all must already be scored):
    heuristic, bilstm, flant5, mistral7b     runs/<run>/eval/per_example.jsonl (all of dev)
    mistral7b-hf, mistral7b-qlora            experiments/analysis/paired_transitions.jsonl
    mistral7b-8shot, mistral7b-trc           runs/<run>/eval_trc/per_example.jsonl (TRC subset)
The TRC entry also carries the TRC text, every try with its gate and error, and attempts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from text2sql.rq1_analysis import categorize
from text2sql.spider import load_examples, load_schemas
from text2sql.sql_tagger import tag_sql
from text2sql.structure_metrics import get_categories
from text2sql.trc_gold import load_gold_trc

ROOT = Path(__file__).resolve().parents[1]

RUNS = {
    "heuristic": "runs/heuristic_2026-11-29_a",
    "bilstm": "runs/bilstm_2026-11-29_a",
    "flant5": "runs/flant5_2026-11-29_full",
    "mistral7b": "runs/mistral7b-base_2026-11-29_full",
}
TRC_RUN = "runs/mistral7b-trc_2026-11-29_full"
FEWSHOT_RUN = "runs/mistral7b-fewshot_2026-11-29_subset259"
PAIRS = "experiments/analysis/paired_transitions.jsonl"


def jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"{path} not found; score the run first (see README)")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "demo" / "predictions.jsonl")
    args = parser.parse_args()

    examples = load_examples("dev")
    columns = {db: {c.name.lower() for t in s.tables for c in t.columns} for db, s in load_schemas().items()}
    subset = json.loads((ROOT / "reports" / "trc_subset" / "dev_trc_subset.json").read_text(encoding="utf-8"))
    subset_ids, held = set(subset["ids"]), set(subset["ids"][15:])
    gold_trc = {i: g["trc"] for g in load_gold_trc() for i in g["covers"]}

    def entry(row: dict, extra: dict | None = None) -> dict:
        cat = None if row["ex"] else categorize(row, columns.get(row["db_id"]))["primary"]
        return {"sql": row.get("pred_sql"), "em": row["em"], "ex": row["ex"], "val": row["val"],
                "exec_error": row.get("exec_error"), "category": cat, **(extra or {})}

    systems: dict[str, dict[str, dict]] = {}
    hardness: dict[str, str] = {}
    for name, run in RUNS.items():
        rows = jsonl(ROOT / run / "eval" / "per_example.jsonl")
        hardness.update({r["id"]: r["hardness"] for r in rows})
        systems[name] = {r["id"]: entry(r) for r in rows}

    for side, name in (("base", "mistral7b-hf"), ("qlora", "mistral7b-qlora")):
        systems[name] = {}
        for p in jsonl(ROOT / PAIRS):
            row = {"db_id": p["db_id"], "gold_sql": p["gold_sql"], "pred_sql": p[f"{side}_sql"],
                   "em": p[f"{side}_em"], "ex": p[f"{side}_ex"], "val": p[f"{side}_val"],
                   "exec_status": p[f"{side}_exec_status"], "exec_error": p[f"{side}_exec_error"]}
            systems[name][p["id"]] = entry(row)

    systems["mistral7b-8shot"] = {r["id"]: entry(r) for r in jsonl(ROOT / FEWSHOT_RUN / "eval_trc" / "per_example.jsonl")}
    trc_preds = {r["id"]: r for r in jsonl(ROOT / TRC_RUN / "predictions.jsonl")}
    systems["mistral7b-trc"] = {}
    for r in jsonl(ROOT / TRC_RUN / "eval_trc" / "per_example.jsonl"):
        p = trc_preds[r["id"]]
        extra = {"trc": (p.get("intermediate") or {}).get("trc"), "passed_gates": r["passed_gates"],
                 "gate_failed": r["failure"], "attempts": r["attempts"], "repaired": r["repaired"],
                 "tries": (p.get("intermediate") or {}).get("tries"), "fewshot_ids": p.get("fewshot_ids")}
        e = entry(r, extra)
        if not r["passed_gates"]:
            e["category"] = f"gate: {r['failure']}"
        systems["mistral7b-trc"][r["id"]] = e

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for e in examples:
            try:
                structures = get_categories(tag_sql(e.gold_sql))
            except Exception:
                structures = []
            line = {
                "id": e.id, "db_id": e.db_id, "question": e.question, "gold_sql": e.gold_sql,
                "hardness": hardness.get(e.id, "unknown"),
                "structures": structures, "in_trc_subset": e.id in subset_ids, "held_out": e.id in held,
                "gold_trc": gold_trc.get(e.id),
                "systems": {name: preds[e.id] for name, preds in systems.items() if e.id in preds},
            }
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} ({len(examples)} questions, {len(systems)} systems)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
