"""RQ3: compare a direct-SQL run and a TRC run on the frozen TRC subset.

Usage:
    python scripts/evaluate_trc.py runs/<trc_run> runs/<direct_run> runs/<fewshot_run> --fallback runs/<direct_run>
    python scripts/rq3_analysis.py --trc runs/<trc_run> --direct runs/<direct_run> \
        [--fewshot runs/<fewshot_run>] [--out reports/rq3]

All runs must use the same model and be scored with scripts/evaluate_trc.py first (it
writes eval_trc/). --fewshot is the matched control: direct SQL shown the same examples as
the TRC prompt. The first --dev-ids subset ids (default 15) were used to write the TRC
prompt (docs/trc_prompt_development.md) and are not held out. Writes:

    rq3_tables.md          held-out ids first (the numbers to report), then all ids, then
                           the development ids: headline, paired comparison with McNemar p,
                           by structure, gate failures and repair, what stopped each gate
                           failure, RQ1 failure categories; then the few-shot control
    rq3_metrics.json       the same numbers, plus the ids where only one system is right
    gate_failures.jsonl    every gate failure with its error type, TRC and message
    disagreements.jsonl    queries where exactly one system is right, with both SQL queries
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from text2sql.rq3_analysis import DEV_IDS_COUNT, compare, fewshot_control, format_fewshot_control, format_tables
from text2sql.spider import load_schemas

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def scored(run_dir: Path) -> tuple[list[dict], dict]:
    folder = run_dir / "eval_trc"
    if not (folder / "per_example.jsonl").is_file():
        raise SystemExit(f"{folder} not found: run scripts/evaluate_trc.py on {run_dir} first")
    return read_jsonl(folder / "per_example.jsonl"), json.loads((folder / "metrics.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trc", type=Path, required=True, help="TRC run folder")
    parser.add_argument("--direct", type=Path, required=True, help="direct-SQL run folder (same model)")
    parser.add_argument("--fewshot", type=Path, help="direct-SQL run with the TRC run's few-shot examples")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "rq3")
    parser.add_argument("--dev-ids", type=int, default=DEV_IDS_COUNT,
                        help="how many of the first subset ids were used for prompt development")
    args = parser.parse_args()

    trc_rows, trc_eval = scored(args.trc)
    direct_rows, direct_eval = scored(args.direct)
    if not trc_eval["metrics"]["is_trc_run"]:
        raise SystemExit(f"{args.trc} is not a TRC run")
    if trc_eval["subset_ids_sha256"] != direct_eval["subset_ids_sha256"]:
        raise SystemExit("the two runs were scored on different subsets")
    if trc_eval["partial"] or direct_eval["partial"]:
        raise SystemExit("both runs must cover the whole subset")
    records = {r["id"]: r for r in read_jsonl(args.trc / "predictions.jsonl")}
    columns = {db: {c.name.lower() for t in s.tables for c in t.columns} for db, s in load_schemas().items()}

    subset = json.loads((ROOT / "reports" / "trc_subset" / "dev_trc_subset.json").read_text(encoding="utf-8"))
    if subset["ids_sha256"] != trc_eval["subset_ids_sha256"]:
        raise SystemExit("the runs were scored on a different subset than reports/trc_subset")
    dev_ids = set(subset["ids"][: args.dev_ids])

    def part(rows, keep):
        return [r for r in rows if keep(r["id"])]

    held = compare(part(trc_rows, lambda i: i not in dev_ids), part(direct_rows, lambda i: i not in dev_ids),
                   records, columns)
    result = compare(trc_rows, direct_rows, records, columns)
    dev = compare(part(trc_rows, dev_ids.__contains__), part(direct_rows, dev_ids.__contains__), records, columns)
    names = (trc_eval["run_id"], direct_eval["run_id"])
    sections = [
        "# RQ3: direct SQL vs TRC → SQL", "",
        f"The TRC prompt was written after reading its outputs on the first {args.dev_ids} subset ids "
        "(docs/trc_prompt_development.md). **The held-out ids are the numbers to report.**", "",
        format_tables(held, names, f"Held-out ids ({held['n']})"),
        format_tables(result, names, f"All subset ids ({result['n']})"),
        format_tables(dev, names, f"Development ids ({dev['n']}, not held out)", compact=True),
    ]
    control = None
    if args.fewshot:
        few_rows, few_eval = scored(args.fewshot)
        if few_eval["subset_ids_sha256"] != trc_eval["subset_ids_sha256"] or few_eval["partial"]:
            raise SystemExit("the few-shot run must be scored on the whole same subset")
        few_preds = {r["id"]: r for r in read_jsonl(args.fewshot / "predictions.jsonl")}
        if any(few_preds[i].get("fewshot_ids") != records[i].get("fewshot_ids") for i in records):
            raise SystemExit("the few-shot run did not use the TRC run's examples on every query")
        control = {
            "held_out": fewshot_control(part(trc_rows, lambda i: i not in dev_ids),
                                        part(direct_rows, lambda i: i not in dev_ids),
                                        part(few_rows, lambda i: i not in dev_ids)),
            "all": fewshot_control(trc_rows, direct_rows, few_rows),
        }
        sections.append(format_fewshot_control([("Held out", control["held_out"]), ("All", control["all"])],
                                               few_eval["run_id"]))
    tables = "\n".join(sections)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rq3_tables.md").write_text(tables, encoding="utf-8")
    strip = lambda r: {k: v for k, v in r.items() if k != "gate_error_examples"}
    (args.out / "rq3_metrics.json").write_text(
        json.dumps({"trc_run": names[0], "direct_run": names[1], "subset_ids_sha256": trc_eval["subset_ids_sha256"],
                    "dev_ids": sorted(dev_ids), "held_out": strip(held), "all": strip(result), "dev": strip(dev),
                    "fewshot_control": control},
                   indent=2) + "\n", encoding="utf-8")
    with (args.out / "gate_failures.jsonl").open("w", encoding="utf-8") as handle:
        for item in result["gate_error_examples"]:
            handle.write(json.dumps({**item, "held_out": item["id"] not in dev_ids}, ensure_ascii=False) + "\n")
    trc_by_id = {r["id"]: r for r in trc_rows}
    direct_by_id = {r["id"]: r for r in direct_rows}
    with (args.out / "disagreements.jsonl").open("w", encoding="utf-8") as handle:
        for side, ids in (("trc", result["only_trc_right"]), ("direct", result["only_direct_right"])):
            for i in ids:
                t, d = trc_by_id[i], direct_by_id[i]
                handle.write(json.dumps({"right": side, "id": i, "held_out": i not in dev_ids, "question": t["question"],
                                         "gold_sql": t["gold_sql"], "trc": t.get("trc"), "trc_sql": t["pred_sql"],
                                         "trc_failure": t["failure"], "direct_sql": d["pred_sql"]},
                                        ensure_ascii=False) + "\n")
    print(tables)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
