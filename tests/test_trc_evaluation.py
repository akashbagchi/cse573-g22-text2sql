import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from text2sql.evaluation import SpiderEvaluator
from text2sql.spider import load_examples
from text2sql.trc_evaluation import TrcRecordError, evaluate_on_subset, trc_outcome
from text2sql.trc_subset import select_subset

REPO = Path(__file__).resolve().parent.parent

# The first five are in TRC scope; the last two are not.
GOLD = [
    "SELECT name FROM customer WHERE id > 1",
    "SELECT T2.name FROM orders AS T1 JOIN customer AS T2 ON T1.cid = T2.id WHERE T1.amount > 10",
    "SELECT name FROM customer WHERE id IN (SELECT cid FROM orders)",
    "SELECT oid FROM orders WHERE amount > 25",
    "SELECT name FROM customer WHERE name = 'ann'",
    "SELECT count(*) FROM orders",
    "SELECT name FROM customer ORDER BY name DESC",
]
SUBSET_IDS = ["dev_0000", "dev_0001", "dev_0002", "dev_0003", "dev_0004"]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "dev.json").write_text(
        json.dumps([{"db_id": "shop", "question": f"q{i}", "query": sql, "sql": {}} for i, sql in enumerate(GOLD)])
    )
    (tmp_path / "tables.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "shop",
                    "table_names_original": ["orders", "customer"],
                    "table_names": ["orders", "customer"],
                    "column_names_original": [[-1, "*"], [0, "oid"], [0, "cid"], [0, "amount"], [1, "id"], [1, "name"]],
                    "column_names": [[-1, "*"], [0, "oid"], [0, "cid"], [0, "amount"], [1, "id"], [1, "name"]],
                    "column_types": ["text", "number", "number", "number", "number", "text"],
                    "primary_keys": [1, 4],
                    "foreign_keys": [[2, 4]],
                }
            ]
        )
    )
    folder = tmp_path / "database" / "shop"
    folder.mkdir(parents=True)
    connection = sqlite3.connect(folder / "shop.sqlite")
    connection.execute("CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT)")
    connection.execute("CREATE TABLE orders (oid INTEGER PRIMARY KEY, cid INTEGER, amount REAL)")
    connection.executemany("INSERT INTO customer VALUES (?, ?)", [(1, "ann"), (2, "bob"), (3, "cy")])
    connection.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(1, 1, 5), (2, 2, 20), (3, 3, 30), (4, 2, 40)])
    connection.commit()
    connection.close()
    return tmp_path


def trc_line(example, pred_sql, status="ok", gate=None, attempts=1, tries=None, system="mistral7b-trc"):
    intermediate = {"trc": "{ c.name | c in customer }", "gate_failed": gate}
    if tries is not None:
        intermediate["tries"] = tries
    return {
        "id": example.id,
        "db_id": example.db_id,
        "question": example.question,
        "system": system,
        "run_id": f"{system}_2026-11-28_a",
        "status": status,
        "pred_sql": pred_sql,
        "raw_output": "",
        "intermediate": intermediate,
        "attempts": attempts,
        "latency_ms": 5,
    }


def direct_line(example, pred_sql):
    return {
        "id": example.id,
        "db_id": example.db_id,
        "question": example.question,
        "system": "mistral7b-base",
        "run_id": "mistral7b-base_2026-11-28_a",
        "status": "ok" if pred_sql else "no_sql",
        "pred_sql": pred_sql,
        "raw_output": pred_sql or "",
        "intermediate": None,
        "attempts": 1,
        "latency_ms": 5,
    }


def trc_run(examples):
    e = {x.id: x for x in examples}
    return [
        # passes first try, correct
        trc_line(e["dev_0000"], GOLD[0]),
        # fails G2 first, repaired on the retry, correct
        trc_line(e["dev_0001"], GOLD[1], attempts=2, tries=[{"gate_failed": "schema"}, {"gate_failed": None}]),
        # translated SQL that would be right, but G4 rejected it: must still score 0
        trc_line(e["dev_0002"], GOLD[2], status="gate_failed", gate="execute"),
        # fails G1 twice
        trc_line(e["dev_0003"], None, status="gate_failed", gate="parse", attempts=2,
                 tries=[{"gate_failed": "parse"}, {"gate_failed": "parse"}]),
        # passes but wrong answer
        trc_line(e["dev_0004"], "SELECT name FROM customer WHERE name = 'bob'"),
    ]


def test_counting_rules(root):
    examples = load_examples("dev", root)
    by_id = {e.id: e for e in examples}
    result = evaluate_on_subset(trc_run(examples), by_id, SpiderEvaluator(root))
    m = result["metrics"]

    assert m["is_trc_run"] and m["subset_size"] == 5
    assert m["overall"]["ex"] == pytest.approx(2 / 5)  # dev_0002 is right but gated: 0
    assert m["overall"]["val"] == pytest.approx(3 / 5)  # gate failures count as invalid
    assert m["coverage"] == pytest.approx(3 / 5)
    assert m["coverage_first_try"] == pytest.approx(2 / 5)
    assert m["gate_failures"]["execute"] == 1 and m["gate_failures"]["parse"] == 1
    assert m["gate_failures"]["schema"] == 0
    assert m["first_try_failures"]["schema"] == 1 and m["first_try_failures"]["parse"] == 1
    assert m["repair"] == {
        "retried": 2, "succeeded": 1, "success_rate": 0.5, "em_on_repaired": 1.0, "ex_on_repaired": 1.0,
    }
    assert m["without_repair"]["ex"] == pytest.approx(1 / 5)
    assert m["on_passed"]["ex"] == pytest.approx(2 / 3)
    assert m["gate_failures_by_structure"]["nested_query"]["execute"] == 1

    gated = next(p for p in result["per_example"] if p["id"] == "dev_0002")
    assert gated["ex"] == 0 and gated["raw_ex"] == 1 and gated["failure"] == "execute"


def test_fallback_is_secondary(root):
    examples = load_examples("dev", root)
    by_id = {e.id: e for e in examples}
    fallback = {e.id: direct_line(e, e.gold_sql) for e in examples}
    m = evaluate_on_subset(trc_run(examples), by_id, SpiderEvaluator(root), fallback=fallback)["metrics"]
    assert m["overall"]["ex"] == pytest.approx(2 / 5)  # headline unchanged
    assert m["fallback"]["ex"] == pytest.approx(4 / 5)
    assert m["fallback"]["used"] == 2


def test_direct_run_on_subset(root):
    examples = load_examples("dev", root)
    by_id = {e.id: e for e in examples}
    records = [direct_line(by_id[i], by_id[i].gold_sql) for i in SUBSET_IDS]
    m = evaluate_on_subset(records, by_id, SpiderEvaluator(root))["metrics"]
    assert not m["is_trc_run"] and "coverage" not in m
    assert m["overall"]["ex"] == 1.0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(status="gate_failed", gate=None), "gate_failed is null"),
        (dict(status="ok", gate="parse"), "but status is 'ok'"),
        (dict(status="gate_failed", gate="typo"), "unknown gate"),
        (dict(attempts=3), "one repair retry"),
        (dict(attempts=2, tries=[{"gate_failed": None}]), "1 tries listed"),
        (dict(attempts=2, tries=[{"gate_failed": None}, {"gate_failed": None}]), "first try passed"),
        (dict(status="gate_failed", gate="schema", attempts=2, tries=[{"gate_failed": "parse"}, {"gate_failed": None}]),
         "last try"),
    ],
)
def test_inconsistent_lines_are_rejected(root, kwargs, message):
    example = load_examples("dev", root)[0]
    with pytest.raises(TrcRecordError, match=message):
        trc_outcome(trc_line(example, None if kwargs.get("status") == "gate_failed" else "SELECT 1", **kwargs))


def test_non_gate_failures(root):
    example = load_examples("dev", root)[0]
    line = trc_line(example, None, status="timeout")
    assert trc_outcome(line).failure == "timeout"
    retried_without_tries = trc_line(example, GOLD[0], attempts=2)
    assert trc_outcome(retried_without_tries).first_failure == "unknown"
    assert trc_outcome(retried_without_tries).repaired


def _write_run(run_dir, records, split="dev"):
    run_dir.mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps({"run_id": records[0]["run_id"], "split": split}))


def test_script_end_to_end(root, tmp_path):
    examples = load_examples("dev", root)
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(json.dumps(select_subset(examples).to_json(created="2026-11-28", git_commit=None)))

    trc_dir = tmp_path / "runs" / "mistral7b-trc_2026-11-28_a"
    _write_run(trc_dir, trc_run(examples))
    # The direct run covers all of dev; the evaluator cuts it down to the subset.
    direct_dir = tmp_path / "runs" / "mistral7b-base_2026-11-28_a"
    _write_run(direct_dir, [direct_line(e, e.gold_sql) for e in examples])

    env = {**os.environ, "SPIDER_DIR": str(root)}
    cmd = [sys.executable, str(REPO / "scripts" / "evaluate_trc.py"), str(trc_dir), str(direct_dir),
           "--subset", str(subset_path), "--fallback", str(direct_dir)]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "Comparison on the TRC subset" in done.stdout
    assert "ignored 2 line(s) outside the TRC subset" in done.stderr

    trc_metrics = json.loads((trc_dir / "eval_trc" / "metrics.json").read_text())
    assert trc_metrics["metrics"]["coverage"] == pytest.approx(0.6)
    assert trc_metrics["subset_size"] == 5
    direct_metrics = json.loads((direct_dir / "eval_trc" / "metrics.json").read_text())
    assert direct_metrics["metrics"]["evaluated"] == 5 and direct_metrics["metrics"]["overall"]["ex"] == 1.0
    assert len((trc_dir / "eval_trc" / "per_example.jsonl").read_text().splitlines()) == 5

    # A run missing subset ids is rejected unless --partial.
    short_dir = tmp_path / "runs" / "short"
    _write_run(short_dir, trc_run(examples)[:3])
    rejected = subprocess.run(cmd[:2] + [str(short_dir), "--subset", str(subset_path)], env=env,
                              capture_output=True, text=True)
    assert rejected.returncode == 1 and "subset ids have no prediction" in rejected.stderr
