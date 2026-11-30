"""Tables behind the charts in the demo app and the slide figures.

    from text2sql.viz_data import load_bundle, overall, by_structure, categories
    bundle = load_bundle()                       # reports/demo/predictions.jsonl
    overall(bundle, ["heuristic", "bilstm"])     # DataFrame: system, label, n, em, ex, val

Everything is computed from the demo bundle (scripts/build_demo_data.py), so the app and
scripts/make_figures.py show the same numbers as reports/rq1, rq2 and rq3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from text2sql.rq1_analysis import CATEGORY_DISPLAY_NAMES
from text2sql.structure_metrics import STRUCTURE_DISPLAY_NAMES

REPO = Path(__file__).resolve().parent.parent
BUNDLE_PATH = REPO / "reports" / "demo" / "predictions.jsonl"

SYSTEM_LABELS = {
    "heuristic": "Heuristic",
    "bilstm": "BiLSTM",
    "flant5": "FLAN-T5",
    "mistral7b": "Mistral-7B",
    "mistral7b-hf": "Mistral-7B base (HF)",
    "mistral7b-qlora": "Mistral-7B + QLoRA",
    "mistral7b-8shot": "Mistral-7B 8-shot",
    "mistral7b-trc": "Mistral-7B TRC",
}
RQ1_SYSTEMS = ["heuristic", "bilstm", "flant5", "mistral7b"]
RQ2_SYSTEMS = ["mistral7b-hf", "mistral7b-qlora"]
RQ3_SYSTEMS = ["mistral7b", "mistral7b-8shot", "mistral7b-trc", "mistral7b-qlora"]

# Failure categories in chart order; the last two RQ1 categories fold into "Other".
CHART_CATEGORIES = ["syntax_execution", "schema_hallucination", "schema_linking", "join", "nested_query",
                    "aggregation_grouping", "condition", "other"]
CHART_CATEGORY_LABELS = {**CATEGORY_DISPLAY_NAMES, "other": "Other (ORDER BY / LIMIT, unexplained)"}

# Reference palette (dataviz skill, light mode): categorical slots in their validated order,
# the blue sequential ramp, and chart ink.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
             "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
INK = {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7"}


def load_bundle(path: Path | str = BUNDLE_PATH) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _rows(bundle, system, ids=None):
    return [q["systems"][system] for q in bundle if system in q["systems"] and (ids is None or q["id"] in ids)]


def held_out_ids(bundle) -> set[str]:
    return {q["id"] for q in bundle if q["held_out"]}


def overall(bundle, systems, ids: set[str] | None = None) -> pd.DataFrame:
    """EM / EX / VAL (0-100) per system, on `ids` if given."""
    out = []
    for s in systems:
        rows = _rows(bundle, s, ids)
        n = len(rows)
        out.append({"system": s, "label": SYSTEM_LABELS[s], "n": n,
                    **{k: 100 * sum(r[k] for r in rows) / n for k in ("em", "ex", "val")}})
    return pd.DataFrame(out)


def by_structure(bundle, systems, ids: set[str] | None = None) -> pd.DataFrame:
    """EX (0-100) per gold SQL structure and system; a query counts in every structure it has."""
    out = []
    for key, label in STRUCTURE_DISPLAY_NAMES.items():
        group = [q for q in bundle if key in q["structures"] and (ids is None or q["id"] in ids)]
        for s in systems:
            rows = [q["systems"][s] for q in group if s in q["systems"]]
            if rows:
                out.append({"structure": label, "system": s, "label": SYSTEM_LABELS[s], "n": len(rows),
                            "ex": 100 * sum(r["ex"] for r in rows) / len(rows)})
    return pd.DataFrame(out)


def _chart_category(cat: str) -> str:
    return cat if cat in CHART_CATEGORIES else "other"


def categories(bundle, systems) -> pd.DataFrame:
    """Share (%) of each system's failed queries by primary failure category."""
    out = []
    for s in systems:
        failed = [r for r in _rows(bundle, s) if not r["ex"]]
        counts = {c: 0 for c in CHART_CATEGORIES}
        for r in failed:
            counts[_chart_category(r["category"])] += 1
        for c in CHART_CATEGORIES:
            out.append({"system": s, "label": SYSTEM_LABELS[s], "category": c,
                        "category_label": CHART_CATEGORY_LABELS[c], "count": counts[c],
                        "share": 100 * counts[c] / len(failed) if failed else 0.0, "failed": len(failed)})
    return pd.DataFrame(out)


def qlora_fix_rates(bundle) -> pd.DataFrame:
    """Of the base model's failures in each category, the % QLoRA answers correctly."""
    out = []
    for c in CHART_CATEGORIES:
        group = [q for q in bundle if not q["systems"]["mistral7b-hf"]["ex"]
                 and _chart_category(q["systems"]["mistral7b-hf"]["category"]) == c]
        if group:
            fixed = sum(q["systems"]["mistral7b-qlora"]["ex"] for q in group)
            out.append({"category": c, "category_label": CHART_CATEGORY_LABELS[c], "base_failures": len(group),
                        "fixed": fixed, "fix_rate": 100 * fixed / len(group)})
    return pd.DataFrame(out)


def trc_funnel(bundle, ids: set[str] | None = None) -> pd.DataFrame:
    """How the TRC subset narrows: questions -> passed G1 -> passed G2/G3 -> correct (EX)."""
    rows = [q["systems"]["mistral7b-trc"] for q in bundle if "mistral7b-trc" in q["systems"]
            and (ids is None or q["id"] in ids)]
    n = len(rows)
    after_parse = sum(r["gate_failed"] != "parse" for r in rows)
    accepted = sum(r["passed_gates"] for r in rows)
    correct = sum(r["ex"] for r in rows)
    stages = [("Questions", n), ("Passed G1 parse", after_parse), ("Passed G2 schema + G3 scope (accepted)", accepted),
              ("Correct (EX)", correct)]
    return pd.DataFrame([{"stage": s, "count": c, "share": 100 * c / n} for s, c in stages])


def gate_error_types(path: Path | str = REPO / "reports" / "rq3" / "rq3_metrics.json") -> pd.DataFrame:
    """Held-out gate failures by error type (from scripts/rq3_analysis.py)."""
    from text2sql.rq3_analysis import GATE_ERROR_TYPES

    data = json.loads(Path(path).read_text(encoding="utf-8"))["held_out"]["gate_error_types"]
    return pd.DataFrame([{"type": k, "label": GATE_ERROR_TYPES[k], "count": v} for k, v in data.items()])
