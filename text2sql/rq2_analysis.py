"""RQ2: which failure categories and SQL structures does QLoRA fine-tuning fix?

    from text2sql.rq2_analysis import compare_runs
    result = compare_runs(base_rows, qlora_rows, tags_by_id, columns_by_db)

The command-line entry point is scripts/rq2_analysis.py. Rows are per-example scores with
the fields of text2sql.evaluation.ExampleScore (id, db_id, gold_sql, pred_sql, ex, em,
val, exec_status, exec_error, hardness). Both runs must cover the same ids.

On top of the RQ1 tables for the two runs (text2sql.rq1_analysis.analyze_runs), it adds
the paired view the research question needs:

- transitions: both right, fixed (base wrong, QLoRA right), broken (base right, QLoRA
  wrong), both wrong; with an exact McNemar test;
- fix rate by the base failure's primary category: of the base failures in a category,
  how many QLoRA gets right, and how many still fail in the same category;
- the same transitions and EX by gold SQL structure and by Spider hardness;
- the primary category of every QLoRA failure, split into broken and still-wrong.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from text2sql.rq1_analysis import (
    CATEGORY_DISPLAY_NAMES,
    PRIMARY_ORDER,
    analyze_runs,
    categorize,
)
from text2sql.rq3_analysis import mcnemar_exact
from text2sql.structure_metrics import STRUCTURE_CATEGORIES, STRUCTURE_DISPLAY_NAMES, get_categories

STRUCTURES = ("simple", *STRUCTURE_CATEGORIES)
HARDNESS = ("easy", "medium", "hard", "extra")


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def transitions(base_ex: list[int], qlora_ex: list[int]) -> dict[str, Any]:
    both = sum(b and q for b, q in zip(base_ex, qlora_ex))
    fixed = sum(q and not b for b, q in zip(base_ex, qlora_ex))
    broken = sum(b and not q for b, q in zip(base_ex, qlora_ex))
    n = len(base_ex)
    return {
        "n": n, "both_right": both, "fixed": fixed, "broken": broken, "both_wrong": n - both - fixed - broken,
        "base_ex": _rate(sum(base_ex), n), "qlora_ex": _rate(sum(qlora_ex), n),
        "mcnemar_p": mcnemar_exact(fixed, broken),
    }


def compare_runs(
    base_rows: list[dict[str, Any]],
    qlora_rows: list[dict[str, Any]],
    tags_by_id: dict[str, dict[str, Any] | None],
    columns_by_db: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    base = {r["id"]: r for r in base_rows}
    qlora = {r["id"]: r for r in qlora_rows}
    if set(base) != set(qlora):
        raise ValueError("the two runs do not cover the same ids")
    ids = [r["id"] for r in base_rows]
    n = len(ids)

    rq1 = analyze_runs({"base": base_rows, "qlora": qlora_rows}, tags_by_id, columns_by_db)

    def primary(row):
        return categorize(row, columns_by_db.get(row["db_id"]) if columns_by_db else None)["primary"]

    base_cat = {i: primary(base[i]) for i in ids if not base[i]["ex"]}
    qlora_cat = {i: primary(qlora[i]) for i in ids if not qlora[i]["ex"]}

    out: dict[str, Any] = {
        "n": n,
        "headline": {
            name: {k: _rate(sum(rows[i][k] for i in ids), n) for k in ("em", "ex", "val")}
            for name, rows in (("base", base), ("qlora", qlora))
        },
        "transitions": transitions([base[i]["ex"] for i in ids], [qlora[i]["ex"] for i in ids]),
        "em_transitions": transitions([base[i]["em"] for i in ids], [qlora[i]["em"] for i in ids]),
    }

    # fix rate by the base failure's primary category
    by_category = {}
    for c in PRIMARY_ORDER:
        group = [i for i, cat in base_cat.items() if cat == c]
        if not group:
            continue
        fixed = [i for i in group if qlora[i]["ex"]]
        same = [i for i in group if not qlora[i]["ex"] and qlora_cat.get(i) == c]
        by_category[c] = {
            "base_failures": len(group),
            "fixed": len(fixed),
            "fix_rate": _rate(len(fixed), len(group)),
            "still_same_category": len(same),
            "still_other_category": len(group) - len(fixed) - len(same),
        }
    out["fix_by_base_category"] = by_category

    # what QLoRA's failures look like: broken (base was right) vs still wrong
    broken = [i for i in ids if base[i]["ex"] and not qlora[i]["ex"]]
    still = [i for i in ids if not base[i]["ex"] and not qlora[i]["ex"]]
    out["qlora_failures"] = {
        "broken": dict(Counter(qlora_cat[i] for i in broken)),
        "still_wrong": dict(Counter(qlora_cat[i] for i in still)),
    }
    out["category_counts"] = {
        "base": dict(Counter(base_cat.values())),
        "qlora": dict(Counter(qlora_cat.values())),
    }

    # by gold structure and by hardness
    structures = {i: get_categories(tags_by_id[i]) if tags_by_id.get(i) else [] for i in ids}
    out["by_structure"] = {}
    for s in STRUCTURES:
        group = [i for i in ids if s in structures[i]]
        if group:
            out["by_structure"][s] = transitions([base[i]["ex"] for i in group], [qlora[i]["ex"] for i in group])
    out["by_hardness"] = {}
    for h in HARDNESS:
        group = [i for i in ids if base[i].get("hardness") == h]
        if group:
            out["by_hardness"][h] = transitions([base[i]["ex"] for i in group], [qlora[i]["ex"] for i in group])

    out["rq1"] = {name: {k: v for k, v in r.items() if k != "failures"} for name, r in rq1.items()}
    out["per_query"] = [
        {"id": i, "base_ex": base[i]["ex"], "qlora_ex": qlora[i]["ex"],
         "base_primary": base_cat.get(i), "qlora_primary": qlora_cat.get(i), "structures": structures[i]}
        for i in ids
    ]
    return out


# --------------------------------------------------------------------------- tables


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


def _p(value: float | None) -> str:
    if value is None:
        return "–"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def format_tables(r: dict[str, Any], names: tuple[str, str]) -> str:
    base_name, qlora_name = names
    h, t, e = r["headline"], r["transitions"], r["em_transitions"]
    lines = [
        "# RQ2: Mistral-7B base vs QLoRA", "",
        f"All {r['n']} Spider dev queries. Base: `{base_name}`; QLoRA: `{qlora_name}`. Same model loading, "
        "prompt and decoding on both sides; only the adapter differs.", "",
        "## Headline", "",
        "| System | EM (%) | EX (%) | VAL (%) |", "|---|--:|--:|--:|",
        f"| Base | {_pct(h['base']['em'])} | {_pct(h['base']['ex'])} | {_pct(h['base']['val'])} |",
        f"| QLoRA | {_pct(h['qlora']['em'])} | {_pct(h['qlora']['ex'])} | {_pct(h['qlora']['val'])} |",
        "", "## Paired transitions", "",
        "| Metric | Both right | Fixed | Broken | Both wrong | McNemar p |", "|---|--:|--:|--:|--:|--:|",
        f"| EX | {t['both_right']} | {t['fixed']} | {t['broken']} | {t['both_wrong']} | {_p(t['mcnemar_p'])} |",
        f"| EM | {e['both_right']} | {e['fixed']} | {e['broken']} | {e['both_wrong']} | {_p(e['mcnemar_p'])} |",
        "", "## Which base failures QLoRA fixes (by the base failure's primary category)", "",
        "| Base failure category | Base failures | Fixed | Fix rate (%) | Still wrong, same category | Still wrong, other category |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for c, v in r["fix_by_base_category"].items():
        lines.append(f"| {CATEGORY_DISPLAY_NAMES[c]} | {v['base_failures']} | {v['fixed']} | {_pct(v['fix_rate'])} | "
                     f"{v['still_same_category']} | {v['still_other_category']} |")

    lines += ["", "## Failure categories before and after (primary, count of failed queries)", "",
              "QLoRA's failures are split into broken (the base was right) and still wrong (both wrong).", "",
              "| Category | Base | QLoRA | QLoRA: broken | QLoRA: still wrong |", "|---|--:|--:|--:|--:|"]
    cb, cq = r["category_counts"]["base"], r["category_counts"]["qlora"]
    br, st = r["qlora_failures"]["broken"], r["qlora_failures"]["still_wrong"]
    for c in PRIMARY_ORDER:
        if cb.get(c) or cq.get(c):
            lines.append(f"| {CATEGORY_DISPLAY_NAMES[c]} | {cb.get(c, 0)} | {cq.get(c, 0)} | {br.get(c, 0)} | {st.get(c, 0)} |")
    lines.append(f"| **Failed queries** | {sum(cb.values())} | {sum(cq.values())} | {sum(br.values())} | {sum(st.values())} |")

    def block(title, rows, display):
        out = ["", f"## {title}", "",
               "| Group | N | Base EX (%) | QLoRA EX (%) | Change (pp) | Fixed | Broken | McNemar p |",
               "|---|--:|--:|--:|--:|--:|--:|--:|"]
        for k, v in rows.items():
            change = 100 * (v["qlora_ex"] - v["base_ex"])
            out.append(f"| {display(k)} | {v['n']} | {_pct(v['base_ex'])} | {_pct(v['qlora_ex'])} | {change:+.1f} | "
                       f"{v['fixed']} | {v['broken']} | {_p(v['mcnemar_p'])} |")
        return out

    lines += block("By gold SQL structure (a query can be in several rows)", r["by_structure"],
                   lambda k: STRUCTURE_DISPLAY_NAMES[k])
    lines += block("By Spider hardness", r["by_hardness"], str.capitalize)

    lines += ["", "## Failure categories: share of failed queries (%), RQ1 format", "",
              "| Category | Base primary | Base any | QLoRA primary | QLoRA any |", "|---|--:|--:|--:|--:|"]
    for c in PRIMARY_ORDER:
        b, q = r["rq1"]["base"], r["rq1"]["qlora"]
        lines.append(f"| {CATEGORY_DISPLAY_NAMES[c]} | {_pct(_rate(b['category_primary'][c], b['failed']))} | "
                     f"{_pct(_rate(b['category_any'][c], b['failed']))} | {_pct(_rate(q['category_primary'][c], q['failed']))} | "
                     f"{_pct(_rate(q['category_any'][c], q['failed']))} |")
    return "\n".join(lines) + "\n"
