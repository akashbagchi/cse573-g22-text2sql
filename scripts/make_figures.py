"""Draw the result figures for the slides and the report.

Usage:
    python scripts/make_figures.py [--out reports/figures]

Reads the demo bundle (reports/demo/predictions.jsonl, from scripts/build_demo_data.py)
and reports/rq3/rq3_metrics.json through text2sql/viz_data.py, so every number matches
reports/rq1, rq2 and rq3. Writes PNGs (200 dpi):

    rq1_overall.png            EX / EM / VAL for the four RQ1 systems
    rq1_structure_heatmap.png  EX by gold SQL structure x system
    rq1_failure_categories.png primary failure categories per system (100% stacked)
    rq2_structure.png          Mistral base vs QLoRA, EX by structure
    rq2_fix_rate.png           share of the base model's failures QLoRA fixes, by category
    rq3_held_out.png           EX on the 244 held-out TRC questions
    rq3_trc_funnel.png         how the TRC questions narrow through the gates
    rq3_gate_errors.png        what stopped the TRC gate failures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from text2sql import viz_data as V  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GAP = 2  # px between adjacent fills
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 11,
    "axes.edgecolor": V.INK["axis"],
    "axes.labelcolor": V.INK["secondary"],
    "axes.titlecolor": V.INK["primary"],
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": V.INK["muted"],
    "ytick.color": V.INK["muted"],
    "xtick.labelcolor": V.INK["secondary"],
    "ytick.labelcolor": V.INK["secondary"],
    "figure.facecolor": V.INK["surface"],
    "axes.facecolor": V.INK["surface"],
    "savefig.facecolor": V.INK["surface"],
    "legend.frameon": False,
    "legend.labelcolor": V.INK["secondary"],
})


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left" if grid_axis == "x" else "bottom"].set_color(V.INK["axis"])
    ax.spines["bottom" if grid_axis == "x" else "left"].set_visible(False)
    ax.grid(axis=grid_axis, color=V.INK["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _subtitle(fig, text):
    fig.text(0.012, 0.905, text, color=V.INK["secondary"], fontsize=10.5, ha="left")


def _save(fig, out, name):
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


def rq1_overall(bundle, out):
    df = V.overall(bundle, V.RQ1_SYSTEMS)
    metrics = [("ex", "EX (execution accuracy)"), ("em", "EM (exact match)"), ("val", "VAL (runs without error)")]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width, x = 0.26, range(len(df))
    for k, (col, label) in enumerate(metrics):
        pos = [i + (k - 1) * width for i in x]
        ax.bar(pos, df[col], width - 0.02, color=V.CATEGORICAL[k], label=label, edgecolor=V.INK["surface"], linewidth=GAP / 2)
        if col == "ex":
            for p, v in zip(pos, df[col]):
                ax.text(p, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color=V.INK["primary"])
    ax.set_xticks(list(x), df["label"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of 1,034 dev queries")
    _style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, fontsize=10)
    ax.set_title("RQ1 · How the four systems score on Spider dev", pad=30)
    _save(fig, out, "rq1_overall.png")


def rq1_heatmap(bundle, out):
    df = V.by_structure(bundle, V.RQ1_SYSTEMS)
    table = df.pivot(index="structure", columns="label", values="ex")
    order = [V.SYSTEM_LABELS[s] for s in V.RQ1_SYSTEMS]
    rows = [r for r in V.STRUCTURE_DISPLAY_NAMES.values() if r in table.index]
    table = table.loc[rows, order]
    counts = df.drop_duplicates("structure").set_index("structure")["n"]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", V.BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(table.values, cmap=cmap, vmin=0, vmax=80, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=11,
                    color="#ffffff" if v >= 45 else V.INK["primary"])
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(rows)), [f"{r}  (n={counts[r]})" for r in rows])
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("RQ1 · Execution accuracy (%) by gold SQL structure", pad=40)
    _save(fig, out, "rq1_structure_heatmap.png")


def rq1_categories(bundle, out):
    df = V.categories(bundle, V.RQ1_SYSTEMS)
    systems = [V.SYSTEM_LABELS[s] for s in V.RQ1_SYSTEMS][::-1]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    left = {s: 0.0 for s in systems}
    for k, c in enumerate(V.CHART_CATEGORIES):
        part = df[df["category"] == c].set_index("label").loc[systems]
        ax.barh(systems, part["share"], left=[left[s] for s in systems], color=V.CATEGORICAL[k], height=0.6,
                edgecolor=V.INK["surface"], linewidth=GAP / 2, label=V.CHART_CATEGORY_LABELS[c])
        for s, v in zip(systems, part["share"]):
            if v >= 9:
                ax.text(left[s] + v / 2, s, f"{v:.0f}", ha="center", va="center", fontsize=9.5,
                        color=V.INK["primary"] if V.CATEGORICAL[k] == "#eda100" else "#ffffff")
            left[s] += v
    failed = df.drop_duplicates("label").set_index("label")["failed"]
    ax.set_yticks(range(len(systems)), [f"{s}  ({failed[s]} failed)" for s in systems])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of each system's failed queries (primary category)")
    _style(ax, grid_axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=4, fontsize=9.5)
    ax.set_title("RQ1 · Why each system fails", pad=12)
    _save(fig, out, "rq1_failure_categories.png")


def rq2_structure(bundle, out):
    df = V.by_structure(bundle, V.RQ2_SYSTEMS)
    rows = [r for r in V.STRUCTURE_DISPLAY_NAMES.values() if r in set(df["structure"])][::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    h = 0.38
    for k, s in enumerate(V.RQ2_SYSTEMS):
        part = df[df["system"] == s].set_index("structure").loc[rows]
        pos = [i + (0.5 - k) * h for i in range(len(rows))]
        ax.barh(pos, part["ex"], h - 0.03, color=V.CATEGORICAL[k], label=V.SYSTEM_LABELS[s],
                edgecolor=V.INK["surface"], linewidth=GAP / 2)
        if s == "mistral7b-qlora":
            base = df[df["system"] == "mistral7b-hf"].set_index("structure").loc[rows]["ex"]
            for p, v, b in zip(pos, part["ex"], base):
                ax.text(v + 1, p, f"{v:.0f}  ({v - b:+.0f})", va="center", fontsize=9.5, color=V.INK["primary"])
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Execution accuracy (%), all 1,034 dev queries")
    _style(ax, grid_axis="x")
    handles, labels_ = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels_[::-1], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=10)
    ax.set_title("RQ2 · QLoRA fine-tuning: EX by gold SQL structure", pad=30)
    _save(fig, out, "rq2_structure.png")


def rq2_fix_rate(bundle, out):
    df = V.qlora_fix_rates(bundle)
    small = df[df["base_failures"] < 10]
    df = df[df["base_failures"] >= 10].sort_values("fix_rate")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.barh(df["category_label"], df["fix_rate"], color=V.CATEGORICAL[0], height=0.6)
    for y, (v, f, n) in enumerate(zip(df["fix_rate"], df["fixed"], df["base_failures"])):
        ax.text(v + 1, y, f"{v:.0f}%  ({f} of {n})", va="center", fontsize=9.5, color=V.INK["primary"])
    ax.set_xlim(0, 115)
    note = "" if small.empty else (f"  (not shown: categories with < 10 base failures, "
                                    f"{int(small['base_failures'].sum())} queries)")
    ax.set_xlabel("% of the base model's failures in this category that QLoRA answers correctly" + note)
    _style(ax, grid_axis="x")
    ax.set_title("RQ2 · Which base-model failures QLoRA fixes", pad=12)
    _save(fig, out, "rq2_fix_rate.png")


def rq3_held_out(bundle, out):
    ids = V.held_out_ids(bundle)
    df = V.overall(bundle, V.RQ3_SYSTEMS, ids)
    names = {"mistral7b": "Direct SQL, zero-shot", "mistral7b-8shot": "Direct SQL, 8-shot",
             "mistral7b-trc": "TRC → SQL, 8-shot", "mistral7b-qlora": "QLoRA, direct SQL"}
    labels = [names[s] for s in df["system"]][::-1]
    values = list(df["ex"])[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.barh(labels, values, color=V.CATEGORICAL[0], height=0.6)
    for y, v in enumerate(values):
        ax.text(v + 1, y, f"{v:.1f}", va="center", fontsize=10.5, color=V.INK["primary"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Execution accuracy (%), 244 held-out TRC questions")
    _style(ax, grid_axis="x")
    ax.set_title("RQ3 · Mistral-7B on the TRC questions", pad=12)
    _save(fig, out, "rq3_held_out.png")


def rq3_funnel(bundle, out):
    df = V.trc_funnel(bundle, V.held_out_ids(bundle))
    labels, counts, shares = list(df["stage"])[::-1], list(df["count"])[::-1], list(df["share"])[::-1]
    steps = [V.BLUE_RAMP[i] for i in (3, 6, 9, 11)][::-1]  # ordinal ramp, lightest step >= 250
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.barh(labels, counts, color=steps, height=0.62)
    for y, (c, s) in enumerate(zip(counts, shares)):
        ax.text(c + 2, y, f"{c}  ({s:.0f}%)", va="center", fontsize=10.5, color=V.INK["primary"])
    ax.set_xlim(0, max(counts) * 1.2)
    ax.set_xlabel("Held-out TRC questions")
    _style(ax, grid_axis="x")
    ax.set_title("RQ3 · Where TRC loses questions", pad=12)
    _save(fig, out, "rq3_trc_funnel.png")


def rq3_gate_errors(out):
    df = V.gate_error_types().sort_values("count")
    short = {k: v.split(": ", 1)[0] + ": " + v.split(": ", 1)[1].split(" (")[0] for k, v in zip(df["type"], df["label"])}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh([short[t] for t in df["type"]], df["count"], color=V.CATEGORICAL[0], height=0.6)
    for y, v in enumerate(df["count"]):
        ax.text(v + 0.4, y, str(v), va="center", fontsize=10, color=V.INK["primary"])
    ax.set_xlabel("Held-out queries whose final TRC failed this way (89 in all)")
    _style(ax, grid_axis="x")
    ax.set_title("RQ3 · What stopped the TRC gate failures", pad=12)
    _save(fig, out, "rq3_gate_errors.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = V.load_bundle()
    rq1_overall(bundle, args.out)
    rq1_heatmap(bundle, args.out)
    rq1_categories(bundle, args.out)
    rq2_structure(bundle, args.out)
    rq2_fix_rate(bundle, args.out)
    rq3_held_out(bundle, args.out)
    rq3_funnel(bundle, args.out)
    rq3_gate_errors(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
