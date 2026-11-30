"""Text2SQL demo: compare every system on any Spider dev question, try TRC live, see the results.

Run from the repository root:
    .venv/bin/streamlit run app/streamlit_app.py        (Windows: .venv\\Scripts\\streamlit ...)

Needs Spider in data/spider (scripts/download_spider.py) and the committed demo bundle
reports/demo/predictions.jsonl (scripts/build_demo_data.py). Live Mistral answers need
Ollama running with `mistral` pulled; everything else works offline.

Pages:
    Question explorer   stored predictions of all eight systems, side by side, with the
                        result rows, failure category and, on the TRC subset, every TRC try
    Ask a new question  live answers on any database: the rule-based heuristic always,
                        Mistral-7B direct SQL and Text -> TRC -> SQL when Ollama is up
    TRC playground      write or edit TRC and watch gates G1-G4 and the translation
    Results dashboard   RQ1-RQ3 charts with hover tooltips and their tables
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from text2sql import viz_data as V  # noqa: E402
from text2sql.inference import load_schema_entries  # noqa: E402
from text2sql.schema_serializer import serialize_schema  # noqa: E402
from text2sql.spider import data_root, db_path, load_schemas  # noqa: E402
from text2sql.sql_runner import run_query  # noqa: E402
from text2sql.trc import compile_trc  # noqa: E402

st.set_page_config(page_title="Text2SQL demo · Group 22", page_icon="🗄️", layout="wide")

GITHUB = "https://github.com/akashbagchi/cse573-g22-text2sql"
SYSTEM_ORDER = ["heuristic", "bilstm", "flant5", "mistral7b", "mistral7b-hf", "mistral7b-qlora",
                "mistral7b-8shot", "mistral7b-trc"]
SYSTEM_NOTES = {
    "heuristic": "rules: match words to schema, join on foreign keys, fill templates",
    "bilstm": "BiLSTM seq2seq with copy attention, trained on Spider train",
    "flant5": "FLAN-T5 fine-tuned for text-to-SQL (public checkpoint)",
    "mistral7b": "Mistral-7B, zero-shot, through Ollama",
    "mistral7b-hf": "Mistral-7B, zero-shot, Hugging Face 4-bit (RQ2 base)",
    "mistral7b-qlora": "Mistral-7B + our QLoRA adapter (RQ2)",
    "mistral7b-8shot": "Mistral-7B, 8 gold SQL examples (RQ3 control)",
    "mistral7b-trc": "Mistral-7B writes TRC; gates G1-G4; deterministic translator (RQ3)",
}
GATE_NAMES = {"parse": "G1 parse", "schema": "G2 schema", "scope": "G3 scope", "nesting": "G3 nesting",
              "execute": "G4 execute"}


# --------------------------------------------------------------------------- data


@st.cache_data
def bundle() -> list[dict]:
    return V.load_bundle()


@st.cache_resource
def schemas():
    return load_schemas()


@st.cache_resource
def schema_entries():
    return load_schema_entries()


@st.cache_resource
def heuristic_backend():
    from text2sql.heuristic import HeuristicBackend

    return HeuristicBackend()


@st.cache_data(ttl=30)
def ollama_up() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1.5) as response:
            return any(m.get("name", "").startswith("mistral") for m in json.loads(response.read()).get("models", []))
    except Exception:
        return False


def run(db_id: str, sql: str | None):
    if not sql:
        return None
    return run_query(db_path(db_id), sql)


def show_result(result, key: str, max_rows: int = 20):
    if result is None:
        st.caption("No SQL.")
    elif not result.ok:
        st.error(f"{result.status}: {result.error}")
    else:
        rows = result.rows or []
        st.dataframe(pd.DataFrame(rows[:max_rows], columns=result.columns or None), use_container_width=True,
                     hide_index=True, key=key)
        st.caption(f"{len(rows)} row(s){' (first ' + str(max_rows) + ' shown)' if len(rows) > max_rows else ''}"
                   f" · {result.elapsed_ms:.0f} ms")


def badge(entry: dict) -> str:
    if entry is None:
        return "–"
    return "✅ correct" if entry["ex"] else "❌ wrong"


def category_label(cat: str | None) -> str:
    if not cat:
        return ""
    if cat.startswith("gate: "):
        return "TRC gate failed: " + GATE_NAMES.get(cat[6:], cat[6:])
    return V.CHART_CATEGORY_LABELS.get(cat, cat)


# --------------------------------------------------------------------------- pages


def page_explorer():
    st.header("Question explorer")
    st.caption("Stored predictions from every system on all 1,034 Spider dev questions. "
               "Correct = same result rows as the gold query (execution accuracy, EX).")
    data = bundle()

    c1, c2, c3 = st.columns([2, 2, 2])
    dbs = sorted({q["db_id"] for q in data})
    db = c1.selectbox("Database", ["(all)"] + dbs)
    structure = c2.selectbox("Gold SQL structure", ["(any)"] + list(V.STRUCTURE_DISPLAY_NAMES.values()))
    view = c3.selectbox("Show", ["all questions", "TRC subset only (8 systems)", "systems disagree",
                                 "QLoRA fixed it", "QLoRA broke it"])
    by_label = {v: k for k, v in V.STRUCTURE_DISPLAY_NAMES.items()}

    def keep(q):
        if db != "(all)" and q["db_id"] != db:
            return False
        if structure != "(any)" and by_label[structure] not in q["structures"]:
            return False
        s = q["systems"]
        if view.startswith("TRC") and not q["in_trc_subset"]:
            return False
        if view == "systems disagree" and len({v["ex"] for v in s.values()}) < 2:
            return False
        if view == "QLoRA fixed it" and not (s["mistral7b-qlora"]["ex"] and not s["mistral7b-hf"]["ex"]):
            return False
        if view == "QLoRA broke it" and not (s["mistral7b-hf"]["ex"] and not s["mistral7b-qlora"]["ex"]):
            return False
        return True

    pool = [q for q in data if keep(q)]
    if not pool:
        st.info("No question matches these filters.")
        return
    q = st.selectbox(f"Question ({len(pool)} match)", pool,
                     format_func=lambda x: f"{x['id']} · {x['db_id']} · {x['question']}")

    st.subheader(q["question"])
    meta = [f"**Database:** `{q['db_id']}`", f"**Spider hardness:** {q['hardness']}",
            f"**Structure:** {', '.join(V.STRUCTURE_DISPLAY_NAMES[s] for s in q['structures'])}"]
    if q["in_trc_subset"]:
        meta.append("**TRC subset:** " + ("held out" if q["held_out"] else "prompt-development id"))
    st.markdown(" · ".join(meta))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Gold SQL**")
        st.code(q["gold_sql"], language="sql")
    with right:
        st.markdown("**Gold result**")
        show_result(run(q["db_id"], q["gold_sql"]), key=f"gold-{q['id']}", max_rows=8)

    with st.expander("Database schema (what the models see)"):
        st.code(serialize_schema(schema_entries()[q["db_id"]]), language="text")

    st.markdown("### What each system wrote")
    summary = pd.DataFrame([
        {"System": V.SYSTEM_LABELS[s], "Result": badge(q["systems"][s]), "EM": q["systems"][s]["em"],
         "Failure category": category_label(q["systems"][s]["category"]), "How it works": SYSTEM_NOTES[s]}
        for s in SYSTEM_ORDER if s in q["systems"]
    ])
    st.dataframe(summary, use_container_width=True, hide_index=True)

    for s in SYSTEM_ORDER:
        if s not in q["systems"]:
            continue
        e = q["systems"][s]
        with st.expander(f"{V.SYSTEM_LABELS[s]} · {badge(e)}" + (f" · {category_label(e['category'])}" if e["category"] else "")):
            if s == "mistral7b-trc":
                show_trc_tries(q, e)
            st.code(e["sql"] or "-- no SQL", language="sql")
            if e["sql"]:
                show_result(run(q["db_id"], e["sql"]), key=f"{s}-{q['id']}", max_rows=8)


def show_trc_tries(q, e):
    for k, t in enumerate(e.get("tries") or [], start=1):
        gate = t.get("gate_failed")
        st.markdown(f"**Try {k}:** " + ("passed every gate ✅" if not gate else f"stopped at {GATE_NAMES.get(gate, gate)} ❌"))
        st.code(t.get("trc") or "-- no TRC in the reply", language="text")
        if t.get("error"):
            st.caption(t["error"])
    if e.get("repaired"):
        st.success("Repaired on the retry.")
    if not e.get("passed_gates"):
        st.warning("Every try failed a gate, so this counts as wrong and invalid (no fallback).")
    if q.get("gold_trc"):
        st.markdown("**Gold TRC (hand-written)**")
        st.code(q["gold_trc"], language="text")
    if e.get("fewshot_ids"):
        st.caption("Few-shot examples (other databases): " + ", ".join(e["fewshot_ids"]))
    st.markdown("**Translated SQL**")


def page_ask():
    st.header("Ask a new question")
    st.caption("Live answers on any Spider database. The rule-based heuristic always runs; Mistral-7B "
               "direct SQL and Text → TRC → SQL run when Ollama is serving `mistral` locally.")
    dbs = sorted(schemas())
    c1, c2 = st.columns([1, 3])
    db = c1.selectbox("Database", dbs, index=dbs.index("concert_singer") if "concert_singer" in dbs else 0)
    question = c2.text_input("Question", "What are the names of singers older than 30?")
    with st.expander("Database schema"):
        st.code(serialize_schema(schema_entries()[db]), language="text")
    live = ollama_up()
    st.caption("Ollama: " + ("connected ✅" if live else "not running · only the heuristic answers live"))
    if not st.button("Answer", type="primary"):
        return

    cols = st.columns(3 if live else 1)
    with cols[0]:
        st.markdown("**Heuristic (rules)**")
        sql = heuristic_backend().generate((db, question)) or None
        st.code(sql or "-- no SQL", language="sql")
        show_result(run(db, sql), key="ask-heuristic")
    if not live:
        return
    from text2sql.inference import OllamaBackend, extract_sql

    backend = OllamaBackend()
    with cols[1]:
        st.markdown("**Mistral-7B, direct SQL**")
        with st.spinner("Mistral is writing SQL..."):
            reply = backend.generate(backend.build_prompt(schema_entries()[db], question))
        sql = extract_sql(reply)
        st.code(sql or "-- no SQL", language="sql")
        show_result(run(db, sql), key="ask-mistral")
    with cols[2]:
        st.markdown("**Mistral-7B, Text → TRC → SQL**")
        from text2sql.spider import Example
        from text2sql.trc_gold import load_gold_trc
        from text2sql.trc_pipeline import run_trc_example

        example = Example(id="live", split="dev", index=-1, source_file="", db_id=db, question=question,
                          gold_sql="", spider_sql={})
        with st.spinner("Mistral is writing TRC..."):
            line = run_trc_example(example, schemas()[db], schema_entries()[db], backend, load_gold_trc(), db_path(db))
        for k, t in enumerate((line.get("intermediate") or {}).get("tries") or [], start=1):
            gate = t.get("gate_failed")
            st.markdown(f"Try {k}: " + ("passed ✅" if not gate else f"{GATE_NAMES.get(gate, gate)} ❌"))
            st.code(t.get("trc") or "-- no TRC", language="text")
            if t.get("error"):
                st.caption(t["error"])
        st.code(line.get("pred_sql") or "-- no SQL (gate failure)", language="sql")
        show_result(run(db, line.get("pred_sql")), key="ask-trc")


def page_trc():
    st.header("TRC playground")
    st.caption("Tuple Relational Calculus → gates G1 parse, G2 schema, G3 scope → deterministic SQL → G4 execute. "
               "Pick a question to load its hand-written gold TRC, then edit it to see the gates react.")
    data = [q for q in bundle() if q["gold_trc"]]
    q = st.selectbox("Start from a TRC-subset question", data,
                     format_func=lambda x: f"{x['id']} · {x['db_id']} · {x['question']}")
    db = q["db_id"]
    with st.expander("Database schema"):
        st.code(serialize_schema(schema_entries()[db]), language="text")
    with st.expander("TRC syntax in one minute"):
        st.markdown(
            "- `{ s.name | singer(s) AND s.age > 30 }`: names of singers older than 30\n"
            "- `singer(s)` binds tuple variable `s` to the relation; project with `s.attr`\n"
            "- join by linking variables: `sc.singer_id = s.singer_id`\n"
            "- `EXISTS v (rel(v) AND ...)` for relations only tested for existence (at most 2 levels)\n"
            "- `AND`, `OR`, comparisons, `LIKE`, `BETWEEN`, `DISTINCT`; no aggregation, ORDER BY or NOT (G3)\n"
            "- full spec: `docs/trc_spec.md`")
    text = st.text_area("TRC", q["gold_trc"], height=120, key=f"trc-{q['id']}")
    result = compile_trc(text, schemas()[db])

    gates = st.columns(4)
    failed = result.gate
    for col, (gate, label) in zip(gates, [("G1", "G1 parse"), ("G2", "G2 schema"), ("G3", "G3 scope")]):
        if failed is None or int(failed[1]) > int(gate[1]):
            col.success(f"{label} ✅")
        elif failed == gate:
            col.error(f"{label} ❌")
        else:
            col.info(f"{label} · not reached")
    if not result.ok:
        gates[3].info("G4 execute · not reached")
        st.error(result.error_message())
        st.caption("In the pipeline this message is sent back to the model for one repair retry.")
        return
    executed = run(db, result.sql)
    (gates[3].success if executed.ok else gates[3].error)("G4 execute " + ("✅" if executed.ok else "❌"))
    st.markdown("**Translated SQL**")
    st.code(result.sql, language="sql")
    left, right = st.columns(2)
    with left:
        st.markdown("**Result of the translated SQL**")
        show_result(executed, key="trc-run", max_rows=10)
    with right:
        st.markdown("**Gold SQL result**")
        st.code(q["gold_sql"], language="sql")
        gold = run(db, q["gold_sql"])
        show_result(gold, key="trc-gold", max_rows=10)
    if executed.ok and gold.ok:
        same = sorted(map(repr, executed.rows or [])) == sorted(map(repr, gold.rows or []))
        (st.success if same else st.warning)("Same rows as gold ✅" if same else "Rows differ from gold")


def _bar(df, x, y, title, x_title, sort=None, color=V.CATEGORICAL[0], domain=(0, 100), tooltip=None, fmt=".1f"):
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(domain=list(domain)), axis=alt.Axis(tickCount=5)),
        y=alt.Y(f"{y}:N", title=None, sort=sort, axis=alt.Axis(labelLimit=420)),
        tooltip=tooltip or [y, alt.Tooltip(f"{x}:Q", format=fmt)],
    )
    bars = base.mark_bar(color=color, cornerRadiusEnd=4, height={"band": 0.6})
    text = base.mark_text(align="left", dx=4, color=V.INK["primary"]).encode(text=alt.Text(f"{x}:Q", format=fmt))
    return (bars + text).properties(title=title, height=alt.Step(34))


def page_dashboard():
    st.header("Results dashboard")
    data = bundle()
    tab1, tab2, tab3 = st.tabs(["RQ1 · four systems", "RQ2 · QLoRA", "RQ3 · TRC"])

    with tab1:
        df = V.overall(data, V.RQ1_SYSTEMS)
        long = df.melt(id_vars=["label"], value_vars=["ex", "em", "val"], var_name="metric", value_name="pct")
        long["metric"] = long["metric"].map({"ex": "EX", "em": "EM", "val": "VAL"})
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("label:N", title=None, sort=[V.SYSTEM_LABELS[s] for s in V.RQ1_SYSTEMS], axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("metric:N", sort=["EX", "EM", "VAL"]),
            y=alt.Y("pct:Q", title="% of 1,034 dev queries", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("metric:N", sort=["EX", "EM", "VAL"], legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(domain=["EX", "EM", "VAL"], range=V.CATEGORICAL[:3])),
            tooltip=["label", "metric", alt.Tooltip("pct:Q", format=".1f")],
        ).properties(height=320, title="EX, EM and VAL on Spider dev")
        st.altair_chart(chart, use_container_width=True)

        struct = V.by_structure(data, V.RQ1_SYSTEMS)
        heat = alt.Chart(struct).encode(
            x=alt.X("label:N", title=None, sort=[V.SYSTEM_LABELS[s] for s in V.RQ1_SYSTEMS], axis=alt.Axis(orient="top", labelAngle=0)),
            y=alt.Y("structure:N", title=None, sort=list(V.STRUCTURE_DISPLAY_NAMES.values())),
            tooltip=["structure", "label", "n", alt.Tooltip("ex:Q", format=".1f", title="EX %")],
        )
        st.altair_chart((heat.mark_rect().encode(color=alt.Color("ex:Q", title="EX %",
                                                                    scale=alt.Scale(range=V.BLUE_RAMP, domain=[0, 80])))
                         + heat.mark_text().encode(text=alt.Text("ex:Q", format=".0f"),
                                                   color=alt.condition("datum.ex >= 45", alt.value("white"),
                                                                       alt.value(V.INK["primary"]))))
                        .properties(height=380, title="EX (%) by gold SQL structure"), use_container_width=True)

        cats = V.categories(data, V.RQ1_SYSTEMS)
        st.altair_chart(_stacked_categories(cats, "Why each system fails (primary category, % of failures)"),
                        use_container_width=True)
        st.dataframe(df[["label", "ex", "em", "val"]].round(1).rename(columns={"label": "System", "ex": "EX",
                                                                              "em": "EM", "val": "VAL"}),
                     hide_index=True)

    with tab2:
        df = V.overall(data, V.RQ2_SYSTEMS)
        st.dataframe(df[["label", "ex", "em", "val"]].round(1).rename(columns={"label": "System", "ex": "EX",
                                                                              "em": "EM", "val": "VAL"}),
                     hide_index=True)
        struct = V.by_structure(data, V.RQ2_SYSTEMS)
        chart = alt.Chart(struct).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("structure:N", title=None, sort=list(V.STRUCTURE_DISPLAY_NAMES.values()), axis=alt.Axis(labelLimit=300)),
            yOffset=alt.YOffset("label:N", sort=[V.SYSTEM_LABELS[s] for s in V.RQ2_SYSTEMS]),
            x=alt.X("ex:Q", title="EX (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("label:N", legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(domain=[V.SYSTEM_LABELS[s] for s in V.RQ2_SYSTEMS], range=V.CATEGORICAL[:2])),
            tooltip=["structure", "label", "n", alt.Tooltip("ex:Q", format=".1f")],
        ).properties(height=alt.Step(14), title="EX by gold SQL structure, base vs QLoRA")
        st.altair_chart(chart, use_container_width=True)
        fix = V.qlora_fix_rates(data)
        fix = fix[fix["base_failures"] >= 10]
        st.altair_chart(_bar(fix, "fix_rate", "category_label", "Share of base failures QLoRA fixes, by category",
                             "% fixed", sort="-x", tooltip=["category_label", "base_failures", "fixed",
                                                            alt.Tooltip("fix_rate:Q", format=".1f")]),
                        use_container_width=True)
        st.altair_chart(_stacked_categories(V.categories(data, V.RQ2_SYSTEMS),
                                            "Failure categories before and after fine-tuning"), use_container_width=True)

    with tab3:
        ids = V.held_out_ids(data)
        df = V.overall(data, V.RQ3_SYSTEMS, ids)
        st.altair_chart(_bar(df, "ex", "label", "EX on the 244 held-out TRC questions", "EX (%)",
                             sort=[V.SYSTEM_LABELS[s] for s in V.RQ3_SYSTEMS]), use_container_width=True)
        funnel = V.trc_funnel(data, ids)
        st.altair_chart(_bar(funnel, "count", "stage", "Where TRC loses questions", "held-out questions",
                             sort=list(funnel["stage"]), domain=(0, 260), fmt="d",
                             tooltip=["stage", "count", alt.Tooltip("share:Q", format=".1f", title="%")]),
                        use_container_width=True)
        errors = V.gate_error_types()
        st.altair_chart(_bar(errors, "count", "label", "What stopped the TRC gate failures", "queries",
                             sort="-x", domain=(0, 35), fmt="d"), use_container_width=True)
        st.caption("Full tables: reports/rq3/rq3_tables.md · written findings: reports/rq3/findings.md")


def _stacked_categories(df, title):
    order = [V.CHART_CATEGORY_LABELS[c] for c in V.CHART_CATEGORIES]
    return alt.Chart(df).mark_bar(stroke=V.INK["surface"], strokeWidth=2).encode(
        y=alt.Y("label:N", title=None, sort=list(dict.fromkeys(df["label"])), axis=alt.Axis(labelLimit=300)),
        x=alt.X("share:Q", title="% of failed queries", stack="zero", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("category_label:N", sort=order, title=None,
                        legend=alt.Legend(orient="bottom", columns=4, labelLimit=320),
                        scale=alt.Scale(domain=order, range=V.CATEGORICAL)),
        order=alt.Order("category_order:Q"),
        tooltip=["label", "category_label", "count", alt.Tooltip("share:Q", format=".1f")],
    ).transform_calculate(
        category_order="indexof(" + json.dumps(order) + ", datum.category_label)"
    ).properties(height=alt.Step(40), title=title)


def page_about():
    st.header("Failure-aware Text2SQL · Group 22 · Project 13")
    st.markdown(
        "CSE 573, Fall 2026 · Akshaya Nadathur, Akash Bagchi, Bruce Dong, Darren Ferrao\n\n"
        "**Research questions**\n"
        "1. How do classical and modern Text-to-SQL systems differ in how they fail, by SQL structure?\n"
        "2. Which failure categories does QLoRA fine-tuning fix?\n"
        "3. Does a Tuple Relational Calculus (TRC) intermediate step beat direct SQL generation?\n\n"
        f"Code, data scripts and evaluations: [{GITHUB}]({GITHUB})")
    st.caption(f"Spider data: {data_root()}")


PAGES = {"Question explorer": page_explorer, "Ask a new question": page_ask, "TRC playground": page_trc,
         "Results dashboard": page_dashboard, "About": page_about}

with st.sidebar:
    st.title("Text2SQL demo")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption("Group 22 · CSE 573 · Fall 2026")
if not (data_root() / "tables.json").is_file():
    st.error("Spider is not downloaded. Run `python scripts/download_spider.py` first.")
    st.stop()
PAGES[choice]()
