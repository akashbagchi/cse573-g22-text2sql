"""The demo bundle, the chart tables and the Streamlit app."""

from pathlib import Path

import pytest

from text2sql.spider import data_root

pd = pytest.importorskip("pandas")
from text2sql import viz_data as V  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
HAVE_BUNDLE = V.BUNDLE_PATH.is_file()
HAVE_SPIDER = (data_root() / "tables.json").is_file()


@pytest.fixture(scope="module")
def bundle():
    if not HAVE_BUNDLE:
        pytest.skip("demo bundle not built (scripts/build_demo_data.py)")
    return V.load_bundle()


def test_bundle_covers_dev_and_systems(bundle):
    assert len(bundle) == 1034
    trc = [q for q in bundle if q["in_trc_subset"]]
    assert len(trc) == 259 and sum(q["held_out"] for q in trc) == 244
    for q in bundle:
        expected = 8 if q["in_trc_subset"] else 6
        assert len(q["systems"]) == expected, q["id"]


def test_chart_tables_match_the_reports(bundle):
    ex = V.overall(bundle, V.RQ1_SYSTEMS + V.RQ2_SYSTEMS).set_index("system")["ex"].round(1)
    assert ex.to_dict() == {"heuristic": 46.7, "bilstm": 7.2, "flant5": 50.4, "mistral7b": 55.3,
                            "mistral7b-hf": 58.1, "mistral7b-qlora": 75.0}
    held = V.overall(bundle, V.RQ3_SYSTEMS, V.held_out_ids(bundle)).set_index("system")["ex"].round(1)
    assert held.to_dict() == {"mistral7b": 65.6, "mistral7b-8shot": 60.7, "mistral7b-trc": 48.4,
                              "mistral7b-qlora": 78.7}
    funnel = V.trc_funnel(bundle, V.held_out_ids(bundle))
    assert list(funnel["count"]) == [244, 194, 155, 118]


def test_category_shares_add_up(bundle):
    cats = V.categories(bundle, V.RQ1_SYSTEMS)
    totals = cats.groupby("system")["share"].sum().round(6)
    assert set(totals) == {100.0}
    fix = V.qlora_fix_rates(bundle).set_index("category")
    assert fix.loc["syntax_execution", "fixed"] == 36 and fix.loc["syntax_execution", "base_failures"] == 50


@pytest.mark.skipif(not (HAVE_BUNDLE and HAVE_SPIDER), reason="needs Spider and the demo bundle")
def test_every_app_page_runs():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(REPO / "app" / "streamlit_app.py"), default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    for page in ["Question explorer", "Ask a new question", "TRC playground", "Results dashboard", "About"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, (page, app.exception)
    # the playground: a comma instead of AND stops at G1
    app.sidebar.radio[0].set_value("TRC playground").run()
    app.text_area[0].set_value("{ s.name | singer(s), s.age > 20 }").run()
    assert any("G1 parse check failed" in e.value for e in app.error)
