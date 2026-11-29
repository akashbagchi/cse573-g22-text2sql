import json
from types import SimpleNamespace

import pytest

from text2sql.sql_tagger import tag_sql
from text2sql.structure_metrics import (
    get_categories,
    load_tagged_records,
    summarize_by_structure,
    format_structure_table,
)


# --------------------------------------------------
# Structure categories
# --------------------------------------------------


def test_get_categories():
    sql = """
        SELECT country, COUNT(*)
        FROM singer
        GROUP BY country
    """

    tags = tag_sql(sql)

    assert get_categories(tags) == [
        "aggregation",
        "group_by",
    ]


def test_simple_category():
    tags = tag_sql("SELECT name FROM singer")

    assert get_categories(tags) == ["simple"]


def test_multiple_categories():
    sql = """
        SELECT s.name, COUNT(*)
        FROM singer AS s
        JOIN singer_in_concert AS c
            ON s.singer_id = c.singer_id
        GROUP BY s.name
        HAVING COUNT(*) > 1
        ORDER BY COUNT(*) DESC
        LIMIT 5
    """

    categories = get_categories(tag_sql(sql))

    assert set(categories) == {
        "join",
        "aggregation",
        "group_by",
        "having",
        "order_by",
        "limit",
    }


# --------------------------------------------------
# Tagged dataset loading
# --------------------------------------------------


def test_load_tagged_records(tmp_path):
    path = tmp_path / "dev_tagged.jsonl"

    records = [
        {
            "id": "dev_0000",
            "gold_sql": "SELECT COUNT(*) FROM singer",
            "structure_tags": tag_sql(
                "SELECT COUNT(*) FROM singer"
            ),
        },
        {
            "id": "dev_0001",
            "gold_sql": "SELECT name FROM singer",
            "structure_tags": tag_sql(
                "SELECT name FROM singer"
            ),
        },
    ]

    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records),
        encoding="utf-8",
    )

    loaded = load_tagged_records(path)

    assert len(loaded) == 2
    assert loaded["dev_0000"] == records[0]
    assert loaded["dev_0001"] == records[1]


def test_duplicate_ids(tmp_path):
    path = tmp_path / "dev_tagged.jsonl"

    record = {"id": "dev_0000"}

    path.write_text(
        (json.dumps(record) + "\n") * 2,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate tagged ID"):
        load_tagged_records(path)


def test_missing_tagged_file(tmp_path):
    path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        load_tagged_records(path)


# --------------------------------------------------
# Shared test data
# --------------------------------------------------


@pytest.fixture
def structure_report():
    tagged_records = {
        "dev_0000": {
            "structure_tags": tag_sql(
                "SELECT COUNT(*) FROM singer"
            ),
        },
        "dev_0001": {
            "structure_tags": tag_sql(
                "SELECT COUNT(*) FROM singer"
            ),
        },
        "dev_0002": {
            "structure_tags": tag_sql(
                "SELECT name FROM singer ORDER BY age DESC"
            ),
        },
        "dev_0010": {
            "structure_tags": tag_sql(
                "SELECT country, COUNT(*) "
                "FROM singer GROUP BY country"
            ),
        },
    }

    # Reverse the order to verify matching by ID,
    # rather than by record position.
    scores_by_id = {
        "dev_0010": SimpleNamespace(em=0, ex=1, val=1),
        "dev_0002": SimpleNamespace(em=1, ex=1, val=1),
        "dev_0001": SimpleNamespace(em=0, ex=0, val=1),
        "dev_0000": SimpleNamespace(em=1, ex=1, val=1),
    }

    return summarize_by_structure(
        scores_by_id,
        tagged_records,
    )


# --------------------------------------------------
# Accuracy by structure
# --------------------------------------------------


def test_accuracy_by_structure(structure_report):
    metrics = structure_report["by_structure"]

    aggregation = metrics["aggregation"]

    assert aggregation["count"] == 3
    assert aggregation["em"] == pytest.approx(1 / 3)
    assert aggregation["ex"] == pytest.approx(2 / 3)
    assert aggregation["val"] == 1.0

    assert metrics["group_by"] == {
        "count": 1,
        "em": 0.0,
        "ex": 1.0,
        "val": 1.0,
    }

    assert metrics["order_by"] == {
        "count": 1,
        "em": 1.0,
        "ex": 1.0,
        "val": 1.0,
    }


def test_empty_category(structure_report):
    assert structure_report["by_structure"]["join"] == {
        "count": 0,
        "em": None,
        "ex": None,
        "val": None,
    }


def test_overlapping_categories(structure_report):
    metrics = structure_report["by_structure"]

    total_category_count = sum(
        values["count"]
        for values in metrics.values()
    )

    # Four evaluated examples, but one belongs to
    # both aggregation and GROUP BY.
    assert total_category_count == 5
    assert structure_report["structure_coverage"]["evaluated"] == 4


# --------------------------------------------------
# Structure coverage
# --------------------------------------------------


def test_structure_coverage(structure_report):
    assert structure_report["structure_coverage"] == {
        "evaluated": 4,
        "matched": 4,
        "unmatched_ids": [],
        "untagged_ids": [],
    }


def test_missing_and_untagged_ids():
    tagged_records = {
        "dev_0000": {
            "structure_tags": tag_sql(
                "SELECT COUNT(*) FROM singer"
            ),
        },
        "dev_0001": {
            "structure_tags": None,
        },
    }

    scores_by_id = {
        "dev_0000": SimpleNamespace(em=1, ex=1, val=1),
        "dev_0001": SimpleNamespace(em=0, ex=0, val=0),
        "dev_9999": SimpleNamespace(em=0, ex=0, val=0),
    }

    report = summarize_by_structure(
        scores_by_id,
        tagged_records,
    )

    assert report["structure_coverage"] == {
        "evaluated": 3,
        "matched": 1,
        "unmatched_ids": ["dev_9999"],
        "untagged_ids": ["dev_0001"],
    }

    assert report["by_structure"]["aggregation"] == {
        "count": 1,
        "em": 1.0,
        "ex": 1.0,
        "val": 1.0,
    }

    table = format_structure_table(report)

    assert "33.3%" in table
    assert "INCOMPLETE" in table


def test_partial_evaluation():
    tagged_records = {
        "dev_0000": {
            "structure_tags": tag_sql(
                "SELECT COUNT(*) FROM singer"
            ),
        },
        "dev_0001": {
            "structure_tags": tag_sql(
                "SELECT COUNT(*) FROM singer"
            ),
        },
    }

    scores_by_id = {
        "dev_0000": SimpleNamespace(em=1, ex=1, val=1),
    }

    report = summarize_by_structure(
        scores_by_id,
        tagged_records,
    )

    assert report["by_structure"]["aggregation"] == {
        "count": 1,
        "em": 1.0,
        "ex": 1.0,
        "val": 1.0,
    }

    assert report["structure_coverage"]["evaluated"] == 1
    assert report["structure_coverage"]["matched"] == 1


# --------------------------------------------------
# Markdown table formatting
# --------------------------------------------------


def test_format_structure_table(structure_report):
    table = format_structure_table(structure_report)

    assert "Accuracy by SQL Structure" in table
    assert "EM (%)" in table
    assert "EX (%)" in table
    assert "VAL (%)" in table

    assert (
        "| Aggregation     |     3 |   33.3 |   66.7 |   100.0 |"
        in table
    )

    assert (
        "| GROUP BY        |     1 |    0.0 |  100.0 |   100.0 |"
        in table
    )

    assert "N/A" in table
    assert "Structure Coverage" in table
    assert "100.0%" in table
    assert "COMPLETE" in table

    # Verify that all Markdown table rows have equal width.
    rows = [
        line
        for line in table.splitlines()
        if line.startswith("|")
    ]

    assert len({len(row) for row in rows}) == 1


def test_hide_empty_categories(structure_report):
    table = format_structure_table(
        structure_report,
        hide_empty=True,
    )

    assert "Aggregation" in table
    assert "GROUP BY" in table
    assert "ORDER BY" in table

    assert "Multiple JOINs" not in table
    assert "Nested Query" not in table
    assert "HAVING" not in table
    assert "N/A" not in table

    assert "100.0%" in table
    assert "COMPLETE" in table


def test_empty_evaluation():
    report = summarize_by_structure({}, {})

    coverage = report["structure_coverage"]

    assert coverage["evaluated"] == 0
    assert coverage["matched"] == 0
    assert coverage["unmatched_ids"] == []
    assert coverage["untagged_ids"] == []

    for values in report["by_structure"].values():
        assert values == {
            "count": 0,
            "em": None,
            "ex": None,
            "val": None,
        }

    table = format_structure_table(report)

    assert "NO DATA" in table
    assert "N/A" in table
