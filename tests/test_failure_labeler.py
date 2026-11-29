from collections import Counter

import pytest

from text2sql.failure_labeler import (
    classify_execution_error,
    extract_aggregate_functions,
    compare_sql_structures,
    validate_sql_syntax,
    label_failure,
    generate_failure_report,
    format_failure_report,
)


# --------------------------------------------------
# Execution error classification
# --------------------------------------------------


@pytest.mark.parametrize(
    "status,error,expected",
    [
        ("ok", None, []),
        (
            "error",
            "no such table: fake_table",
            ["execution_error", "hallucinated_table"],
        ),
        (
            "error",
            "no such column: fake_column",
            ["execution_error", "hallucinated_column"],
        ),
        (
            "error",
            'near "SELECT": syntax error',
            ["execution_error", "syntax_error"],
        ),
        (
            "error",
            "incomplete input",
            ["execution_error", "syntax_error"],
        ),
        (
            "error",
            "unrecognized token",
            ["execution_error", "syntax_error"],
        ),
        ("timeout", None, ["execution_timeout"]),
        (
            "error",
            "unknown execution error",
            ["execution_error"],
        ),
        ("error", None, ["execution_error"]),
    ],
)
def test_classify_execution_error(status, error, expected):
    assert classify_execution_error(status, error) == expected


# --------------------------------------------------
# Aggregate function extraction
# --------------------------------------------------


@pytest.mark.parametrize(
    "sql,expected",
    [
        (
            "SELECT COUNT(*) FROM singer",
            {"COUNT": 1},
        ),
        (
            "SELECT MAX(age), MIN(age) FROM singer",
            {"MAX": 1, "MIN": 1},
        ),
        (
            "SELECT COUNT(age), COUNT(name) FROM singer",
            {"COUNT": 2},
        ),
        (
            "SELECT name FROM singer",
            {},
        ),
        (
            "SELECT name FROM singer "
            "WHERE age > (SELECT AVG(age) FROM singer)",
            {"AVG": 1},
        ),
    ],
)
def test_extract_aggregate_functions(sql, expected):
    assert extract_aggregate_functions(sql) == Counter(expected)


# --------------------------------------------------
# SQL structure comparison
# --------------------------------------------------


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        (
            "SELECT name FROM singer",
            "SELECT name FROM singer",
            [],
        ),
        (
            "SELECT COUNT(*) FROM singer",
            "SELECT name FROM singer",
            ["aggregation_mismatch"],
        ),
        (
            "SELECT MAX(age) FROM singer",
            "SELECT MIN(age) FROM singer",
            ["aggregation_mismatch"],
        ),
        (
            "SELECT COUNT(age), COUNT(name) FROM singer",
            "SELECT COUNT(age) FROM singer",
            ["aggregation_mismatch"],
        ),
        (
            "SELECT a.name FROM a JOIN b ON a.id = b.id",
            "SELECT name FROM a",
            ["join_mismatch"],
        ),
        (
            "SELECT country, COUNT(*) FROM singer "
            "GROUP BY country",
            "SELECT COUNT(*) FROM singer",
            ["group_by_mismatch"],
        ),
        (
            "SELECT country, COUNT(*) FROM singer "
            "GROUP BY country HAVING COUNT(*) > 1",
            "SELECT country, COUNT(*) FROM singer "
            "GROUP BY country",
            ["having_mismatch", "aggregation_mismatch"],
        ),
        (
            "SELECT name FROM singer "
            "WHERE age > (SELECT AVG(age) FROM singer)",
            "SELECT name FROM singer WHERE age > 30",
            ["aggregation_mismatch", "nesting_mismatch"],
        ),
        (
            "SELECT id FROM a UNION SELECT id FROM b",
            "SELECT id FROM a",
            ["set_operation_mismatch"],
        ),
        (
            "SELECT name FROM singer ORDER BY age",
            "SELECT name FROM singer",
            ["order_by_mismatch"],
        ),
        (
            "SELECT name FROM singer LIMIT 1",
            "SELECT name FROM singer",
            ["limit_mismatch"],
        ),
        (
            "SELECT country, COUNT(*) FROM singer "
            "GROUP BY country",
            "SELECT country FROM singer",
            ["aggregation_mismatch", "group_by_mismatch"],
        ),
        (
            "SELECT MAX(age), MIN(age) FROM singer",
            "SELECT MIN(age), MAX(age) FROM singer",
            [],
        ),
        (
            "SELECT name FROM singer WHERE age > 30",
            "SELECT name FROM singer WHERE age > 20",
            [],
        ),
        (
            "SELECT MAX(age) FROM singer",
            "SELECT MAX(height) FROM singer",
            [],
        ),
    ],
)
def test_compare_sql_structures(gold, pred, expected):
    assert compare_sql_structures(gold, pred) == expected


# --------------------------------------------------
# SQL syntax validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM singer",
        "SELECT COUNT(*) FROM singer",
        "SELECT a.name FROM a JOIN b ON a.id = b.id",
        "SELECT name FROM fake_table",
        "SELECT fake_column FROM singer",
    ],
)
def test_valid_sql(sql):
    valid, error = validate_sql_syntax(sql)

    assert valid is True
    assert error is None


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT FROM WHERE",
        "SELECT COUNT( FROM singer",
        "SELECT * FROM singer WHERE name = 'John",
        "",
        "   ",
        None,
    ],
)
def test_invalid_sql(sql):
    valid, error = validate_sql_syntax(sql)

    assert valid is False
    assert error is not None


# --------------------------------------------------
# Individual failure labeling
# --------------------------------------------------


def test_correct_prediction():
    labels = label_failure(
        gold_sql="SELECT COUNT(*) FROM singer",
        pred_sql="SELECT COUNT(*) FROM singer",
        ex=1,
        exec_status="ok",
    )

    assert labels == []


def test_equivalent_prediction():
    labels = label_failure(
        gold_sql="SELECT MAX(age) FROM singer",
        pred_sql=(
            "SELECT age FROM singer "
            "ORDER BY age DESC LIMIT 1"
        ),
        ex=1,
        exec_status="ok",
    )

    assert labels == []


@pytest.mark.parametrize("pred_sql", [None, "", "   "])
def test_no_sql(pred_sql):
    labels = label_failure(
        gold_sql="SELECT name FROM singer",
        pred_sql=pred_sql,
        ex=0,
        exec_status="error",
    )

    assert labels == ["no_sql"]


def test_multiple_failure_labels():
    labels = label_failure(
        gold_sql="SELECT COUNT(*) FROM singer",
        pred_sql="SELECT name FROM fake_table",
        ex=0,
        exec_status="error",
        exec_error="no such table: fake_table",
    )

    assert labels == [
        "execution_error",
        "hallucinated_table",
        "aggregation_mismatch",
    ]


def test_syntax_error_without_duplicate_labels():
    labels = label_failure(
        gold_sql="SELECT name FROM singer",
        pred_sql="SELECT FROM WHERE",
        ex=0,
        exec_status="error",
        exec_error='near "WHERE": syntax error',
    )

    assert labels == [
        "execution_error",
        "syntax_error",
    ]

    assert len(labels) == len(set(labels))


def test_manual_review():
    labels = label_failure(
        gold_sql="SELECT name FROM singer WHERE age > 30",
        pred_sql="SELECT name FROM singer WHERE age > 20",
        ex=0,
        exec_status="ok",
    )

    assert labels == ["manual_review"]


def test_invalid_gold_sql():
    labels = label_failure(
        gold_sql="SELECT FROM WHERE",
        pred_sql="SELECT name FROM singer",
        ex=0,
        exec_status="ok",
    )

    assert "manual_review" in labels


# --------------------------------------------------
# Shared test fixtures
# --------------------------------------------------


@pytest.fixture
def prediction_records():
    return [
        {
            "id": "dev_0000",
            "gold_sql": "SELECT COUNT(*) FROM singer",
            "pred_sql": "SELECT COUNT(*) FROM singer",
            "ex": 1,
            "exec_status": "ok",
            "exec_error": None,
        },
        {
            "id": "dev_0001",
            "gold_sql": "SELECT COUNT(*) FROM singer",
            "pred_sql": "SELECT name FROM singer",
            "ex": 0,
            "exec_status": "ok",
            "exec_error": None,
        },
        {
            "id": "dev_0002",
            "gold_sql": "SELECT name FROM singer",
            "pred_sql": "SELECT name FROM fake_table",
            "ex": 0,
            "exec_status": "error",
            "exec_error": "no such table: fake_table",
        },
        {
            "id": "dev_0003",
            "gold_sql": "SELECT MAX(age) FROM singer",
            "pred_sql": "SELECT MIN(age) FROM singer",
            "ex": 0,
            "exec_status": "ok",
            "exec_error": None,
        },
        {
            "id": "dev_0004",
            "gold_sql": (
                "SELECT name FROM singer WHERE age > 30"
            ),
            "pred_sql": (
                "SELECT name FROM singer WHERE age > 20"
            ),
            "ex": 0,
            "exec_status": "ok",
            "exec_error": None,
        },
        {
            "id": "dev_0005",
            "gold_sql": "SELECT name FROM singer",
            "pred_sql": "SELECT name FROM singer",
            "ex": 0,
            "exec_status": "error",
            "exec_error": "unknown execution error",
        },
    ]


@pytest.fixture
def failure_report(prediction_records):
    return generate_failure_report(prediction_records)


# --------------------------------------------------
# Failure report generation
# --------------------------------------------------


def test_failure_summary(failure_report):
    summary = failure_report["summary"]

    assert summary["evaluated"] == 6
    assert summary["correct"] == 1
    assert summary["failed"] == 5
    assert summary["auto_labeled"] == 3
    assert summary["manual_review"] == 2

    assert summary["failure_rate"] == pytest.approx(5 / 6)
    assert summary["labeling_coverage"] == pytest.approx(3 / 5)


def test_failure_label_counts(failure_report):
    assert failure_report["label_counts"] == {
        "aggregation_mismatch": 2,
        "execution_error": 2,
        "manual_review": 2,
        "hallucinated_table": 1,
    }


def test_correct_predictions_excluded(failure_report):
    failure_ids = [
        record["id"]
        for record in failure_report["failures"]
    ]

    assert "dev_0000" not in failure_ids
    assert len(failure_ids) == 5


def test_manual_review_list(failure_report):
    review_ids = [
        record["id"]
        for record in failure_report["manual_review"]
    ]

    assert review_ids == ["dev_0004", "dev_0005"]

    assert failure_report["manual_review"][1][
        "failure_labels"
    ] == [
        "execution_error",
        "manual_review",
    ]


def test_original_records_preserved(prediction_records):
    report = generate_failure_report(prediction_records)

    for record in prediction_records:
        assert "failure_labels" not in record

    for failure in report["failures"]:
        original = next(
            record
            for record in prediction_records
            if record["id"] == failure["id"]
        )

        for key, value in original.items():
            assert failure[key] == value


def test_all_correct_report(prediction_records):
    report = generate_failure_report(
        [prediction_records[0]]
    )

    assert report["summary"] == {
        "evaluated": 1,
        "correct": 1,
        "failed": 0,
        "auto_labeled": 0,
        "manual_review": 0,
        "failure_rate": 0.0,
        "labeling_coverage": None,
    }

    assert report["label_counts"] == {}
    assert report["failures"] == []
    assert report["manual_review"] == []


def test_empty_report():
    report = generate_failure_report([])

    assert report["summary"] == {
        "evaluated": 0,
        "correct": 0,
        "failed": 0,
        "auto_labeled": 0,
        "manual_review": 0,
        "failure_rate": None,
        "labeling_coverage": None,
    }

    assert report["label_counts"] == {}
    assert report["failures"] == []
    assert report["manual_review"] == []


# --------------------------------------------------
# Failure report formatting
# --------------------------------------------------


def test_format_failure_report(failure_report):
    output = format_failure_report(failure_report)

    assert "Failure Analysis" in output
    assert "Failure Summary" in output
    assert "Failure Distribution" in output
    assert "Manual Review" in output

    assert "83.3%" in output
    assert "60.0%" in output

    assert "Aggregation Mismatch" in output
    assert "Hallucinated Table" in output

    assert "dev_0004" in output
    assert "dev_0005" in output

    assert "dev_0000" not in output


def test_failure_distribution_alignment(failure_report):
    output = format_failure_report(failure_report)

    distribution = output.split(
        "### Failure Distribution", 1
    )[1].split(
        "### Manual Review", 1
    )[0]

    rows = [
        line
        for line in distribution.splitlines()
        if line.startswith("|")
    ]

    assert len(rows) == 6
    assert len({len(row) for row in rows}) == 1


def test_format_all_correct(prediction_records):
    report = generate_failure_report(
        [prediction_records[0]]
    )

    output = format_failure_report(report)

    assert "0.0%" in output
    assert "No failures" in output
    assert "N/A" in output
    assert "No examples require manual review." in output


def test_format_empty_report():
    report = generate_failure_report([])
    output = format_failure_report(report)

    assert "No failures" in output
    assert "N/A" in output
    assert "No examples require manual review." in output
