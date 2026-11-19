"""Tests for text2sql.heuristic.

The database and every question below are hand-written FIXTURES shaped like Spider's
concert_singer; none of them come from Spider, so the tests run without the download.
"""

import json
import sqlite3

import pytest

from text2sql.heuristic import HeuristicBackend, HeuristicParser, quote_ident, sql_literal
from text2sql.sql_runner import run_query

TABLES = {
    "stadium": [("Stadium_ID", "number"), ("Name", "text"), ("Location", "text"), ("Capacity", "number")],
    "singer": [("Singer_ID", "number"), ("Name", "text"), ("Country", "text"), ("Age", "number")],
    "concert": [("concert_ID", "number"), ("concert_Name", "text"), ("Year", "number"), ("Stadium_ID", "number")],
    "singer_in_concert": [("concert_ID", "number"), ("Singer_ID", "number")],
}
ROWS = {
    "stadium": [(1, "Hampden Park", "Glasgow", 52000), (2, "Balmoor", "Peterhead", 4000), (3, "Glebe Park", "Brechin", 3960)],
    "singer": [(1, "Joe Sharp", "Netherlands", 52), (2, "Timbaland", "United States", 32), (3, "Justin Brown", "France", 29), (4, "Rose White", "France", 41)],
    "concert": [(1, "Auditions", 2014, 1), (2, "Super bootcamp", 2014, 2), (3, "Home Visits", 2015, 1)],
    "singer_in_concert": [(1, 2), (1, 3), (2, 3), (3, 1)],
}
FOREIGN_KEYS = [("concert", "Stadium_ID", "stadium", "Stadium_ID"), ("singer_in_concert", "concert_ID", "concert", "concert_ID"), ("singer_in_concert", "Singer_ID", "singer", "Singer_ID")]


@pytest.fixture(scope="module")
def spider_root(tmp_path_factory):
    """A one-database Spider folder: tables.json plus database/concerts/concerts.sqlite."""
    root = tmp_path_factory.mktemp("spider")
    names = list(TABLES)
    columns = [[-1, "*"]] + [[names.index(t), c] for t in names for c, _ in TABLES[t]]
    position = {(names[t], c): i for i, (t, c) in enumerate(columns) if t >= 0}
    entry = {
        "db_id": "concerts",
        "table_names_original": names,
        "table_names": [n.replace("_", " ") for n in names],
        "column_names_original": columns,
        "column_names": [[t, c.replace("_", " ").lower()] for t, c in columns],
        "column_types": ["text"] + [ty for t in names for _, ty in TABLES[t]],
        "primary_keys": [position[(t, TABLES[t][0][0])] for t in ("stadium", "singer", "concert")],
        "foreign_keys": [[position[(a, b)], position[(c, d)]] for a, b, c, d in FOREIGN_KEYS],
    }
    (root / "tables.json").write_text(json.dumps([entry]))
    db_dir = root / "database" / "concerts"
    db_dir.mkdir(parents=True)
    connection = sqlite3.connect(db_dir / "concerts.sqlite")
    for table, cols in TABLES.items():
        connection.execute(f"CREATE TABLE {table} ({', '.join(c for c, _ in cols)})")
        connection.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' for _ in cols)})", ROWS[table])
    connection.commit()
    connection.close()
    return root


@pytest.fixture(scope="module")
def parser(spider_root):
    return HeuristicParser(spider_root)


# (FIXTURE question, expected SQL)
CASES = [
    # bare count
    ("How many singers are there?", "SELECT count(*) FROM singer"),
    # several aggregates on one column, with a value read from the database
    ("What is the average and maximum age of singers from France?", "SELECT avg(Age), max(Age) FROM singer WHERE Country = 'France'"),
    # count per group
    ("How many singers are from each country?", "SELECT Country, count(*) FROM singer GROUP BY Country"),
    # number with an operator cue
    ("List the names of singers older than 40.", "SELECT Name FROM singer WHERE Age > 40"),
    # BETWEEN
    ("Show the names of stadiums with capacity between 4000 and 60000.", "SELECT Name FROM stadium WHERE Capacity BETWEEN 4000 AND 60000"),
    # superlative that sorts
    ("What is the name of the stadium with the highest capacity?", "SELECT Name FROM stadium ORDER BY Capacity DESC LIMIT 1"),
    # superlative that asks for a value
    ("What is the highest capacity?", "SELECT max(Capacity) FROM stadium"),
    # age superlative with no column named
    ("What is the name of the youngest singer?", "SELECT Name FROM singer ORDER BY Age ASC LIMIT 1"),
    # explicit order with a direction
    ("Show the names and ages of singers ordered by age from the oldest to the youngest.", "SELECT Name, Age FROM singer ORDER BY Age DESC"),
    # comparison with the average
    ("Show the names of singers whose age is above the average age.", "SELECT Name FROM singer WHERE Age > (SELECT avg(Age) FROM singer)"),
    # most + count, grouped
    ("Which year has the most concerts?", "SELECT Year FROM concert GROUP BY Year ORDER BY count(*) DESC LIMIT 1"),
    # "at least" is an operator, not a superlative; a number word counts after it
    ("Which countries have at least two singers?", "SELECT Country FROM singer GROUP BY Country HAVING count(*) >= 2"),
    # two values joined by OR
    ("How many concerts were there in 2014 or 2015?", "SELECT count(*) FROM concert WHERE Year = 2014 OR Year = 2015"),
    # join through a foreign key
    ("Show the concert names for stadiums located in Glasgow.", "SELECT concert.concert_Name FROM concert JOIN stadium ON concert.Stadium_ID = stadium.Stadium_ID WHERE stadium.Location = 'Glasgow'"),
    # negation becomes NOT IN
    ("What are the names of stadiums without any concert?", "SELECT Name FROM stadium WHERE Stadium_ID NOT IN (SELECT Stadium_ID FROM concert)"),
]


@pytest.mark.parametrize("question,expected", CASES)
def test_predict(parser, question, expected):
    assert parser.predict("concerts", question) == expected


@pytest.mark.parametrize("question,_", CASES)
def test_predictions_run(parser, spider_root, question, _):
    result = run_query(spider_root / "database" / "concerts" / "concerts.sqlite", parser.predict("concerts", question))
    assert result.ok, result.error


def test_join_path_goes_through_bridge_table(parser):
    path = parser.index("concerts").join_path("singer", {"concert"})
    assert [(a, b) for a, _, b, _ in path] == [("singer", "singer_in_concert"), ("singer_in_concert", "concert")]


def test_question_with_nothing_linkable_still_gives_sql(parser):
    sql = parser.predict("concerts", "Hello?")
    assert sql.startswith("SELECT ") and " FROM " in sql


def test_backend_shape(spider_root):
    backend = HeuristicBackend(spider_root)
    entry = json.loads((spider_root / "tables.json").read_text())[0]
    prompt = backend.build_prompt(entry, "How many singers are there?")
    assert backend.generate(prompt) == "SELECT count(*) FROM singer"
    assert backend.name == "heuristic"


def test_quoting():
    assert quote_ident("Name") == "Name"
    assert quote_ident("Home Town") == '"Home Town"'
    assert sql_literal("O'Brien") == "'O''Brien'"
    assert sql_literal(3) == "3"
