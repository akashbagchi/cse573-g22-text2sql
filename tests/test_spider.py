import json

import pytest

from text2sql.spider import data_root, db_path, load_examples, load_schemas


def record(db_id, question):
    return {"db_id": db_id, "question": question, "query": f"SELECT '{question}'", "sql": {"marker": question}}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "train_spider.json").write_text(json.dumps([record("a", "q0"), record("a", "q1")]))
    (tmp_path / "train_others.json").write_text(json.dumps([record("b", "q2")]))
    (tmp_path / "dev.json").write_text(json.dumps([record("c", "q3")]))
    (tmp_path / "tables.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "shop",
                    "table_names_original": ["Orders", "Cust"],
                    "table_names": ["orders", "customer"],
                    "column_names_original": [[-1, "*"], [0, "OID"], [0, "CID"], [1, "ID"]],
                    "column_names": [[-1, "*"], [0, "order id"], [0, "customer id"], [1, "id"]],
                    "column_types": ["text", "number", "number", "number"],
                    "primary_keys": [1, 3],
                    "foreign_keys": [[2, 3]],
                }
            ]
        )
    )
    return tmp_path


def test_train_concatenates_files_with_continuous_ids(root):
    examples = load_examples("train", root)
    assert [e.id for e in examples] == ["train_0000", "train_0001", "train_0002"]
    assert [e.source_file for e in examples] == ["train_spider.json", "train_spider.json", "train_others.json"]


def test_example_fields(root):
    example = load_examples("dev", root)[0]
    assert (example.id, example.split, example.index) == ("dev_0000", "dev", 0)
    assert (example.db_id, example.question, example.gold_sql) == ("c", "q3", "SELECT 'q3'")
    assert example.spider_sql == {"marker": "q3"}


def test_unknown_split_is_rejected(root):
    with pytest.raises(ValueError):
        load_examples("test", root)


def test_schema_shape(root):
    schema = load_schemas(root)["shop"]
    assert [t.name for t in schema.tables] == ["Orders", "Cust"]
    assert [t.display_name for t in schema.tables] == ["orders", "customer"]

    orders = schema.tables[0]
    assert [c.name for c in orders.columns] == ["OID", "CID"]  # no "*" placeholder
    assert orders.columns[1].display_name == "customer id"
    assert orders.columns[1].type == "number"
    assert [c.is_primary_key for c in orders.columns] == [True, False]

    key = schema.foreign_keys[0]
    assert (key.table, key.column, key.ref_table, key.ref_column) == ("Orders", "CID", "Cust", "ID")


def test_spider_dir_environment_override(root, monkeypatch):
    monkeypatch.setenv("SPIDER_DIR", str(root))
    assert data_root() == root
    assert db_path("x") == root / "database" / "x" / "x.sqlite"


@pytest.mark.skipif(not (data_root() / "dev.json").exists(), reason="Spider not downloaded")
def test_real_spider_counts_and_ids():
    dev, train, schemas = load_examples("dev"), load_examples("train"), load_schemas()
    assert (len(dev), len(train), len(schemas)) == (1034, 8659, 166)
    assert dev[42].id == "dev_0042"
    assert len({e.id for e in dev + train}) == 1034 + 8659
    assert {e.db_id for e in dev + train} <= set(schemas)
    # Spider's database-level split: dev schemas never appear in training.
    assert not {e.db_id for e in dev} & {e.db_id for e in train}
