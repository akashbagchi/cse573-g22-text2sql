"""Tests for text2sql.bilstm.

Every question, schema and query below is a hand-written FIXTURE shaped like Spider;
none come from Spider, so these run without the download. The torch tests are skipped
when torch is not installed.
"""

import pytest

from text2sql.bilstm import (
    BOS_ID,
    EOS_ID,
    QUOTE,
    SEP,
    UNK_ID,
    TrainConfig,
    Vocab,
    build_vocabs,
    detokenize_sql,
    encode,
    source_tokens,
    split_by_database,
    tokenize_sql,
    tokenize_text,
)
from text2sql.inference import make_backend
from text2sql.schema_serializer import serialize_schema

SCHEMA_ENTRY = {
    "db_id": "concert_fixture",
    "table_names_original": ["singer", "concert"],
    "table_names": ["singer", "concert"],
    "column_names_original": [[-1, "*"], [0, "Singer_ID"], [0, "Name"], [0, "Country"], [0, "Age"], [1, "concert_ID"], [1, "Singer_ID"]],
    "column_names": [[-1, "*"], [0, "singer id"], [0, "name"], [0, "country"], [0, "age"], [1, "concert id"], [1, "singer id"]],
    "column_types": ["text", "number", "text", "text", "number", "number", "number"],
    "primary_keys": [1, 5],
    "foreign_keys": [[6, 1]],
}


# --------------------------------------------------------------------------- tokenization


def test_tokenize_sql_lowercases_outside_literals_and_keeps_case_inside():
    assert tokenize_sql('SELECT Name FROM singer WHERE Country = "United States"') == [
        "select", "name", "from", "singer", "where", "country", "=", QUOTE, "United", "States", QUOTE,
    ]


def test_tokenize_sql_operators_numbers_and_aliases():
    tokens = tokenize_sql("SELECT T1.name FROM singer AS T1 WHERE T1.age >= 3.5 AND T1.x != 2")
    assert tokens == [
        "select", "t1", ".", "name", "from", "singer", "as", "t1", "where", "t1", ".", "age", ">=", "3.5",
        "and", "t1", ".", "x", "!=", "2",
    ]


def test_tokenize_sql_single_quotes_and_escaped_quote():
    assert tokenize_sql("SELECT a FROM t WHERE b = 'it''s'") == ["select", "a", "from", "t", "where", "b", "=", QUOTE, "it's", QUOTE]
    assert detokenize_sql(tokenize_sql("SELECT a FROM t WHERE b = 'it''s'")) == "select a from t where b = 'it''s'"


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("SELECT count(*) FROM singer", "select count(*) from singer"),
        ("SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id",
         "select t1.name from singer as t1 join concert as t2 on t1.singer_id = t2.singer_id"),
        ('SELECT name FROM singer WHERE country = "United States"', "select name from singer where country = 'United States'"),
        ("SELECT name FROM singer WHERE name LIKE '%Joe%'", "select name from singer where name like '%Joe%'"),
        ("SELECT a, b FROM t WHERE c > 3.5 ORDER BY a DESC LIMIT 1", "select a, b from t where c > 3.5 order by a desc limit 1"),
        ("SELECT a FROM t WHERE b IN (SELECT b FROM u)", "select a from t where b in (select b from u)"),
    ],
)
def test_detokenize_round_trip(sql, expected):
    assert detokenize_sql(tokenize_sql(sql)) == expected


def test_detokenize_closes_an_open_literal_and_skips_specials():
    assert detokenize_sql(["select", "a", "<eos>", "from", "t", "where", "b", "=", QUOTE, "x"]) == "select a from t where b = 'x'"


def test_source_tokens_question_keeps_case_schema_lowercased_and_truncates():
    schema = serialize_schema(SCHEMA_ENTRY)
    tokens = source_tokens("How many singers from France?", schema)
    sep = tokens.index(SEP)
    assert tokens[:sep] == ["How", "many", "singers", "from", "France", "?"]
    assert "singer_id" in tokens[sep:] and "Singer_ID" not in tokens
    assert len(source_tokens("How many singers from France?", schema, max_len=10)) == 10


def test_tokenize_text_lower():
    assert tokenize_text("Show Names!", lower=True) == ["show", "names", "!"]


# --------------------------------------------------------------------------- vocab and encoding


def test_vocab_specials_first_and_unknowns():
    vocab = Vocab(["select", "from"])
    assert vocab.itos[:5] == ["<pad>", "<unk>", "<bos>", "<eos>", "<sep>"]
    assert vocab.id("select") == 5 and vocab.id("nope") == UNK_ID
    assert len(vocab) == 7


def test_build_vocabs_frequency_cutoffs():
    pairs = [(["How", "many"], ["select", "count", "(", "*", ")"])] * 3 + [(["rare"], ["select", "rare_col"])]
    vocab, out = build_vocabs(pairs, min_freq=2, out_min_freq=3)
    assert "how" in vocab and "How" not in vocab  # embedding vocab is lowercased
    assert "rare" not in vocab
    assert "count" in out and "rare_col" not in out


def test_encode_copies_tokens_missing_from_output_vocab():
    out = Vocab(["select", "from", "name"])
    vocab = Vocab(["select", "from", "name", "singer"])
    src = ["Names", "of", SEP, "singer", "name"]
    enc = encode(src, vocab, out, ["select", "name", "from", "singer"])
    # "singer" is not generatable, so it gets an extended id and the target points at it
    singer_ext = len(out) + enc.oovs.index("singer")
    assert enc.src_ext[3] == singer_ext and enc.src_ext[4] == out.id("name")
    assert enc.tgt == [out.id("select"), out.id("name"), out.id("from"), singer_ext, EOS_ID]
    assert enc.dec_in == [BOS_ID, vocab.id("select"), vocab.id("name"), vocab.id("from"), vocab.id("singer")]
    # a target token that is neither generatable nor in the source becomes UNK
    assert encode(src, vocab, out, ["select", "age"]).tgt[1] == UNK_ID


def test_split_by_database_holds_out_whole_databases():
    items = [("a", 1), ("a", 2), ("b", 3), ("c", 4), ("c", 5), ("d", 6)]
    train, val = split_by_database(items, lambda x: x[0], 0.3, seed=0)
    assert val and train
    assert not {x[0] for x in train} & {x[0] for x in val}
    assert sorted(train + val) == sorted(items)


# --------------------------------------------------------------------------- the model (needs torch)

FIXTURE_DATA = [
    ("concert_fixture", "How many singers are there?", "SELECT count(*) FROM singer"),
    ("concert_fixture", "List the names of all singers.", "SELECT name FROM singer"),
    ("concert_fixture", "What are the names of singers from France?", "SELECT name FROM singer WHERE country = 'France'"),
    ("concert_fixture", "What is the average age of singers?", "SELECT avg(age) FROM singer"),
]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    pytest.importorskip("torch")
    from text2sql.bilstm import train

    schema = serialize_schema(SCHEMA_ENTRY)
    data = [(db, q, schema, sql) for db, q, sql in FIXTURE_DATA]
    config = TrainConfig(
        epochs=150, batch_size=4, lr=5e-3, val_fraction=0.0, patience=0, min_freq=1, out_min_freq=1,
        emb_dim=32, hidden_dim=64, dropout=0.0, max_tgt_len=30,
    )
    path = tmp_path_factory.mktemp("bilstm") / "tiny.pt"
    summary = train(data, config, path, device="cpu", log=lambda _: None)
    return path, summary


def test_training_loss_goes_down(tiny_checkpoint):
    _, summary = tiny_checkpoint
    losses = [h["train_loss"] for h in summary["history"]]
    assert losses[-1] < losses[0] / 10


def test_model_memorizes_its_training_examples(tiny_checkpoint):
    from text2sql.bilstm import BiLSTMTranslator

    path, _ = tiny_checkpoint
    translator = BiLSTMTranslator(path, device="cpu")
    schema = serialize_schema(SCHEMA_ENTRY)
    preds = translator.translate_batch([(q, schema) for _, q, _ in FIXTURE_DATA])
    expected = [detokenize_sql(tokenize_sql(sql)) for _, _, sql in FIXTURE_DATA]
    assert preds == expected


def test_backend_shape(tiny_checkpoint):
    path, _ = tiny_checkpoint
    backend = make_backend("bilstm", checkpoint=path, device="cpu")
    prompt = backend.build_prompt(SCHEMA_ENTRY, "How many singers are there?")
    assert backend.generate(prompt) == "select count(*) from singer"
    assert "BiLSTM" in backend.model_string()
    assert "device: cpu" in backend.notes()
    assert backend.decoding["type"] == "greedy"


def test_missing_checkpoint_is_a_clear_error(tmp_path):
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError, match="train_bilstm"):
        make_backend("bilstm", checkpoint=tmp_path / "nope.pt")
