"""Rule-based Text2SQL baseline: match, join, fill. No learning, no GPU.

    parser = HeuristicParser()                   # reads schemas and cell values lazily
    parser.predict("concert_singer", "How many singers do we have?")
    # -> 'SELECT count(*) FROM singer'

1. Match: question words are linked to columns and tables (Spider's English display
   names, Porter-stemmed) and to cell values read from the database.
2. Join: the tables the linked columns live in are connected along foreign keys,
   adding the tables on the shortest paths between them.
3. Fill: cue words pick the template. "how many" -> COUNT, "average" -> AVG,
   "each" -> GROUP BY, "with the most X" -> ORDER BY X DESC LIMIT 1, "older than 20"
   -> WHERE age > 20, "without any" -> NOT IN (subquery).

It gives the lower bound for every other system. HeuristicBackend plugs it into
text2sql.inference.run_inference as system "heuristic", so its runs use the shared
prediction format.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from nltk.stem import PorterStemmer

from text2sql.spider import Schema, data_root, db_path, load_schemas
from text2sql.sql_runner import run_query

_STEMMER = PorterStemmer()
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[A-Za-z]+")
_QUOTED = re.compile(r"[\"“”‘’']([^\"“”‘’']{1,60})[\"“”‘’']")
_PLAIN_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Words that never link to a schema item on their own.
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from", "and", "or", "is", "are",
    "was", "were", "be", "been", "do", "does", "did", "have", "has", "had", "what", "which", "who", "whom",
    "whose", "where", "when", "how", "that", "this", "these", "those", "it", "its", "their", "there", "all",
    "show", "list", "give", "find", "return", "tell", "me", "us", "we", "i", "you", "each", "every", "per",
    "any", "some", "many", "much", "number", "count", "total", "average", "mean", "maximum", "minimum", "max",
    "min", "sum", "most", "least", "than", "more", "less", "not", "no", "only", "also", "as", "s", "id",
    "different", "distinct", "unique", "order", "ordered", "sort", "sorted", "descending", "ascending",
}
_STOP_STEMS = {_STEMMER.stem(w) for w in STOPWORDS} - {"id"}

AGG_WORDS = {"average": "avg", "mean": "avg", "maximum": "max", "max": "max", "minimum": "min", "min": "min", "sum": "sum", "total": "sum"}
SUPERLATIVES = {
    "highest": "DESC", "largest": "DESC", "biggest": "DESC", "greatest": "DESC", "most": "DESC", "oldest": "DESC",
    "latest": "DESC", "longest": "DESC", "heaviest": "DESC", "top": "DESC", "best": "DESC", "tallest": "DESC",
    "lowest": "ASC", "smallest": "ASC", "least": "ASC", "fewest": "ASC", "youngest": "ASC", "earliest": "ASC",
    "shortest": "ASC", "lightest": "ASC", "cheapest": "ASC", "worst": "ASC",
}
# Superlatives about age, which name no column.
AGE_SUPERLATIVES = {"youngest": "ASC", "oldest": "DESC"}
# Operator cue -> SQL operator. Checked longest first, in the few words before a number.
OPERATOR_CUES = [
    ("at least", ">="), ("or more", ">="), ("no less than", ">="), ("at most", "<="), ("or less", "<="),
    ("no more than", "<="), ("more than", ">"), ("greater than", ">"), ("larger than", ">"), ("bigger than", ">"),
    ("higher than", ">"), ("older than", ">"), ("longer than", ">"), ("above", ">"), ("over", ">"), ("after", ">"),
    ("exceed", ">"), ("less than", "<"), ("fewer than", "<"), ("smaller than", "<"), ("lower than", "<"),
    ("younger than", "<"), ("shorter than", "<"), ("below", "<"), ("under", "<"), ("before", "<"),
]
NEGATIONS = {"without", "never", "not", "no", "don", "doesn", "didn", "haven", "hasn"}
NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
QUESTION_LEADS = {"what", "which", "show", "list", "give", "find", "return", "tell", "who", "how"}


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    return _STEMMER.stem(word.lower())


@dataclass(frozen=True)
class Token:
    text: str  # as written
    lower: str
    stem: str


def tokenize(text: str) -> list[Token]:
    return [Token(m.group(), m.group().lower(), stem(m.group())) for m in _TOKEN.finditer(text)]


def _is_number(token: Token) -> bool:
    return token.lower[0].isdigit()


@dataclass(frozen=True)
class ColumnRef:
    table: str
    column: str
    type: str
    stems: tuple[str, ...]
    is_primary_key: bool


@dataclass
class Mention:
    start: int
    end: int  # exclusive token index
    kind: str  # "column", "table" or "value"
    candidates: list[Any]  # ColumnRef for column/value, table name for table
    score: float
    value: str | None = None  # the database spelling, for kind "value"
    chosen: Any = None  # the candidate picked after table relevance is known
    role: str = "select"


@dataclass
class Condition:
    column: ColumnRef | None  # None for HAVING count(*)
    op: str
    value: Any  # str, number, (low, high) for BETWEEN, or a subquery string
    start: int  # token position, to choose AND vs OR
    having: bool = False


def quote_ident(name: str) -> str:
    return name if _PLAIN_IDENT.match(name) else '"' + name.replace('"', '""') + '"'


def sql_literal(value: Any) -> str:
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def _number(text: str) -> int | float:
    return float(text) if "." in text else int(text)


class SchemaIndex:
    """One database's columns, tables, foreign-key graph and text cell values."""

    def __init__(self, schema: Schema, db_file: Path, max_values: int = 2000):
        self.schema = schema
        self.columns: list[ColumnRef] = []
        self.table_stems: dict[str, tuple[str, ...]] = {}
        for table in schema.tables:
            self.table_stems[table.name] = tuple(stem(t.text) for t in tokenize(table.display_name))
            for column in table.columns:
                stems = tuple(stem(t.text) for t in tokenize(column.display_name))
                self.columns.append(ColumnRef(table.name, column.name, column.type, stems, column.is_primary_key))
        self.schema_stems = {s for c in self.columns for s in c.stems} | {s for t in self.table_stems.values() for s in t}

        # Undirected foreign-key graph: table -> [(neighbor, own column, neighbor column)].
        self.edges: dict[str, list[tuple[str, str, str]]] = {t.name: [] for t in schema.tables}
        for fk in schema.foreign_keys:
            if fk.table in self.edges and fk.ref_table in self.edges and fk.table != fk.ref_table:
                self.edges[fk.table].append((fk.ref_table, fk.column, fk.ref_column))
                self.edges[fk.ref_table].append((fk.table, fk.ref_column, fk.column))

        # Lowercase token tuple of a cell value -> [(column, value as stored)].
        self.values: dict[tuple[str, ...], list[tuple[ColumnRef, str]]] = {}
        for column in self.columns:
            if column.type != "text":
                continue
            sql = f"SELECT DISTINCT {quote_ident(column.column)} FROM {quote_ident(column.table)} LIMIT {max_values}"
            result = run_query(db_file, sql, timeout_s=5)
            for (value,) in result.rows or []:
                if not isinstance(value, str) or not 1 < len(value.strip()) <= 60:
                    continue
                key = tuple(t.lower for t in tokenize(value))
                if key and not all(k[0].isdigit() for k in key):
                    self.values.setdefault(key, []).append((column, value.strip()))

    def columns_of(self, table: str) -> list[ColumnRef]:
        return [c for c in self.columns if c.table == table]

    def name_column(self, table: str) -> ColumnRef | None:
        """The column most likely to be what people mean by "the <table>"."""
        columns = self.columns_of(table)
        for test in (
            lambda c: c.stems == ("name",),
            lambda c: c.stems[-1:] == ("name",),
            lambda c: "name" in c.stems,
            lambda c: "titl" in c.stems,
            lambda c: c.type == "text" and not c.is_primary_key,
        ):
            for column in columns:
                if test(column):
                    return column
        return columns[0] if columns else None

    def join_path(self, start: str, goals: set[str]) -> list[tuple[str, str, str, str]]:
        """Shortest foreign-key path from `start` to the nearest table in `goals`."""
        previous: dict[str, tuple[str, str, str] | None] = {start: None}
        queue = deque([start])
        while queue:
            table = queue.popleft()
            if table in goals:
                path = []
                while previous[table] is not None:
                    before, own, other = previous[table]
                    path.append((before, own, table, other))
                    table = before
                return path[::-1]
            for neighbor, own, other in self.edges[table]:
                if neighbor not in previous:
                    previous[neighbor] = (table, own, other)
                    queue.append(neighbor)
        return []


class QuestionParse:
    """Everything decided about one question. Built by HeuristicParser.predict."""

    def __init__(self, index: SchemaIndex, question: str):
        self.index = index
        self.question = question
        self.tokens = tokenize(question)
        self.stems = [t.stem for t in self.tokens]
        self.lowers = [t.lower for t in self.tokens]
        self.mentions: list[Mention] = []
        self.used: set[int] = set()  # token positions consumed by cues

    # ------------------------------------------------------------------ helpers

    def phrase_at(self, i: int, phrase: str) -> bool:
        words = phrase.split()
        return self.lowers[i : i + len(words)] == words

    def find_phrase(self, phrase: str) -> int | None:
        for i in range(len(self.tokens)):
            if self.phrase_at(i, phrase):
                return i
        return None

    def next_mention(self, position: int, window: int = 4, kinds: tuple[str, ...] = ("column",), free_only: bool = True) -> Mention | None:
        for mention in self.mentions:
            if mention.start > position and mention.start - position <= window and mention.kind in kinds:
                if not free_only or mention.role == "select":
                    return mention
        return None

    def previous_mention(self, position: int, window: int = 6, kinds: tuple[str, ...] = ("column",)) -> Mention | None:
        for mention in reversed(self.mentions):
            if mention.end <= position and position - mention.end < window and mention.kind in kinds and mention.role == "select":
                return mention
        return None

    def column_named(self, *stems: str) -> ColumnRef | None:
        """A column whose display name is one of `stems`, preferring relevant tables."""
        matches = [c for c in self.index.columns if c.stems in [(s,) for s in stems] or (c.stems and c.stems[-1] in stems)]
        if not matches:
            return None
        return max(matches, key=lambda c: (self.table_relevance.get(c.table, 0), -len(c.stems)))

    # ------------------------------------------------------------------ 1. match

    def link(self) -> None:
        candidates: list[Mention] = []
        n_tokens = len(self.tokens)
        for start in range(n_tokens):
            for length in range(1, min(6, n_tokens - start) + 1):
                span = self.tokens[start : start + length]
                stems = tuple(t.stem for t in span)
                if all(s in _STOP_STEMS for s in stems) or any(_is_number(t) for t in span):
                    continue
                end = start + length
                if length <= 4:
                    candidates += self._column_candidates(start, end, stems)
                    for table, table_stems in self.index.table_stems.items():
                        if stems == table_stems:
                            candidates.append(Mention(start, end, "table", [table], 2 * length + 0.5))
                candidates += self._value_candidates(start, end, span)

        taken: set[int] = set()
        for mention in sorted(candidates, key=lambda m: (-m.score, m.start)):
            positions = set(range(mention.start, mention.end))
            if positions & taken:
                continue
            taken |= positions
            self.mentions.append(mention)
        self.mentions.sort(key=lambda m: m.start)

        # A table is relevant if it is named, or if columns that only it has are named.
        self.table_relevance: dict[str, float] = {}
        for mention in self.mentions:
            if mention.kind == "table":
                self.table_relevance[mention.candidates[0]] = self.table_relevance.get(mention.candidates[0], 0) + 2
            else:
                tables = {c.table for c in (x if isinstance(x, ColumnRef) else x[0] for x in mention.candidates)}
                for table in tables:
                    self.table_relevance[table] = self.table_relevance.get(table, 0) + 1 / len(tables)
        for mention in self.mentions:
            if mention.kind == "table":
                mention.chosen = mention.candidates[0]
            elif mention.kind == "column":
                mention.chosen = max(mention.candidates, key=lambda c: (self.table_relevance.get(c.table, 0), not c.is_primary_key))
            else:
                column, value = max(mention.candidates, key=lambda cv: self.table_relevance.get(cv[0].table, 0))
                mention.chosen, mention.value = column, value

    def _column_candidates(self, start: int, end: int, stems: tuple[str, ...]) -> list[Mention]:
        length = end - start
        best: list[ColumnRef] = []
        best_score = 0.0
        for column in self.index.columns:
            if stems == column.stems:
                score = 2.0 * length
            elif length < len(column.stems) and any(column.stems[i : i + length] == stems for i in range(len(column.stems))):
                coverage = length / len(column.stems)
                if coverage < 0.5:
                    continue
                score = length * coverage
            else:
                continue
            if score > best_score:
                best, best_score = [column], score
            elif score == best_score:
                best.append(column)
        return [Mention(start, end, "column", best, best_score)] if best else []

    def _value_candidates(self, start: int, end: int, span: list[Token]) -> list[Mention]:
        found = self.index.values.get(tuple(t.lower for t in span))
        if not found:
            return []
        length = end - start
        quoted = any(self.question.find(q) >= 0 and q.lower() == " ".join(t.lower for t in span) for q in _QUOTED.findall(self.question))
        capitalized = span[0].text[0].isupper() and start > 0
        if length == 1 and not (quoted or capitalized):
            # A lone lowercase word is only a value if it is not also schema vocabulary.
            if len(span[0].lower) < 3 or span[0].stem in self.index.schema_stems or span[0].stem in _STOP_STEMS:
                return []
        score = 2.0 * length + (1.0 if quoted or capitalized else -0.5)
        return [Mention(start, end, "value", list(found), score)]

    # ------------------------------------------------------------------ 3. fill

    def build(self) -> str | None:
        self.link()
        self.conditions: list[Condition] = []
        self.aggregates: list[tuple[str, ColumnRef | None, bool]] = []  # (function, column, distinct)
        self.order: tuple[str, str] | None = None  # (expression kind "column"/"count", direction)
        self.order_column: ColumnRef | None = None
        self.limit: int | None = None
        self.group: ColumnRef | None = None
        self.group_table: str | None = None
        self.count_table: str | None = None
        self.counting = False
        self.count_distinct: ColumnRef | None = None

        for mention in self.mentions:
            if mention.kind == "value":
                mention.role = "where"
                self.conditions.append(Condition(mention.chosen, "=", mention.value, mention.start))
        self._quoted_values()
        self._numbers()
        self._compare_to_average()
        self._count()
        self._aggregates()
        self._superlatives()
        self._explicit_order()
        self._group_by()
        return self._assemble()

    def _quoted_values(self) -> None:
        linked = {m.value.lower() for m in self.mentions if m.kind == "value" and m.value}
        for text in _QUOTED.findall(self.question):
            if text.lower() in linked or len(text) < 2:
                continue
            position = self.question.find(text)
            token_position = len(_TOKEN.findall(self.question[:position]))
            mention = self.previous_mention(token_position, window=8)
            column = mention.chosen if mention else None
            if mention:
                mention.role = "where"
            if column is None or column.type != "text":
                main = self._main_table()
                column = self.index.name_column(main) if main else None
            if column is not None:
                self.conditions.append(Condition(column, "LIKE", f"%{text}%", token_position))

    def _operator_before(self, position: int) -> tuple[str, int] | None:
        for back in range(1, 5):
            start = position - back
            if start < 0:
                break
            for phrase, op in OPERATOR_CUES:
                if self.phrase_at(start, phrase) and start + len(phrase.split()) <= position:
                    return op, start
        return None

    def _numbers(self) -> None:
        skip: set[int] = set()
        for i, token in enumerate(self.tokens):
            if i in skip or i in self.used:
                continue
            if token.lower in NUMBER_WORDS and token.lower != "zero" and self._operator_before(i):
                token = Token(str(NUMBER_WORDS[token.lower]), str(NUMBER_WORDS[token.lower]), token.stem)
            elif not _is_number(token):
                continue
            if i >= 2 and self.lowers[i - 1] == "and" and self.lowers[i - 2][0].isdigit():
                continue  # second half of BETWEEN, handled below
            if i > 0 and self.lowers[i - 1] == "top":
                self.limit = int(_number(token.lower)) if token.lower.isdigit() else None
                continue
            value: Any = _number(token.lower)
            op_found = self._operator_before(i)
            op = op_found[0] if op_found else "="
            if i > 0 and self.lowers[i - 1] == "between" and i + 2 < len(self.tokens) and self.lowers[i + 1] == "and" and _is_number(self.tokens[i + 2]):
                op, value = "BETWEEN", (value, _number(self.lowers[i + 2]))
                skip.add(i + 2)
            if i + 1 < len(self.tokens) and self.lowers[i + 1] in ("or",) and i + 2 < len(self.tokens) and self.lowers[i + 2] in ("more", "greater", "higher", "above", "over"):
                op = ">="
            elif i + 1 < len(self.tokens) and self.lowers[i + 1] == "or" and i + 2 < len(self.tokens) and self.lowers[i + 2] in ("less", "fewer", "below", "under"):
                op = "<="

            # "more than 2 singers": a count of rows, not a column value.
            after = self.next_mention(i, window=2, kinds=("table",), free_only=False)
            if after is not None and op in (">", "<", ">=", "<=") and not self._numeric_column_near(i):
                self.conditions.append(Condition(None, op, value, i, having=True))
                self.group_table = self.group_table or None
                continue

            column = self._column_for_number(i, op_found[1] if op_found else i)
            if column is not None:
                self.conditions.append(Condition(column, op, value, i))

    def _numeric_column_near(self, position: int) -> bool:
        mention = self.previous_mention(position, window=3)
        return mention is not None and mention.chosen.type == "number"

    def _column_for_number(self, position: int, cue_start: int) -> ColumnRef | None:
        token = self.tokens[position]
        for mention in (self.previous_mention(cue_start, window=4), self.next_mention(position, window=2)):
            if mention is not None and mention.chosen.type in ("number", "time", "others"):
                mention.role = "where"
                return mention.chosen
        words = set(self.lowers[max(0, cue_start - 2) : position + 3])
        if words & {"old", "older", "younger", "age", "aged", "years"}:
            column = self.column_named("age")
            if column:
                return column
        if token.lower.isdigit() and 1800 <= int(token.lower) <= 2100:
            column = self.column_named("year")
            if column:
                return column
        mention = self.previous_mention(cue_start, window=8)
        if mention is not None and mention.chosen.type != "text":
            mention.role = "where"
            return mention.chosen
        return None

    def _compare_to_average(self) -> None:
        for i, word in enumerate(self.lowers):
            if word not in ("average", "mean") or any(c.start == i + 1 for c in self.conditions):
                continue
            found = self._operator_before(i + 1) or self._operator_before(i)
            if found is None:
                continue
            op, cue_start = found
            mention = self.next_mention(i, window=3)
            column = mention.chosen if mention else None
            if column is None and {"older", "younger"} & set(self.lowers[cue_start : i]):
                column = self.column_named("age")
            if column is None:
                prev = self.previous_mention(cue_start, window=6)
                column = prev.chosen if prev and prev.chosen.type == "number" else None
            if column is None:
                continue
            if mention:
                mention.role = "where"
            self.used.add(i)
            subquery = f"(SELECT avg({quote_ident(column.column)}) FROM {quote_ident(column.table)})"
            self.conditions.append(Condition(column, op, subquery, i))

    def _count(self) -> None:
        position = None
        for phrase in ("how many", "number of", "count of", "count the"):
            found = self.find_phrase(phrase)
            if found is not None:
                position, length = found, len(phrase.split())
                break
        if position is None:
            return
        self.used.update(range(position, position + length))
        if position > 0 and self.lowers[position - 1] in ("average", "mean", "most", "least", "fewest", "largest", "highest", "smallest", "lowest", "greatest", "biggest"):
            return  # "the most number of X" sorts by the count; _superlatives handles it
        self.counting = True
        end = position + length - 1
        if end + 1 < len(self.tokens) and self.lowers[end + 1] in ("different", "distinct", "unique"):
            mention = self.next_mention(end + 1, window=3)
            if mention is not None:
                mention.role = "count"
                self.count_distinct = mention.chosen
                return
        table = self.next_mention(end, window=4, kinds=("table",))
        if table is not None:
            table.role = "count"
            self.count_table = table.chosen

    def _aggregates(self) -> None:
        targets: list[tuple[int, str]] = []
        for i, word in enumerate(self.lowers):
            if word in AGG_WORDS and i not in self.used:
                if word == "total" and i + 1 < len(self.tokens) and self.lowers[i + 1] == "number":
                    continue
                if word in ("average", "mean") and any(c.start >= i - 1 and isinstance(c.value, str) and c.value.startswith("(SELECT") for c in self.conditions):
                    continue
                targets.append((i, AGG_WORDS[word]))
            elif word in ("highest", "largest", "biggest", "lowest", "smallest") and self._asks_for_value(i):
                targets.append((i, "max" if SUPERLATIVES[word] == "DESC" else "min"))
                self.used.add(i)
        for i, function in targets:
            # "average, minimum, and maximum age": every function applies to the next column.
            mention = self.next_mention(i, window=7, free_only=False)
            while mention is not None and mention.role not in ("select", "agg"):
                mention = self.next_mention(mention.start, window=3, free_only=False)
            if mention is None or mention.kind != "column":
                continue
            mention.role = "agg"
            self.used.add(i)
            self.aggregates.append((function, mention.chosen, False))

    def _asks_for_value(self, position: int) -> bool:
        """'What is the highest age?' asks for a value; 'the singer with the highest age' sorts."""
        before = [w for w in self.lowers[:position] if w not in ("the", "a", "is", "are", "was", "were")]
        return len(before) <= 1 and (not before or before[0] in QUESTION_LEADS)

    def _superlatives(self) -> None:
        for i, word in enumerate(self.lowers):
            if word not in SUPERLATIVES or i in self.used or self.order is not None:
                continue
            if word in ("most", "least") and i > 0 and self.lowers[i - 1] == "at":
                continue
            if i > 0 and self.lowers[i - 1] == "from":
                continue  # "from the oldest to the youngest" is an ORDER BY direction
            direction = SUPERLATIVES[word]
            mention = self.next_mention(i, window=3)
            if word in AGE_SUPERLATIVES and (mention is None or mention.chosen.type != "number"):
                column = self.column_named("age")
                if column is not None:
                    self.order_column, self.order, self.limit = column, ("column", direction), 1
                    self.used.add(i)
                    continue
            counts_next = self.lowers[i + 1 : i + 3] == ["number", "of"]
            if counts_next or word in ("most", "least", "fewest") and (mention is None or mention.chosen.type != "number"):
                self.order, self.limit = ("count", direction), 1
                self.used.add(i)
                continue
            if mention is not None:
                mention.role = "order"
                self.order_column, self.order, self.limit = mention.chosen, ("column", direction), 1
                self.used.add(i)

    def _explicit_order(self) -> None:
        cue = None
        for i, word in enumerate(self.lowers):
            if word in ("order", "sort") and not (
                self.lowers[i + 1 : i + 2] in (["by"], ["of"], ["them"]) or self.lowers[i - 1 : i] in (["in"], ["descending"], ["ascending"], ["alphabetical"])
            ):
                continue
            if word in ("order", "ordered", "sort", "sorted", "descending", "ascending", "alphabetical", "alphabetically", "lexicographic", "lexicographically"):
                cue = i
                break
        if cue is None:
            return
        tail = set(self.lowers[cue:])
        direction = "DESC" if tail & {"descending", "decreasing", "desc", "reverse", "reversed"} else "ASC"
        for j in range(cue, len(self.lowers) - 1):
            if self.lowers[j] == "from" and self.lowers[j + 1] in ("the", *SUPERLATIVES):
                word = self.lowers[j + 2] if self.lowers[j + 1] == "the" and j + 2 < len(self.lowers) else self.lowers[j + 1]
                direction = SUPERLATIVES.get(word, direction)
        mention = self.next_mention(cue, window=5)
        if mention is not None:
            mention.role = "order"
            self.order_column = mention.chosen
        elif self.order_column is None:
            select = [m for m in self.mentions if m.kind == "column" and m.role == "select"]
            age = self.column_named("age") if tail & {"oldest", "youngest", "age"} else None
            self.order_column = age or (select[0].chosen if select else None)
        if self.order_column is not None:
            self.order = ("column", direction)
            if self.limit == 1 and not any(w in SUPERLATIVES for w in self.lowers[:cue]):
                self.limit = None

    def _group_by(self) -> None:
        needs_group = self.counting or self.aggregates or (self.order and self.order[0] == "count") or any(c.having for c in self.conditions)
        if not needs_group:
            return
        for i, word in enumerate(self.lowers):
            if word in ("each", "per", "every") or (word in ("different", "various") and i > 0 and self.lowers[i - 1] in ("in", "for", "of", "by")):
                mention = self.next_mention(i, window=3, kinds=("column", "table"), free_only=False)
                if mention is None or mention.role in ("where", "order"):
                    continue
                if mention.kind == "column":
                    mention.role = "group"
                    self.group = mention.chosen
                else:
                    mention.role = "group"
                    self.group_table = mention.chosen
                return

    # ------------------------------------------------------------------ assemble (2. join happens here)

    def _main_table(self) -> str | None:
        for mention in self.mentions:
            if mention.kind == "column" and mention.role == "select":
                return mention.chosen.table
        for mention in self.mentions:
            if mention.kind == "table":
                return mention.chosen
        if self.table_relevance:
            return max(self.table_relevance, key=self.table_relevance.get)
        return self.index.schema.tables[0].name if self.index.schema.tables else None

    def _assemble(self) -> str | None:
        select_columns: list[ColumnRef] = []
        for mention in self.mentions:
            if mention.kind == "column" and mention.role == "select" and mention.chosen not in select_columns:
                select_columns.append(mention.chosen)

        filtered = {c.column for c in self.conditions if c.column is not None}
        if any(c not in filtered for c in select_columns):
            select_columns = [c for c in select_columns if c not in filtered]

        main = self._main_table()
        if main is None:
            return None
        if self.count_table and not select_columns:
            main = self.count_table
        has_having = any(c.having for c in self.conditions)

        # GROUP BY target: an explicit "each X", else the selected column when counting per item.
        group: ColumnRef | None = self.group
        if group is None and self.group_table is not None:
            group = self.index.name_column(self.group_table)
        if group is None and select_columns and (
            (self.counting and not self.count_distinct and len(select_columns) == 1 and self._asks_per_item())
            or has_having
            or (self.order and self.order[0] == "count")
        ):
            group = select_columns[0]
        if group is None and (has_having or (self.order and self.order[0] == "count")):
            table = self.count_table or main
            for mention in self.mentions:
                if mention.kind == "table" and mention.role == "select" and mention.chosen != self.count_table:
                    table = mention.chosen
                    break
            group = self.index.name_column(table)

        items: list[str] = []
        used_columns: list[ColumnRef] = []

        def col(column: ColumnRef) -> str:
            used_columns.append(column)
            return f"\0{column.table}\0{column.column}\0"  # placeholder, qualified once the FROM is known

        if group is not None:
            if group not in select_columns:
                select_columns.insert(0, group)
        if self.counting and group is None and not self.aggregates:
            select_columns = [c for c in select_columns if self.count_distinct is None or c != self.count_distinct]
            items.append(f"count(DISTINCT {col(self.count_distinct)})" if self.count_distinct else "count(*)")
            if select_columns and not self._asks_per_item():
                select_columns = []
        if self.aggregates and group is None:
            select_columns = []
        for column in select_columns:
            items.append(col(column))
        if self.counting and (group is not None or self.aggregates):
            items.append("count(*)")
        for function, column, _distinct in self.aggregates:
            items.append(f"{function}({col(column)})" if column else f"{function}(*)")
        if not items:
            target = main
            for mention in self.mentions:
                if mention.kind == "table" and mention.role == "select":
                    target = mention.chosen
                    break
            column = self.index.name_column(target)
            items.append(col(column) if column else "*")
            main = target

        distinct = bool({"distinct", "different", "unique"} & set(self.lowers)) and not self.counting and not self.aggregates and group is None

        # NOT IN: "stadiums without any concert" -> stadium.id NOT IN (SELECT stadium_id FROM concert)
        negated_table, negated_conditions = self._negation(main)
        conditions = [c for c in self.conditions if c not in negated_conditions]

        order_sql = None
        if self.order is not None:
            if self.order[0] == "count":
                order_sql = f"count(*) {self.order[1]}"
            elif self.order_column is not None:
                order_sql = f"{col(self.order_column)} {self.order[1]}"
        group_sql = col(group) if group is not None else None
        where_parts, having_parts = [], []
        for condition in conditions:
            target = "count(*)" if condition.having else col(condition.column)
            if condition.op == "BETWEEN":
                text = f"{target} BETWEEN {sql_literal(condition.value[0])} AND {sql_literal(condition.value[1])}"
            elif isinstance(condition.value, str) and condition.value.startswith("(SELECT"):
                text = f"{target} {condition.op} {condition.value}"
            else:
                text = f"{target} {condition.op} {sql_literal(condition.value)}"
            (having_parts if condition.having else where_parts).append((condition.start, text))
        if having_parts and group_sql is None:
            having_parts = []

        # 2. join: every table that a used column lives in, connected along foreign keys.
        needed = [main] + [c.table for c in used_columns]
        tables, joins = self._join([t for i, t in enumerate(needed) if t not in needed[:i]])
        qualify = len(tables) > 1

        def finish(text: str) -> str:
            def replace(match: re.Match) -> str:
                table, column = match.group(1), match.group(2)
                return f"{quote_ident(table)}.{quote_ident(column)}" if qualify else quote_ident(column)

            return re.sub(r"\0([^\0]*)\0([^\0]*)\0", replace, text)

        sql = "SELECT " + ("DISTINCT " if distinct else "") + ", ".join(items)
        sql += " FROM " + quote_ident(tables[0])
        for table, on in joins:
            sql += f" JOIN {quote_ident(table)}" + (f" ON {on}" if on else "")
        if negated_table is not None:
            where_parts.append((10_000, self._negation_sql(main, negated_table, negated_conditions)))
        if where_parts:
            sql += " WHERE " + self._connect(where_parts)
        if group_sql is not None:
            sql += f" GROUP BY {group_sql}"
        if having_parts:
            sql += " HAVING " + self._connect(having_parts)
        if order_sql is not None:
            sql += f" ORDER BY {order_sql}"
            if self.limit:
                sql += f" LIMIT {self.limit}"
        return finish(sql)

    def _asks_per_item(self) -> bool:
        return bool({"each", "per", "every", "and"} & set(self.lowers))

    def _connect(self, parts: list[tuple[int, str]]) -> str:
        parts = sorted(parts)
        text = parts[0][1]
        for (before, _), (position, part) in zip(parts, parts[1:]):
            between = set(self.lowers[before:position])
            text += (" OR " if "or" in between and "and" not in between else " AND ") + part
        return text

    def _join(self, needed: list[str]) -> tuple[list[str], list[tuple[str, str | None]]]:
        tables = [needed[0]]
        joins: list[tuple[str, str | None]] = []
        for goal in needed[1:]:
            if goal in tables:
                continue
            best: list[tuple[str, str, str, str]] | None = None
            for start in tables:
                path = self.index.join_path(start, {goal})
                if path and (best is None or len(path) < len(best)):
                    best = path
            if not best:
                tables.append(goal)
                joins.append((goal, None))
                continue
            for before, own, table, other in best:
                if table in tables:
                    continue
                tables.append(table)
                joins.append((table, f"{quote_ident(before)}.{quote_ident(own)} = {quote_ident(table)}.{quote_ident(other)}"))
        return tables, joins

    def _negation(self, main: str) -> tuple[str | None, list[Condition]]:
        position = next((i for i, w in enumerate(self.lowers) if w in NEGATIONS), None)
        if position is None:
            return None, []
        other = self.next_mention(position, window=5, kinds=("table",), free_only=False)
        if other is None or other.chosen == main:
            return None, []
        if not any(n == other.chosen for n, _, _ in self.index.edges.get(main, [])):
            return None, []
        conditions = [c for c in self.conditions if c.column is not None and c.column.table == other.chosen and c.start > position]
        return other.chosen, conditions

    def _negation_sql(self, main: str, other: str, conditions: list[Condition]) -> str:
        own, theirs = next((o, t) for n, o, t in self.index.edges[main] if n == other)
        inner = f"SELECT {quote_ident(theirs)} FROM {quote_ident(other)}"
        if conditions:
            inner += " WHERE " + " AND ".join(f"{quote_ident(c.column.column)} {c.op} {sql_literal(c.value)}" for c in conditions)
        return f"\0{main}\0{own}\0 NOT IN ({inner})"


class HeuristicParser:
    def __init__(self, root: Path | str | None = None):
        self.root = root
        self.schemas = load_schemas(root)
        self._indexes: dict[str, SchemaIndex] = {}

    def index(self, db_id: str) -> SchemaIndex:
        if db_id not in self._indexes:
            self._indexes[db_id] = SchemaIndex(self.schemas[db_id], db_path(db_id, self.root))
        return self._indexes[db_id]

    def predict(self, db_id: str, question: str) -> str | None:
        return QuestionParse(self.index(db_id), question).build()


class HeuristicBackend:
    """The backend shape text2sql.inference.run_inference expects."""

    name = "heuristic"
    prompt_version = "heuristic_rules_v1"
    schema_format_version = "spider_display_names_v1"

    def __init__(self, root: Path | str | None = None):
        self.parser = HeuristicParser(root)
        self.root = root
        self.decoding = {"type": "deterministic rules"}

    def build_prompt(self, entry: dict[str, Any], question: str) -> tuple[str, str]:
        return entry["db_id"], question

    def generate(self, prompt: tuple[str, str]) -> str:
        return self.parser.predict(*prompt) or ""

    def model_string(self) -> str:
        return "rule-based match/join/fill (text2sql/heuristic.py)"

    def notes(self) -> str:
        return f"CPU only; cell values read from {data_root(self.root) / 'database'}"
