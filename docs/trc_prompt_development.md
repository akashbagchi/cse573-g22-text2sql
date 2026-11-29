# TRC prompt development

## Development set

The first 15 ids of the frozen TRC subset (`reports/trc_subset/dev_trc_subset.json`, in
subset order, `dev_0008` through `dev_0077`) were used as the prompt development set:

| Database | Ids |
|---|---|
| concert_singer | dev_0008, dev_0009, dev_0014, dev_0015, dev_0037, dev_0038, dev_0039, dev_0040 |
| pets_1 | dev_0057, dev_0058, dev_0069, dev_0070, dev_0075, dev_0076, dev_0077 |

**Results on these 15 are not held out.** `trc_v2` was written after reading the model's
outputs on them. Report scores on the other 244 subset ids separately. Three of those 244
are also on `pets_1`; none are on `concert_singer`.

The few-shot examples come from the hand-written gold TRC of the subset itself, never from
the question's own database. This applies to all 259 ids.

## trc_v1 dry run on the development set

Run `mistral7b-trc_2026-11-29_dry`, commit `74b568c`: `mistral` through Ollama,
temperature 0, seed 0, num_predict 256, 6 few-shot examples chosen by question word
overlap, one repair retry.

| Measure | Value |
|---|---|
| Status | 5 ok, 10 gate_failed |
| Final failures | 7 parse, 3 schema |
| First-try failures | 7 parse, 4 schema |
| Repair retry | 11 retried, 1 repaired |
| EM / EX (n = 15) | 26.7 / 26.7 |
| VAL / COV (n = 15) | 33.3 / 33.3 |

Failure types seen (a query can show more than one):

| Failure type | Examples |
|---|---|
| Membership atom given a column or two arguments, or a table prefixed with the database name | dev_0008, dev_0009, dev_0037, dev_0058, dev_0069, dev_0070 |
| `EXISTS` and extra tables on a question that needs one table | dev_0008, dev_0009, dev_0015, dev_0039, dev_0040, dev_0069, dev_0070 |
| Column placed on a table that does not have it, or an invented table | dev_0039, dev_0040 |
| Variable never bound, used outside its `EXISTS`, or bound inside `OR` | dev_0008, dev_0057, dev_0077 |
| Unbalanced parentheses | dev_0015 |
| Commas between conditions, and `relation(p)` copied literally from the error message | dev_0077 (retry) |
| Retry still failed a gate, sometimes a different one (dev_0037 returned the same query) | 10 of 11 retries |

## Changes in trc_v2

All changes are in `text2sql/trc_pipeline.py`. They target the failure types above in
general terms; no rule or example was written for a particular question.

### 1. Rules added to the prompt

| Rule added | Reason |
|---|---|
| A membership atom has exactly one argument, a tuple variable; never a column, two arguments or a database prefix | membership atom errors |
| Use `EXISTS` only to reach another table; single-table questions use none | unnecessary `EXISTS` |
| Combine conditions only with `AND` and `OR`; no commas between conditions; close every `(` and `{` | commas, unbalanced parentheses |
| Several values of one column: `OR` on that column, with the membership atom outside the parentheses | membership atom inside `OR` |

The other rules and the closing "reply with only the query" line are kept.

### 2. Few-shot selection

`trc_v1` took the 6 lines with the highest question word overlap. Only 31 of the 90 chosen
examples used two or more tables, so many prompts showed few query shapes.

`trc_v2` takes 8 lines, filling these slots in order from each gold line's `features`,
still excluding the question's own database:

1. one table, no distinct, like, between or or
2. one table, distinct
3. one table, like or between
4. two tables, one `EXISTS` level
5. three or more tables, with two `EXISTS` levels (or the deepest available)
6. or
7. not-equal, or a comparison between two columns
8. two tables, one `EXISTS` level, distinct

Within a slot the highest word overlap (Jaccard) wins, ties broken by id. A line is used
once. A slot with no line left takes the best remaining line by word overlap. The prompt
lists the chosen lines simplest first: by number of tables, then `EXISTS` depth, then
number of other features, then id. Selection is deterministic.

### 3. Repair prompt

After the error message the retry now adds: "In error messages, 'relation(x)' is a
placeholder: write a real table name from the schema. Fix only what the error says and
keep the rest of the query. Reply with the TRC query only, no explanation."

Reason: the placeholder was copied literally, 10 of 11 retries still failed, and one reply
added an explanation after the query.

The model, decoding settings, gates and single repair retry are unchanged.

## trc_v2 results

### Development ids (15)

Run `mistral7b-trc_2026-11-29_dry2`, commit `eb55eae`.

| Measure | Value |
|---|---|
| Status | 8 ok, 7 gate_failed |
| Repair retry | 7 retried, 0 repaired |
| EM / EX (n = 15) | 53.3 / 46.7 |
| VAL / COV (n = 15) | 53.3 / 53.3 |

### Full run

Run `mistral7b-trc_2026-11-29_full`, commit `eb55eae`: all 259 subset ids, model and
decoding settings as in the `trc_v1` run, 8 few-shot examples, one repair retry. Status:
163 ok, 96 gate_failed, no errors or timeouts.

Direct SQL is run `mistral7b-base_2026-11-29_full` (commit `6a8e21d`, prompt
`mistral_sql_v1`: no few-shot examples, no retry), scored on the same ids.

**The first 15 ids are development ids. The held-out 244 are the numbers to report.**

| Ids | System | EM | EX | VAL | COV |
|---|---|---:|---:|---:|---:|
| held-out 244 | TRC | 46.3 | 48.4 | 63.5 | 63.5 |
| held-out 244 | direct SQL | 51.2 | 65.6 | 93.4 | - |
| all 259 | TRC | 46.7 | 48.3 | 62.9 | 62.9 |
| all 259 | direct SQL | 50.2 | 64.1 | 91.9 | - |

| Repair retry (TRC) | held-out 244 | all 259 |
|---|---:|---:|
| Passed all gates on the first try | 138 (56.6%) | 146 (56.4%) |
| Retried | 106 | 113 |
| Repaired | 17 | 17 |
| EX on repaired (%) | 35.3 | 35.3 |

| Failing gate, final try | held-out 244 | all 259 |
|---|---:|---:|
| parse | 50 | 55 |
| schema | 39 | 41 |
| scope, nesting, execute | 0 | 0 |
| total | 89 | 96 |

Failure types of the final try. The labels are assigned by rules from the error message
and the TRC text. A query that fails the schema gate can have several labels.

| Failure type | held-out 244 | all 259 |
|---|---:|---:|
| parse: commas between conditions | 30 | 30 |
| parse: other syntax | 10 | 10 |
| parse: malformed table binding (column, two arguments or prefix) | 6 | 8 |
| parse: SQL subquery `(SELECT ...)` inside TRC | 1 | 4 |
| parse: unbalanced parentheses or braces | 3 | 3 |
| schema: column not in that table | 18 | 19 |
| schema: variable never bound | 19 | 19 |
| schema: unknown table | 11 | 11 |
| schema: `EXISTS` variable given no table | 5 | 5 |
| schema: variable used outside its `EXISTS` | 4 | 5 |
| schema: table binding inside `OR` / `NOT` | 4 | 4 |
| schema: variable bound twice | 4 | 4 |
| schema: returns a variable from inside `EXISTS` | 3 | 3 |

To reproduce these tables from the two run folders (`runs/` is not in the repository),
after scoring the TRC run with `scripts/evaluate_trc.py --fallback <direct run>` and the
direct run with `scripts/evaluate.py`:

```bash
python scripts/analyze_trc_run.py runs/mistral7b-trc_2026-11-29_full runs/mistral7b-base_2026-11-29_full
python scripts/trc_extra_checks.py runs/mistral7b-trc_2026-11-29_full runs/mistral7b-base_2026-11-29_full
```

## Matched few-shot direct control

EM / EX / VAL (predictions that fail to run). Held-out 244: TRC `trc_v2` 46.3 / 48.4 / 63.5 (89), direct zero-shot `mistral7b-base` 51.2 / 65.6 / 93.4 (16), direct 8-shot `mistral7b-fewshot` 45.1 / 60.7 / 89.3 (26). All 259: TRC 46.7 / 48.3 / 62.9 (96), direct zero-shot 50.2 / 64.1 / 91.9 (21), direct 8-shot 43.6 / 59.1 / 88.0 (31).
