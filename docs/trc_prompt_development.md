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
