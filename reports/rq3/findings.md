# RQ3 findings

**Does a constrained TRC intermediate improve SQL generation over direct Text-to-SQL?**

Setup:
- **Subset:** the frozen TRC subset, 259 dev queries (`reports/trc_subset`, sha256 `b9f1de680f4a`).
- **Held-out ids:** the TRC prompt (`trc_v2`) was written after reading the model's outputs on the first 15 ids (`docs/trc_prompt_development.md`), so **the 244 held-out ids are the numbers to report**. All 259 and the 15 development ids are in `rq3_tables.md`.
- **Model:** Mistral-7B, Ollama Q4_K_M, temperature 0, for both systems.
- **Direct SQL:** `mistral7b-base_2026-11-29_full`, zero-shot, cut down to the subset.
- **TRC → SQL:** `mistral7b-trc_2026-11-29_full`, 8-shot TRC examples from other databases (none from the query's own database, and never its own gold), with one repair retry.
- **Scoring:** a query that fails a gate scores 0, and the denominator is always every query in the group. The hand check is in `hand_check.md`.

## Answer

**Overall, no: TRC loses.**

| Held-out 244 | EM | EX | VAL | COV |
|---|--:|--:|--:|--:|
| Direct SQL | 51.2 | **65.6** | 93.4 | – |
| TRC → SQL | 46.3 | 48.4 | 63.5 | 63.5 |
| TRC → SQL without repair successes | 45.1 | 45.9 | 56.6 | 56.6 |
| TRC, direct SQL on gate failures (secondary) | 59.4 | 68.0 | 96.7 | – |

All 259 give the same picture: 64.1% EX for direct SQL vs 48.3% for TRC, with COV 62.9%.

On held-out EX the paired difference is clear: 60 queries are right only with direct SQL and 18 only with TRC (exact McNemar p < 0.001). On EM the two are level (44 vs 32, p = 0.21).

**When the TRC passes its gates, it is about as good as direct SQL.** On the 155 held-out queries (64%) that passed every gate, TRC gets 76.1% EX and direct SQL 72.3%: 18 right only with TRC vs 12 only with direct, p = 0.36, so not significant. The loss comes from the 36% of queries where the TRC never gets through the gates, and direct SQL is right on 48 of those 89.

**The development ids show why the split matters.** On the 15 ids the prompt was tuned on, TRC beats direct SQL (46.7% vs 40.0% EX). On the held-out ids it loses by 17 points.

## Why the gates fail (held-out 244)

- **G1 parse: 50 queries (20.5%).** The model doesn't keep to the grammar.
  - Commas instead of AND (34; `{ p.PetID | Has_Pet(x), Student(s), ... }`). The `trc_v2` prompt already says "no commas between conditions"; the model writes them anyway.
  - SQL pasted into the TRC (12): `(SELECT ...)` subqueries, `NOT EXISTS` after a term, calls like `rel(v)` used as values.
- **G2 schema: 39 queries (16.0%).**
  - Attributes on the wrong relation (13; RQ1's schema-linking error, now caught before execution).
  - Unbound or re-bound tuple variables (11).
  - Relations that don't exist (11; for example `student` for `Students`, or a column name used as a relation).
  - Bindings inside an unparenthesised OR (3).
- **G3 / G4: none.** No query used an out-of-scope construct, nested `EXISTS` too deeply, or produced SQL that failed to run. Every failure is the model's TRC; the validator and translator never broke anything.

These error types come from rules in `text2sql/rq3_analysis.py`. Darren's `docs/trc_prompt_development.md` labels the same failures with slightly different rules (it counts 30 comma failures), so the counts differ a little but tell the same story.

**The repair retry barely helps.** It fixed 17 of the 106 retried held-out queries (16%), and 15 of those had failed G2. Even when the error message names the problem, parse errors almost never get fixed: 2 of 47.

**A stricter grammar isn't the main obstacle.** In an exploratory check, not part of the scoring, reading commas as AND lets 17 of the 34 comma failures pass the gates. Only 9 of those are then right, which would raise held-out TRC EX from 48.4% to about 52.0%, still far below 65.6%.

## Which failure modes TRC removes, and which it adds

Primary RQ1 category of every wrong held-out query:

| Category | Direct | TRC |
|---|--:|--:|
| Syntax / execution | 3 | 0 |
| Schema hallucination | 2 | 0 |
| Schema linking | 14 | 14 |
| Join | 34 | 18 |
| Nested / set op | 14 | 0 |
| Aggregation / grouping | 4 | 0 |
| Condition | 13 | 5 |
| Gate failure (parse / schema) | – | 50 / 39 |
| **Wrong** | 84 | 126 |

- **Removed by construction:** the SQL from accepted TRC always runs, never uses subqueries or set operations the question doesn't need, and never adds aggregation. Join errors roughly halve (34 → 18) and condition errors drop (13 → 5).
- **What TRC fixes**, from the 18 held-out queries where only TRC is right (hand-checked): direct SQL over-engineers.
  - 6 add id or name columns.
  - 5 add a join nobody asked for.
  - 5 use a needless subquery.
  - 2 read the question differently from gold.

  These are the Mistral weaknesses from RQ1 (nested / set-op mismatches, low EM).
- **What TRC still gets wrong**, from the 12 held-out queries where only direct SQL is right:
  - 5 project the wrong attribute.
  - 4 use the wrong relation.
  - 2 bind a variable but never link it, which the translator faithfully turns into a cross product.
  - 1 is unrelated to the question.

  Schema linking stays at 14 in both columns: TRC moves the error from SQL to TRC rather than removing it.

**By structure (held-out):**
- On simple queries TRC is close (61.1% vs 65.8% EX).
- On joins it falls apart, because coverage drops to 42% on JOIN queries and 21% on multi-join queries.
- Where joins do pass the gates, TRC trails a little (67.5% vs 75.0% on 40 queries; with multiple joins, 40% vs 60% on only 5).

## Caveats

- **Prompting is not matched.** TRC uses 8 examples and direct SQL is zero-shot, so part of TRC's advantage on accepted queries may come from the examples, not the representation. A direct-SQL run with the same 8 examples, written as SQL, would settle it.
- **Later changes would be tuned on the held-out ids.** Any prompt or gate change motivated by these results would be designed by looking at the same 244 ids. Numbers from such a rerun would be optimistic, and should be reported as post-hoc.
- **One model, one run.** The subset has no nested queries (see `reports/trc_subset`), so TRC's EXISTS handling was barely exercised.
- **Coverage is capped by the model's TRC, not the grammar.** Every gate failure is an output problem, and a prompt rule alone hasn't stopped the comma habit. A constrained decoder that can only emit grammatical TRC would attack the main loss directly.

## Possible follow-ups (team decisions)

- **For Darren and Akash's task 4:** a direct-SQL run that shows each query the same 8 examples (`fewshot_ids` in the TRC run), written as gold SQL. This is a fair-baseline control, not tuning, and it needs Ollama.
- **For Akash, G2:** report a tuple variable with no link to the others as a schema error, so the repair retry can fix it. It would catch the 3 cross products (2 held out). It only changes results through a new TRC run, and that run would be post-hoc.
