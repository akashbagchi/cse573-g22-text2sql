# RQ3 findings

**Does a constrained TRC intermediate improve SQL generation over direct Text-to-SQL?**

Setup:
- **Subset:** the frozen TRC subset, 259 dev queries (`reports/trc_subset`, sha256 `b9f1de680f4a`).
- **Held-out ids:** the TRC prompt (`trc_v2`) was written after reading the model's outputs on the first 15 ids (`docs/trc_prompt_development.md`), so **the 244 held-out ids are the numbers to report**. All 259 and the 15 development ids are in `rq3_tables.md`.
- **Model:** Mistral-7B, Ollama Q4_K_M, temperature 0, for all three systems.
- **Direct SQL, zero-shot:** `mistral7b-base_2026-11-29_full`, cut down to the subset.
- **Direct SQL, 8-shot (matched control):** `mistral7b-fewshot_2026-11-29_subset259`. Each query sees the same 8 examples as its TRC prompt, written as gold SQL, with no retry.
- **TRC → SQL:** `mistral7b-trc_2026-11-29_full`, 8 TRC examples from other databases (none from the query's own database, and never its own gold), with one repair retry.
- **Scoring:** a query that fails a gate scores 0, and the denominator is always every query in the group. The hand check is in `hand_check.md`.

## Answer

**Overall, no: TRC loses to direct SQL, with or without the examples.**

| Held-out 244 | EM | EX | VAL | COV |
|---|--:|--:|--:|--:|
| Direct SQL, zero-shot | 51.2 | **65.6** | 93.4 | – |
| Direct SQL, 8-shot | 45.1 | 60.7 | 89.3 | – |
| TRC → SQL, 8-shot | 46.3 | 48.4 | 63.5 | 63.5 |
| TRC → SQL without repair successes | 45.1 | 45.9 | 56.6 | 56.6 |
| TRC, zero-shot direct SQL on gate failures (secondary) | 59.4 | 68.0 | 96.7 | – |

All 259 give the same picture: 64.1% EX for zero-shot, 59.1% for 8-shot and 48.3% for TRC (COV 62.9%).

Paired EX on the held-out ids (exact McNemar test):

| Comparison | Right only with the first | Right only with the second | p |
|---|--:|--:|--:|
| TRC vs zero-shot direct | 18 | 60 | < 0.001 |
| TRC vs 8-shot direct | 29 | 59 | 0.002 |
| 8-shot vs zero-shot direct | 18 | 30 | 0.11 |

**The examples don't explain the gap.** Giving direct SQL the same 8 examples makes it slightly worse, not better (60.7% vs 65.6%; not significant). So the 8-shot prompt doesn't account for TRC's results either way.

**When the TRC passes its gates, the representation helps.** On the 155 held-out queries (64%) that pass every gate:
- Against matched 8-shot direct SQL, TRC is significantly better: 29 right only with TRC vs 14 only with direct (p = 0.032).
- Against zero-shot direct SQL it is level: 76.1% vs 72.3% EX, 18 vs 12, p = 0.36.

The overall loss comes from the 36% of queries whose TRC never gets through the gates. Zero-shot direct SQL is right on 48 of those 89.

**The development ids show why the split matters.** On the 15 ids the prompt was tuned on, TRC beats zero-shot direct SQL (46.7% vs 40.0% EX). On the held-out ids it loses by 17 points.

## Why the gates fail (held-out 244)

- **G1 parse: 50 queries (20.5%).** The model doesn't keep to the grammar.
  - Commas instead of AND (30; `{ p.PetID | Has_Pet(x), Student(s), ... }`). The `trc_v2` prompt already says "no commas between conditions"; the model writes them anyway.
  - SQL syntax inside the TRC (10): `(SELECT ...)` subqueries, `IN (...)`, calls used as values, `NOT` after a term.
  - Malformed table bindings (6): a column, two arguments or a prefix inside `rel(v)`.
  - Unbalanced parentheses or braces (3); other (1).
- **G2 schema: 39 queries (16.0%).**
  - Attributes on the wrong relation (13; RQ1's schema-linking error, now caught before execution).
  - Unbound or re-bound tuple variables (11).
  - Relations that don't exist (11; for example `student` for `Students`, or a column name used as a relation).
  - Bindings inside an unparenthesised OR (3); an attribute that exists nowhere (1).
- **G3 / G4: no final failures.** No final TRC used an out-of-scope construct, nested `EXISTS` too deeply, or produced SQL that failed to run. One first try did hit G3: dev_0692 used `NOT`, and its retry then failed another gate. Every final failure is the model's TRC; the validator and translator never broke anything.

The parse labels follow the same order as Darren's `scripts/analyze_trc_run.py`, so both reports count 30 comma failures. When a TRC has a comma error and a more specific problem (a malformed binding or unbalanced brackets), the specific problem gets the label.

**The repair retry barely helps.** It fixed 17 of the 106 retried held-out queries (16%), and 15 of those had failed G2. Even when the error message names the problem, parse errors almost never get fixed: 2 of 47.

**A stricter grammar isn't the main obstacle.** In an exploratory check, not part of the scoring, reading commas as AND lets 17 of the 30 comma failures pass the gates. Only 9 of those are then right, which would raise held-out TRC EX from 48.4% to about 52.0%, still far below 65.6%.

## Which failure modes TRC removes, and which it adds

Primary RQ1 category of every wrong held-out query, zero-shot direct vs TRC:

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

- **Removed by construction:** the SQL from an accepted TRC always runs, and never uses subqueries, set operations or aggregation the question doesn't need.
- **Joins are not fixed.** The table rows count different queries in each column, so 34 → 18 does not mean TRC halves join errors. Following the same queries instead:
  - Of the 34 queries whose direct SQL is primarily a join error, TRC gets 4 right; 21 fail a gate and 9 are still wrong.
  - On all 95 held-out questions whose gold SQL has a JOIN, TRC is wrong on 68 and zero-shot direct SQL on 33.
- **What TRC fixes**, from the 18 held-out queries where only TRC is right (hand-checked): zero-shot direct SQL over-engineers.
  - 6 add id or name columns.
  - 5 add a join nobody asked for.
  - 5 use a needless subquery.
  - 2 read the question differently from gold.

  These are the Mistral weaknesses from RQ1 (nested / set-op mismatches, low EM).
- **What TRC still gets wrong**, from the 12 held-out queries where only zero-shot direct SQL is right:
  - 5 project the wrong attribute.
  - 4 use the wrong relation.
  - 2 bind a variable but never link it.
  - 1 is unrelated to the question.
- **Cross products.** Among all accepted TRCs there are 6 cross products (5 held out): a tuple variable bound but never linked, which the translator faithfully turns into a JOIN with no ON. All 6 are wrong.
- **Schema linking stays at 14 in both columns.** TRC moves the error from SQL to TRC rather than removing it.

**By structure (held-out):**
- On simple queries TRC is close (61.1% vs 65.8% EX against zero-shot).
- On joins it falls apart, because coverage drops to 42% on JOIN queries and 21% on multi-join queries.
- Where joins do pass the gates, TRC trails a little (67.5% vs 75.0% on 40 queries; with multiple joins, 40% vs 60% on only 5).

## Caveats

- **Later changes would be tuned on the held-out ids.** Any prompt or gate change motivated by these results would be designed by looking at the same 244 ids. Numbers from such a rerun would be optimistic, and should be reported as post-hoc.
- **One model, one run.** The subset has no nested gold queries (see `reports/trc_subset`), so `EXISTS` only stood in for joins, never for a gold subquery. The model did use it: 73 of the 244 held-out final TRCs contain `EXISTS`, 32 of them among the 155 accepted.
- **Coverage is capped by the model's TRC, not the grammar.** Every final gate failure is an output problem, and a prompt rule alone hasn't stopped the comma habit. A constrained decoder that can only emit grammatical TRC would attack the main loss directly.

## Possible follow-up (team decision)

- **For Akash, G2:** report a tuple variable with no link to the others as a schema error, so the repair retry can fix it. It would catch the 6 cross products (5 held out). It only changes results through a new TRC run, and that run would be post-hoc.
