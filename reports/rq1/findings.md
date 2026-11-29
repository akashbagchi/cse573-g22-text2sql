# RQ1 findings

Spider dev, all 1034 queries, one run per system. The tables are in `rq1_tables.md`, and the hand check of 89 sampled failures is in `hand_check.md`. The runs:

- heuristic: `runs/heuristic_2026-11-29_a`
- BiLSTM: `runs/bilstm_2026-11-29_a`, trained here (best epoch 8 of 14, early stopping)
- FLAN-T5 and Mistral-7B: Darren's `_full` runs, re-scored with the current evaluator (identical numbers)

| System | EX (%) | EM (%) | VAL (%) | Failed |
|---|--:|--:|--:|--:|
| Heuristic (rules) | 46.7 | 39.7 | 100.0 | 551 |
| BiLSTM seq2seq | 7.2 | 4.2 | 28.2 | 960 |
| FLAN-T5 (Text2SQL) | 50.4 | 48.4 | 63.2 | 513 |
| Mistral-7B (base) | 55.3 | 27.3 | 81.8 | 462 |

## How the failure modes differ

**Joins separate the systems most.** On queries with two or more JOINs, EX is 33.0% for Mistral, 22.7% for the heuristic, 8.0% for FLAN-T5 and 2.3% for BiLSTM. Join errors are the largest primary category for the heuristic (37%), FLAN-T5 (32%) and Mistral (26%).

**FLAN-T5 knows SQL but not the schema.** It almost always writes valid-looking SQL (2% syntax errors), but 37% of its predictions fail to run. Most of those are real columns attached to the wrong table (`T2.year` where `year` lives in another table). The labeler calls these hallucinations; the RQ1 rules count them as schema linking. Schema linking appears in 60% of its failures, and only 18% are true hallucinations (a column or table that exists nowhere). FLAN-T5's input format lists columns without keys or types, which likely contributes.

**Mistral writes the most SQL that is actually wrong SQL.**
- It has the most syntax / execution failures (19% primary). Over half of these are `ambiguous column name`: unqualified columns after a join.
- It has the most nested / set-operation mismatches (27% primary, 37% any). It reaches for subqueries and CTEs where gold uses a join or ORDER BY ... LIMIT. That over-engineering also explains its low EM (27.3%) next to its best-in-class EX.

**The heuristic is structurally limited, not confused.** It never produces invalid SQL. Its failures are what its templates cannot express: every set-operation query it misses is a nested / set-op failure, and on nested queries that share is 88%. It also has the highest share of condition errors (13% any), because it guesses values and operators from the question's words.

**BiLSTM fails everywhere.** It gets 7.2% EX, and 72% of its predictions do not run. Schema linking appears in 82% of its failures. The hand check shows many of its outputs are unrelated queries (wrong tables, templates repeated from training), so its category shares show *that* it fails rather than *how*. It is a floor, not a comparison point.

**Shared weak spots.**
- Aggregation / grouping is a secondary problem for all four systems (20–34% any). It is primary mostly for HAVING queries.
- Sort direction and LIMIT mistakes (ORDER BY / LIMIT / DISTINCT, 7–18% any) are rarely the only error.

## Reliability of the labels

The hand check agrees with the primary label in 74 of 89 sampled failures. 12 are partial (another problem matters as much), 1 is a disagreement, and 2 are Spider gold errors where the prediction was right (Mistral dev_0554 and dev_0960).

Agreement is 18/18 for the heuristic, 22/24 for FLAN-T5 and 20/24 for Mistral, but 14/23 for BiLSTM, whose unrelated outputs trigger several categories at once. Only 0.2% of failures, at most, are left unexplained by the rules.

## Implications for TRC and QLoRA

- The TRC subset targets joins and selections. That is exactly where Mistral loses most, through join and nesting choices and through ambiguous columns, which TRC's tuple variables and deterministic translator rule out by construction.
- FLAN-T5's misattributed columns are the kind of error TRC's G2 schema gate catches before execution.
