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

**Joins separate the systems most.** On queries with two or more JOINs, EX is 33.0% for Mistral, 22.7% for the heuristic, 8.0% for FLAN-T5 and 2.3% for BiLSTM. Join errors are the largest primary category for the heuristic (37%), BiLSTM (31%) and FLAN-T5 (32%). For Mistral they come a close second (26.2%) after nested / set-op mismatches (27.3%).

**FLAN-T5 knows SQL but not the schema.** It almost always writes valid-looking SQL (2% syntax errors), but 37% of its predictions fail to run. Most of those are real columns attached to the wrong table (`T2.year` where `year` lives in another table). The labeler calls these hallucinations; the RQ1 rules count them as schema linking. Schema linking appears in 60% of its failures, and only 18% are true hallucinations (a column or table that exists nowhere). FLAN-T5's input format lists columns without keys or types, which may contribute.

**FLAN-T5 is not a zero-shot model.** Its model card (`juierror/flan-t5-text2sql-with-schema-v2`) lists Spider, SParC and CoSQL under "Dataset", without saying which splits. So it is a model already tuned for this task, unlike the base Mistral-7B. And since SParC and CoSQL reuse Spider's databases, the card does not let us rule out that it saw the dev databases. Its numbers should be read as those of a task-tuned model, not as a fair zero-shot comparison.

**Mistral writes the most SQL that is actually wrong SQL.**
- It has the most syntax / execution failures (19% primary). Over half of these are `ambiguous column name`: unqualified columns after a join.
- It has the most nested / set-operation mismatches (27% primary, 37% any). It reaches for subqueries and CTEs where gold uses a join or ORDER BY ... LIMIT. That over-engineering also explains its low EM (27.3%) next to its best-in-class EX.

**The heuristic is structurally limited, not confused.** It never produces invalid SQL. Its failures are what its templates cannot express: every set-operation query it misses is a nested / set-op failure, and on nested queries that share is 88%. It also has the highest share of condition errors (13% any), because it guesses values and operators from the question's words.

**BiLSTM fails everywhere.** It gets 7.2% EX, and 72% of its predictions do not run. Schema linking appears in 82% of its failures. The hand check shows many of its outputs are unrelated queries (wrong tables, templates repeated from training), so its category shares show *that* it fails rather than *how*. It is a floor, not a comparison point.

**Shared weak spots.**
- Aggregation / grouping appears in 20–34% of every system's failures (any), but it is the primary category for only 10–17% of them. When it is primary, the gold query has HAVING in only 12–28% of cases, so it isn't mainly a HAVING problem.
- Sort key, direction and LIMIT mistakes (ORDER BY / LIMIT / DISTINCT, 8.2–22.3% any) are rarely the only error (at most 1% primary).

## Reliability of the labels

The hand check agrees with the primary label in 74 of 89 sampled failures. 12 are partial (another problem matters as much), 1 is a disagreement, and 2 are Spider gold errors where the prediction was right (Mistral dev_0554 and dev_0960).

Agreement is 18/18 for the heuristic, 22/24 for FLAN-T5 and 20/24 for Mistral, but 14/23 for BiLSTM, whose unrelated outputs trigger several categories at once. Only 0.2% of failures, at most, are left unexplained by the rules.

## What this predicted for TRC, and what RQ3 measured

- **Expectation.** RQ1 suggested TRC might help with joins: Mistral's join and nesting choices and its ambiguous columns are the kind of error that TRC's tuple variables and deterministic translator rule out once a TRC is accepted.
- **Measurement (RQ3, held-out 244).** It did not work out. On the 95 held-out questions whose gold SQL has a JOIN, TRC gets 28.4% EX against 65.3% for zero-shot direct SQL. Only 42% of those TRCs pass the gates; when they do, TRC is at 67.5% vs 75.0%. The join weakness moved from the SQL into the model's TRC (see `reports/rq3/findings.md`).
- FLAN-T5's misattributed columns are the kind of error TRC's G2 schema gate catches before execution. RQ3 shows the same error in Mistral's TRCs, where G2 stops it but the repair retry rarely fixes it.
