# RQ2 findings

**Which failure categories does QLoRA fine-tuning improve?**

Setup:
- **Model:** Mistral-7B-Instruct-v0.3, 4-bit NF4, run through Bruce's Hugging Face pipeline with and without the QLoRA adapter. Both sides use the same prompt (`mistral_sql_v1`), schema format and decoding; only the adapter differs.
- **Training:** QLoRA (rank 16, alpha 32, all linear layers), 2 epochs on all 8,659 Spider train examples (`experiments/qlora_full`).
- **Evaluation:** all 1,034 Spider dev queries. Dev databases never appear in training (Spider's database split).
- **Source:** the paired predictions in `experiments/analysis/paired_transitions.jsonl`, re-scored with the shared evaluator; every EM / EX / VAL matched Bruce's file. The tables are in `rq2_tables.md`, and the hand check is in `hand_check.md`.

## Answer

**Fine-tuning helps a lot, and on every kind of query.**

| | EM | EX | VAL |
|---|--:|--:|--:|
| Base | 30.7 | 58.1 | 84.8 |
| QLoRA | 70.2 | **75.0** | 90.7 |

- **EX:** QLoRA fixes 235 queries the base got wrong and breaks 60 it got right (exact McNemar p < 0.001).
- **EM** jumps far more than EX (+39.6 vs +16.9 points), because fine-tuning teaches Spider's annotation style: `count(*)` rather than `COUNT(DISTINCT id)`, no extra columns, Spider's aliases. EM rewards that style directly.
- **By hardness**, EX rises on every level (+15 to +24 points).

## Which failure categories it fixes

Fix rate by the base failure's primary category (RQ1 categories):

| Base failure | Base failures | Fixed by QLoRA | Fix rate |
|---|--:|--:|--:|
| Syntax / execution | 50 | 36 | 72% |
| Schema linking | 57 | 38 | 67% |
| Schema hallucination | 11 | 7 | 64% |
| Aggregation / grouping | 50 | 25 | 50% |
| Nested / set op | 127 | 63 | 50% |
| Join | 118 | 58 | 49% |
| Condition | 17 | 5 | 29% |

- **Queries that don't run nearly disappear:** syntax / execution failures go from 50 to 1. The base's errors were mostly `ambiguous column name` (31) and functions SQLite doesn't have (7), such as `YEAR()`.
- **Over-engineering mostly goes away.** Nested / set-op mismatches drop from 127 to 43: the base's needless subqueries and joins turn into the plain queries or INTERSECTs gold uses.
- **By structure**, the biggest EX gains are on set operations (+36.2 points), HAVING (+27.8), ORDER BY (+24.1) and LIMIT (+23.3), all significant.

## Which failures remain, or appear

QLoRA's 258 failures by primary category, split into broken (the base was right) and still wrong:

| Category | Base | QLoRA | Broken | Still wrong |
|---|--:|--:|--:|--:|
| Join | 118 | 76 | 17 | 59 |
| Nested / set op | 127 | 43 | 8 | 35 |
| Schema linking | 57 | 41 | 10 | 31 |
| Aggregation / grouping | 50 | 36 | 9 | 27 |
| Condition | 17 | **30** | 5 | 25 |
| Schema hallucination | 11 | **23** | 8 | 15 |
| Syntax / execution | 50 | 1 | 0 | 1 |
| Unexplained / other | 3 | 8 | 3 | 5 |

- **Joins persist.** They are QLoRA's largest failure category (76; 29.5% of failures). On queries with two or more JOINs, EX only moves from 31.8% to 38.6% (15 fixed, 9 broken, p = 0.31, not significant).
- **New errors come from guessing in Spider's style.** Condition errors rise from 17 to 30 and hallucinations from 11 to 23. The hand check shows why: the fine-tuned model writes Spider-looking names and values instead of reading the schema. Examples are `pet_type` for `PetType`, `independyear` for `IndepYear`, `'left'` for `'L'`, and lowercase `'english'`.
- **Some "broken" queries are not errors.** In 2 of the 12 sampled broken queries the answer is a tie under `LIMIT 1` (every airline has 100 flights; five countries have 12 languages). QLoRA's answer is as correct as gold's, but EX marks it wrong.

## Reliability

- **Hand check:** I read 12 random fixed and 12 random broken queries. The primary category is the main error in 21 of 24. Two are the tie artifacts above, and one is an ORDER BY key error labeled as aggregation.
- **Unexplained:** only 7 of QLoRA's failures (2.7%) are left unexplained by the rules.

## How RQ2 fits with RQ1 and RQ3

- **The base model differs between RQ2 and RQ1/RQ3.** RQ2's base is Mistral in 4-bit NF4 through Hugging Face (58.1% EX). RQ1 and RQ3 used the same model through Ollama with a different 4-bit quantization (55.3% EX). Within each RQ the comparison is like for like.
- **Fine-tuning fixes what TRC was meant to fix.** QLoRA removes the over-engineering RQ1 found in Mistral and TRC fixed only when its gates passed: needless subqueries, extra columns, non-SQLite functions.
- **Fine-tuning does it without TRC's coverage cost.** On the 244 held-out TRC subset ids, QLoRA gets 78.7% EX, against 70.5% for its own base, 65.6% for Ollama direct SQL and 48.4% for TRC.
- **Neither fixes multi-join queries.** QLoRA barely moves them (+6.8 points, not significant), and TRC's coverage collapses on them (21% held out).

## Caveats

- **One training run** (seed 42), so there is no variance estimate across seeds.
- **Part of the EM gain is style, not reasoning.** Training on Spider's gold SQL teaches its conventions, and EM measures them. EX is the fairer measure of answering correctly.
- **Ties under `LIMIT 1`** make EX count some correct answers as wrong, for both systems.
