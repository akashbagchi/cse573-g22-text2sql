# RQ3: direct SQL vs TRC → SQL

The TRC prompt was written after reading its outputs on the first 15 subset ids (docs/trc_prompt_development.md). **The held-out ids are the numbers to report.**

## Held-out ids (244)

244 queries. Same model: `mistral7b-base_2026-11-29_full` (direct SQL) and `mistral7b-trc_2026-11-29_full` (TRC). Gate failures score 0 on EM / EX and count as invalid; the denominator is always all of these queries.

### Headline

| System | EM (%) | EX (%) | VAL (%) | COV (%) |
|---|--:|--:|--:|--:|
| Direct SQL | 51.2 | 65.6 | 93.4 | – |
| TRC → SQL | 46.3 | 48.4 | 63.5 | 63.5 |
| TRC → SQL without repair successes | 45.1 | 45.9 | 56.6 | 56.6 |
| TRC → SQL, direct SQL on gate failures (secondary) | 59.4 | 68.0 | 96.7 | – |

### Paired comparison (same queries)

| Queries | N | Both right | Only TRC | Only direct | Neither | McNemar p |
|---|--:|--:|--:|--:|--:|--:|
| All, EX | 244 | 100 | 18 | 60 | 66 | < 0.001 |
| All, EM | 244 | 81 | 32 | 44 | 87 | 0.207 |
| Passed every TRC gate, EX | 155 | 100 | 18 | 12 | 25 | 0.362 |

### By gold SQL structure

| Structure | N | Direct EX (%) | TRC EX (%) | TRC COV (%) | Passed | TRC EX on passed (%) | Direct EX on the same (%) |
|---|--:|--:|--:|--:|--:|--:|--:|
| simple | 149 | 65.8 | 61.1 | 77.2 | 115 | 79.1 | 71.3 |
| join | 95 | 65.3 | 28.4 | 42.1 | 40 | 67.5 | 75.0 |
| multiple_joins | 24 | 45.8 | 8.3 | 20.8 | 5 | 40.0 | 60.0 |

### Gate failures and the repair retry

| Gate | Final failures | % of queries | First-try failures | Retried | Repaired |
|---|--:|--:|--:|--:|--:|
| parse | 50 | 20.5 | 47 | 47 | 2 |
| schema | 39 | 16.0 | 58 | 58 | 15 |
| scope | 0 | 0.0 | 1 | 1 | 0 |
| nesting | 0 | 0.0 | 0 | 0 | 0 |
| execute | 0 | 0.0 | 0 | 0 | 0 |
| **total** | 89 | 36.5 | 106 | 106 | 17 |

EX on the 17 repaired queries: 35.3%.

### What stopped the gate failures (final try)

| Error | Count | % of failures |
|---|--:|--:|
| G1: conjuncts separated by commas instead of AND | 30 | 33.7 |
| G2: attribute exists, but on another relation | 13 | 14.6 |
| G2: tuple variable unbound, bound twice or used out of scope | 11 | 12.4 |
| G2: relation does not exist | 11 | 12.4 |
| G1: SQL syntax inside TRC (a (SELECT ...) subquery, IN (...), a call as a value, NOT after a term) | 10 | 11.2 |
| G1: malformed table binding (a column, two arguments or a prefix in rel(v)) | 6 | 6.7 |
| G2: relation binding inside OR (usually A AND B OR C without parentheses) | 3 | 3.4 |
| G1: unbalanced parentheses or braces | 3 | 3.4 |
| G2: attribute exists nowhere in the database | 1 | 1.1 |
| G1: other syntax error | 1 | 1.1 |

### Failure categories (primary, count of queries)

RQ1 categories for wrong answers; TRC's gate failures are their own rows.

| Category | Direct SQL | TRC → SQL |
|---|--:|--:|
| Syntax / execution | 3 | 0 |
| Schema hallucination | 2 | 0 |
| Schema linking | 14 | 14 |
| Join | 34 | 18 |
| Nested / set op | 14 | 0 |
| Aggregation / grouping | 4 | 0 |
| Condition | 13 | 5 |
| ORDER BY / LIMIT / DISTINCT | 0 | 0 |
| Unexplained | 0 | 0 |
| Gate failure: parse | – | 50 |
| Gate failure: schema | – | 39 |
| **Wrong (EX = 0)** | 84 | 126 |

## All subset ids (259)

259 queries. Same model: `mistral7b-base_2026-11-29_full` (direct SQL) and `mistral7b-trc_2026-11-29_full` (TRC). Gate failures score 0 on EM / EX and count as invalid; the denominator is always all of these queries.

### Headline

| System | EM (%) | EX (%) | VAL (%) | COV (%) |
|---|--:|--:|--:|--:|
| Direct SQL | 50.2 | 64.1 | 91.9 | – |
| TRC → SQL | 46.7 | 48.3 | 62.9 | 62.9 |
| TRC → SQL without repair successes | 45.6 | 45.9 | 56.4 | 56.4 |
| TRC → SQL, direct SQL on gate failures (secondary) | 59.8 | 67.6 | 95.8 | – |

### Paired comparison (same queries)

| Queries | N | Both right | Only TRC | Only direct | Neither | McNemar p |
|---|--:|--:|--:|--:|--:|--:|
| All, EX | 259 | 103 | 22 | 63 | 71 | < 0.001 |
| All, EM | 259 | 84 | 37 | 46 | 92 | 0.380 |
| Passed every TRC gate, EX | 163 | 103 | 22 | 13 | 25 | 0.175 |

### By gold SQL structure

| Structure | N | Direct EX (%) | TRC EX (%) | TRC COV (%) | Passed | TRC EX on passed (%) | Direct EX on the same (%) |
|---|--:|--:|--:|--:|--:|--:|--:|
| simple | 157 | 64.3 | 59.9 | 75.2 | 118 | 79.7 | 71.2 |
| join | 102 | 63.7 | 30.4 | 44.1 | 45 | 68.9 | 71.1 |
| multiple_joins | 28 | 42.9 | 14.3 | 28.6 | 8 | 50.0 | 50.0 |

### Gate failures and the repair retry

| Gate | Final failures | % of queries | First-try failures | Retried | Repaired |
|---|--:|--:|--:|--:|--:|
| parse | 55 | 21.2 | 53 | 53 | 2 |
| schema | 41 | 15.8 | 59 | 59 | 15 |
| scope | 0 | 0.0 | 1 | 1 | 0 |
| nesting | 0 | 0.0 | 0 | 0 | 0 |
| execute | 0 | 0.0 | 0 | 0 | 0 |
| **total** | 96 | 37.1 | 113 | 113 | 17 |

EX on the 17 repaired queries: 35.3%.

### What stopped the gate failures (final try)

| Error | Count | % of failures |
|---|--:|--:|
| G1: conjuncts separated by commas instead of AND | 30 | 31.2 |
| G1: SQL syntax inside TRC (a (SELECT ...) subquery, IN (...), a call as a value, NOT after a term) | 13 | 13.5 |
| G2: attribute exists, but on another relation | 13 | 13.5 |
| G2: tuple variable unbound, bound twice or used out of scope | 12 | 12.5 |
| G2: relation does not exist | 11 | 11.5 |
| G1: malformed table binding (a column, two arguments or a prefix in rel(v)) | 8 | 8.3 |
| G2: relation binding inside OR (usually A AND B OR C without parentheses) | 3 | 3.1 |
| G1: unbalanced parentheses or braces | 3 | 3.1 |
| G2: attribute exists nowhere in the database | 2 | 2.1 |
| G1: other syntax error | 1 | 1.0 |

### Failure categories (primary, count of queries)

RQ1 categories for wrong answers; TRC's gate failures are their own rows.

| Category | Direct SQL | TRC → SQL |
|---|--:|--:|
| Syntax / execution | 7 | 0 |
| Schema hallucination | 2 | 0 |
| Schema linking | 14 | 14 |
| Join | 37 | 19 |
| Nested / set op | 14 | 0 |
| Aggregation / grouping | 4 | 0 |
| Condition | 15 | 5 |
| ORDER BY / LIMIT / DISTINCT | 0 | 0 |
| Unexplained | 0 | 0 |
| Gate failure: parse | – | 55 |
| Gate failure: schema | – | 41 |
| **Wrong (EX = 0)** | 93 | 134 |

## Development ids (15, not held out)

15 queries. Same model: `mistral7b-base_2026-11-29_full` (direct SQL) and `mistral7b-trc_2026-11-29_full` (TRC). Gate failures score 0 on EM / EX and count as invalid; the denominator is always all of these queries.

### Headline

| System | EM (%) | EX (%) | VAL (%) | COV (%) |
|---|--:|--:|--:|--:|
| Direct SQL | 33.3 | 40.0 | 66.7 | – |
| TRC → SQL | 53.3 | 46.7 | 53.3 | 53.3 |
| TRC → SQL without repair successes | 53.3 | 46.7 | 53.3 | 53.3 |
| TRC → SQL, direct SQL on gate failures (secondary) | 66.7 | 60.0 | 80.0 | – |

### Paired comparison (same queries)

| Queries | N | Both right | Only TRC | Only direct | Neither | McNemar p |
|---|--:|--:|--:|--:|--:|--:|
| All, EX | 15 | 3 | 4 | 3 | 5 | 1.000 |
| All, EM | 15 | 3 | 5 | 2 | 5 | 0.453 |
| Passed every TRC gate, EX | 8 | 3 | 4 | 1 | 0 | 0.375 |

## Matched few-shot control

`mistral7b-fewshot_2026-11-29_subset259`: direct SQL from the same model, shown the same 8 examples as each TRC prompt (the TRC run's `fewshot_ids`) written as gold SQL, with no repair retry.

| Queries | System | EM (%) | EX (%) | VAL (%) | COV (%) |
|---|---|--:|--:|--:|--:|
| Held out (244) | Direct SQL, zero-shot | 51.2 | 65.6 | 93.4 | – |
| | Direct SQL, 8-shot | 45.1 | 60.7 | 89.3 | – |
| | TRC → SQL, 8-shot | 46.3 | 48.4 | 63.5 | 63.5 |
| All (259) | Direct SQL, zero-shot | 50.2 | 64.1 | 91.9 | – |
| | Direct SQL, 8-shot | 43.6 | 59.1 | 88.0 | – |
| | TRC → SQL, 8-shot | 46.7 | 48.3 | 62.9 | 62.9 |

Paired EX. 'Only A' and 'Only B' follow the order in the comparison's name.

| Queries | Comparison | N | Both right | Only A | Only B | Neither | McNemar p |
|---|---|--:|--:|--:|--:|--:|--:|
| Held out | TRC vs 8-shot | 244 | 89 | 29 | 59 | 67 | 0.002 |
| Held out | TRC vs 8-shot, TRC passed every gate | 155 | 89 | 29 | 14 | 23 | 0.032 |
| Held out | 8-shot vs zero-shot | 244 | 130 | 18 | 30 | 66 | 0.111 |
| All | TRC vs 8-shot | 259 | 92 | 33 | 61 | 73 | 0.005 |
| All | TRC vs 8-shot, TRC passed every gate | 163 | 92 | 33 | 14 | 24 | 0.008 |
| All | 8-shot vs zero-shot | 259 | 134 | 19 | 32 | 74 | 0.092 |
