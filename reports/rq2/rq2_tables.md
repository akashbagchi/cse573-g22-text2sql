# RQ2: Mistral-7B base vs QLoRA

All 1034 Spider dev queries. Base: `Mistral-7B-Instruct-v0.3, 4-bit NF4, no adapter`; QLoRA: `same, with the QLoRA adapter`. Same model loading, prompt and decoding on both sides; only the adapter differs.

## Headline

| System | EM (%) | EX (%) | VAL (%) |
|---|--:|--:|--:|
| Base | 30.7 | 58.1 | 84.8 |
| QLoRA | 70.2 | 75.0 | 90.7 |

## Paired transitions

| Metric | Both right | Fixed | Broken | Both wrong | McNemar p |
|---|--:|--:|--:|--:|--:|
| EX | 541 | 235 | 60 | 198 | < 0.001 |
| EM | 294 | 432 | 23 | 285 | < 0.001 |

## Which base failures QLoRA fixes (by the base failure's primary category)

| Base failure category | Base failures | Fixed | Fix rate (%) | Still wrong, same category | Still wrong, other category |
|---|--:|--:|--:|--:|--:|
| Syntax / execution | 50 | 36 | 72.0 | 1 | 13 |
| Schema hallucination | 11 | 7 | 63.6 | 0 | 4 |
| Nested / set op | 127 | 63 | 49.6 | 18 | 46 |
| Join | 118 | 58 | 49.2 | 27 | 33 |
| Aggregation / grouping | 50 | 25 | 50.0 | 17 | 8 |
| Schema linking | 57 | 38 | 66.7 | 7 | 12 |
| Condition | 17 | 5 | 29.4 | 10 | 2 |
| ORDER BY / LIMIT / DISTINCT | 3 | 3 | 100.0 | 0 | 0 |

## Failure categories before and after (primary, count of failed queries)

QLoRA's failures are split into broken (the base was right) and still wrong (both wrong).

| Category | Base | QLoRA | QLoRA: broken | QLoRA: still wrong |
|---|--:|--:|--:|--:|
| Syntax / execution | 50 | 1 | 0 | 1 |
| Schema hallucination | 11 | 23 | 8 | 15 |
| Nested / set op | 127 | 43 | 8 | 35 |
| Join | 118 | 76 | 17 | 59 |
| Aggregation / grouping | 50 | 36 | 9 | 27 |
| Schema linking | 57 | 41 | 10 | 31 |
| Condition | 17 | 30 | 5 | 25 |
| ORDER BY / LIMIT / DISTINCT | 3 | 1 | 0 | 1 |
| Unexplained | 0 | 7 | 3 | 4 |
| **Failed queries** | 433 | 258 | 60 | 198 |

## By gold SQL structure (a query can be in several rows)

| Group | N | Base EX (%) | QLoRA EX (%) | Change (pp) | Fixed | Broken | McNemar p |
|---|--:|--:|--:|--:|--:|--:|--:|
| Simple | 157 | 70.7 | 84.7 | +14.0 | 28 | 6 | < 0.001 |
| JOIN | 408 | 51.0 | 61.0 | +10.0 | 78 | 37 | < 0.001 |
| Multiple JOINs | 88 | 31.8 | 38.6 | +6.8 | 15 | 9 | 0.307 |
| Aggregation | 551 | 58.1 | 74.0 | +16.0 | 124 | 36 | < 0.001 |
| GROUP BY | 277 | 51.6 | 70.0 | +18.4 | 76 | 25 | < 0.001 |
| HAVING | 79 | 48.1 | 75.9 | +27.8 | 25 | 3 | < 0.001 |
| Nested Query | 83 | 38.6 | 57.8 | +19.3 | 21 | 5 | 0.002 |
| Set Operations | 80 | 23.8 | 60.0 | +36.2 | 35 | 6 | < 0.001 |
| ORDER BY | 237 | 48.9 | 73.0 | +24.1 | 69 | 12 | < 0.001 |
| LIMIT | 189 | 44.4 | 67.7 | +23.3 | 54 | 10 | < 0.001 |

## By Spider hardness

| Group | N | Base EX (%) | QLoRA EX (%) | Change (pp) | Fixed | Broken | McNemar p |
|---|--:|--:|--:|--:|--:|--:|--:|
| Easy | 248 | 72.6 | 88.7 | +16.1 | 47 | 7 | < 0.001 |
| Medium | 446 | 65.7 | 80.9 | +15.2 | 95 | 27 | < 0.001 |
| Hard | 174 | 42.5 | 66.1 | +23.6 | 56 | 15 | < 0.001 |
| Extra | 166 | 32.5 | 48.2 | +15.7 | 37 | 11 | < 0.001 |

## Failure categories: share of failed queries (%), RQ1 format

| Category | Base primary | Base any | QLoRA primary | QLoRA any |
|---|--:|--:|--:|--:|
| Syntax / execution | 11.5 | 11.5 | 0.4 | 0.4 |
| Schema hallucination | 2.5 | 2.5 | 8.9 | 8.9 |
| Nested / set op | 29.3 | 34.2 | 16.7 | 17.1 |
| Join | 27.3 | 52.4 | 29.5 | 39.9 |
| Aggregation / grouping | 11.5 | 30.5 | 14.0 | 23.3 |
| Schema linking | 13.2 | 35.3 | 15.9 | 39.9 |
| Condition | 3.9 | 6.7 | 11.6 | 14.3 |
| ORDER BY / LIMIT / DISTINCT | 0.7 | 23.8 | 0.4 | 12.0 |
| Unexplained | 0.0 | 0.0 | 2.7 | 2.7 |
