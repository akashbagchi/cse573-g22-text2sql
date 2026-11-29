Runs: heuristic = `heuristic_2026-11-29_a`, bilstm = `bilstm_2026-11-29_a`, flant5 = `flant5_2026-11-29_full`, mistral7b = `mistral7b-base_2026-11-29_full`

# RQ1: failure categories × SQL structure

## Execution accuracy by gold SQL structure (%)

| Structure | Count | heuristic | bilstm | flant5 | mistral7b |
|---|--:|--:|--:|--:|--:|
| Simple | 157 | 59.2 | 4.5 | 59.2 | 64.3 |
| JOIN | 408 | 32.4 | 2.9 | 26.5 | 49.3 |
| Multiple JOINs | 88 | 22.7 | 2.3 | 8.0 | 33.0 |
| Aggregation | 551 | 48.1 | 10.0 | 53.4 | 54.3 |
| GROUP BY | 277 | 34.7 | 2.9 | 50.2 | 44.8 |
| HAVING | 79 | 22.8 | 1.3 | 49.4 | 39.2 |
| Nested Query | 83 | 27.7 | 7.2 | 33.7 | 39.8 |
| Set Operations | 80 | 17.5 | 0.0 | 30.0 | 27.5 |
| ORDER BY | 237 | 36.7 | 5.1 | 47.7 | 52.7 |
| LIMIT | 189 | 32.8 | 3.7 | 38.1 | 49.2 |
| **All** | 1034 | 46.7 | 7.2 | 50.4 | 55.3 |

## Failure categories: share of failed queries (%)

Primary = one category per failure (columns add up to 100). Any = the category appears at all (a failure can have several).

| Category | heuristic primary | heuristic any | bilstm primary | bilstm any | flant5 primary | flant5 any | mistral7b primary | mistral7b any |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Syntax / execution | 0.0 | 0.0 | 2.0 | 2.0 | 2.3 | 2.3 | 18.8 | 18.8 |
| Schema hallucination | 0.0 | 0.0 | 5.7 | 5.7 | 18.1 | 18.1 | 3.5 | 3.5 |
| Nested / set op | 21.2 | 21.2 | 12.4 | 12.8 | 7.6 | 9.4 | 27.3 | 36.6 |
| Join | 37.0 | 47.0 | 31.0 | 39.9 | 31.8 | 44.2 | 26.2 | 53.9 |
| Aggregation / grouping | 17.2 | 28.5 | 10.1 | 22.9 | 9.9 | 19.5 | 10.0 | 34.4 |
| Schema linking | 19.1 | 25.4 | 38.0 | 82.3 | 26.9 | 59.6 | 9.7 | 29.7 |
| Condition | 4.5 | 12.9 | 0.5 | 3.3 | 2.7 | 2.9 | 3.9 | 6.7 |
| ORDER BY / LIMIT / DISTINCT | 0.9 | 19.6 | 0.2 | 9.7 | 0.6 | 8.2 | 0.4 | 22.3 |
| Unexplained | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.2 |
| **Failed queries** | 551 |  | 960 |  | 513 |  | 462 |

## Why queries did not run (primary = syntax / execution)

| System | Kind | Count |
|---|---|--:|
| bilstm | syntax error | 16 |
| bilstm | incomplete input | 3 |
| flant5 | syntax error | 4 |
| flant5 | incomplete input | 3 |
| flant5 | parser stack overflow | 3 |
| flant5 | unrecognized token | 1 |
| flant5 | misuse of aggregate | 1 |
| mistral7b | ambiguous column name | 48 |
| mistral7b | syntax error | 14 |
| mistral7b | incomplete input | 11 |
| mistral7b | no such function | 7 |
| mistral7b | unrecognized token | 3 |
| mistral7b | misuse of aggregate | 1 |
| mistral7b | wrong number of arguments to function COUNT() | 1 |
| mistral7b | misuse of aggregate function COUNT() | 1 |
| mistral7b | misuse of aggregate function SUM() | 1 |

## heuristic: failure category × gold SQL structure

551 failed of 1034. Each cell is the share (%) of the failed queries with that gold structure that show the category (any; a failure can have several).

| Structure | Failed | Syntax / execution | Schema hallucination | Schema linking | Join | Nested / set op | Aggregation / grouping | Condition | ORDER BY / LIMIT / DISTINCT | Unexplained |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Simple | 64 | 0.0 | 0.0 | 51.6 | 20.3 | 0.0 | 4.7 | 48.4 | 9.4 | 0.0 |
| JOIN | 276 | 0.0 | 0.0 | 17.8 | 72.5 | 23.2 | 24.6 | 5.4 | 14.9 | 0.0 |
| Multiple JOINs | 68 | 0.0 | 0.0 | 10.3 | 79.4 | 52.9 | 10.3 | 1.5 | 14.7 | 0.0 |
| Aggregation | 286 | 0.0 | 0.0 | 19.6 | 51.4 | 15.7 | 45.5 | 7.3 | 10.1 | 0.0 |
| GROUP BY | 181 | 0.0 | 0.0 | 18.8 | 65.2 | 5.0 | 46.4 | 0.6 | 8.8 | 0.0 |
| HAVING | 61 | 0.0 | 0.0 | 23.0 | 54.1 | 11.5 | 68.9 | 0.0 | 0.0 | 0.0 |
| Nested Query | 60 | 0.0 | 0.0 | 6.7 | 28.3 | 88.3 | 36.7 | 0.0 | 20.0 | 0.0 |
| Set Operations | 66 | 0.0 | 0.0 | 1.5 | 65.2 | 100.0 | 3.0 | 0.0 | 0.0 | 0.0 |
| ORDER BY | 150 | 0.0 | 0.0 | 28.0 | 53.3 | 4.0 | 30.0 | 6.7 | 48.7 | 0.0 |
| LIMIT | 127 | 0.0 | 0.0 | 24.4 | 58.3 | 4.7 | 31.5 | 5.5 | 44.9 | 0.0 |

## bilstm: failure category × gold SQL structure

960 failed of 1034. Each cell is the share (%) of the failed queries with that gold structure that show the category (any; a failure can have several).

| Structure | Failed | Syntax / execution | Schema hallucination | Schema linking | Join | Nested / set op | Aggregation / grouping | Condition | ORDER BY / LIMIT / DISTINCT | Unexplained |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Simple | 150 | 0.0 | 7.3 | 84.0 | 48.0 | 12.0 | 4.7 | 8.0 | 3.3 | 0.0 |
| JOIN | 396 | 1.0 | 3.5 | 81.1 | 49.7 | 16.7 | 24.5 | 1.0 | 8.1 | 0.0 |
| Multiple JOINs | 86 | 4.7 | 5.8 | 70.9 | 84.9 | 27.9 | 17.4 | 0.0 | 5.8 | 0.0 |
| Aggregation | 496 | 3.0 | 4.0 | 84.7 | 32.7 | 10.9 | 32.1 | 2.6 | 6.2 | 0.0 |
| GROUP BY | 269 | 3.7 | 4.8 | 82.2 | 32.0 | 5.2 | 33.1 | 0.0 | 7.1 | 0.0 |
| HAVING | 78 | 10.3 | 3.8 | 79.5 | 28.2 | 12.8 | 38.5 | 0.0 | 0.0 | 0.0 |
| Nested Query | 77 | 0.0 | 0.0 | 89.6 | 37.7 | 40.3 | 39.0 | 2.6 | 9.1 | 0.0 |
| Set Operations | 80 | 6.2 | 6.2 | 76.2 | 61.2 | 40.0 | 8.8 | 0.0 | 1.2 | 0.0 |
| ORDER BY | 225 | 0.9 | 9.3 | 80.4 | 34.7 | 3.1 | 24.9 | 1.8 | 28.9 | 0.0 |
| LIMIT | 182 | 1.1 | 8.2 | 81.3 | 35.7 | 3.8 | 28.6 | 2.2 | 28.6 | 0.0 |

## flant5: failure category × gold SQL structure

513 failed of 1034. Each cell is the share (%) of the failed queries with that gold structure that show the category (any; a failure can have several).

| Structure | Failed | Syntax / execution | Schema hallucination | Schema linking | Join | Nested / set op | Aggregation / grouping | Condition | ORDER BY / LIMIT / DISTINCT | Unexplained |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Simple | 64 | 0.0 | 21.9 | 51.6 | 60.9 | 9.4 | 1.6 | 7.8 | 3.1 | 0.0 |
| JOIN | 300 | 3.0 | 14.3 | 71.0 | 38.0 | 10.3 | 17.0 | 1.0 | 4.7 | 0.0 |
| Multiple JOINs | 81 | 4.9 | 18.5 | 66.7 | 70.4 | 13.6 | 2.5 | 1.2 | 0.0 | 0.0 |
| Aggregation | 257 | 1.6 | 21.0 | 56.0 | 37.0 | 8.6 | 28.0 | 2.7 | 8.6 | 0.0 |
| GROUP BY | 138 | 1.4 | 15.9 | 61.6 | 36.2 | 5.8 | 29.7 | 0.7 | 8.0 | 0.0 |
| HAVING | 40 | 5.0 | 17.5 | 57.5 | 45.0 | 15.0 | 30.0 | 2.5 | 0.0 | 0.0 |
| Nested Query | 55 | 7.3 | 18.2 | 45.5 | 47.3 | 40.0 | 40.0 | 0.0 | 18.2 | 0.0 |
| Set Operations | 56 | 5.4 | 17.9 | 58.9 | 50.0 | 25.0 | 5.4 | 0.0 | 0.0 | 0.0 |
| ORDER BY | 124 | 1.6 | 15.3 | 60.5 | 38.7 | 4.0 | 35.5 | 0.8 | 18.5 | 0.0 |
| LIMIT | 117 | 1.7 | 15.4 | 62.4 | 39.3 | 4.3 | 35.9 | 0.0 | 17.1 | 0.0 |

## mistral7b: failure category × gold SQL structure

462 failed of 1034. Each cell is the share (%) of the failed queries with that gold structure that show the category (any; a failure can have several).

| Structure | Failed | Syntax / execution | Schema hallucination | Schema linking | Join | Nested / set op | Aggregation / grouping | Condition | ORDER BY / LIMIT / DISTINCT | Unexplained |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Simple | 56 | 5.4 | 1.8 | 28.6 | 46.4 | 21.4 | 1.8 | 17.9 | 5.4 | 0.0 |
| JOIN | 207 | 16.9 | 3.9 | 36.7 | 54.6 | 39.6 | 35.7 | 7.7 | 21.3 | 0.0 |
| Multiple JOINs | 59 | 20.3 | 6.8 | 35.6 | 62.7 | 52.5 | 27.1 | 18.6 | 15.3 | 0.0 |
| Aggregation | 252 | 23.4 | 2.8 | 28.6 | 50.8 | 29.4 | 41.3 | 4.0 | 21.0 | 0.4 |
| GROUP BY | 153 | 28.1 | 3.3 | 27.5 | 50.3 | 35.9 | 43.1 | 0.0 | 20.3 | 0.0 |
| HAVING | 48 | 22.9 | 2.1 | 27.1 | 45.8 | 50.0 | 54.2 | 0.0 | 8.3 | 0.0 |
| Nested Query | 50 | 16.0 | 6.0 | 30.0 | 64.0 | 46.0 | 48.0 | 6.0 | 26.0 | 0.0 |
| Set Operations | 58 | 27.6 | 6.9 | 27.6 | 58.6 | 86.2 | 31.0 | 0.0 | 10.3 | 0.0 |
| ORDER BY | 112 | 23.2 | 2.7 | 34.8 | 57.1 | 43.8 | 43.8 | 0.9 | 47.3 | 0.0 |
| LIMIT | 96 | 26.0 | 3.1 | 32.3 | 61.5 | 51.0 | 51.0 | 0.0 | 50.0 | 0.0 |
