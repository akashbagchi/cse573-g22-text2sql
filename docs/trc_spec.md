# TRC v1: grammar, gates and translation

TRC v1 is the intermediate language of the Text → TRC → SQL pipeline (slide 7). The
model writes TRC, gates G1–G3 check it, and a deterministic translator turns it into
SQLite SQL, which G4 then executes. Code: `text2sql/trc/`. Tests: `tests/test_trc.py`.

```python
from text2sql.spider import load_schemas
from text2sql.trc import compile_trc

result = compile_trc(model_output, load_schemas()[db_id])  # extracts the { ... } first
result.ok, result.sql          # True, "SELECT ..."   -> run it with sql_runner (G4)
result.gate, result.category   # on failure: "G1"/"G2"/"G3", "parse"/"schema"/"scope"/"nesting"
result.error_message()         # one string listing every error, for the repair retry
result.to_json()               # {trc, ok, gate, category, errors, sql}: store in `intermediate`
```

`compile_trc` never raises on bad input. It returns the first gate that failed and
every error that gate found, so one repair retry can fix several of them at once.
Schema errors list the valid relation or attribute names.

## 1. Syntax

```ebnf
query      = "{" [ "DISTINCT" ] target { "," target } "|" formula "}" ;
target     = var "." attr | var | var ".*" ;
formula    = conj { "OR" conj } ;
conj       = unary { "AND" unary } ;
unary      = "(" formula ")"
           | "EXISTS" var { "," var } "(" formula ")"
           | "EXISTS" var "IN" relation "(" formula ")"      (* = EXISTS v (relation(v) AND ...) *)
           | relation "(" var ")"                            (* membership: v ranges over relation *)
           | term op term
           | term "LIKE" string
           | term "BETWEEN" term "AND" term ;
term       = var "." attr | number | string ;
op         = "=" | "!=" | "<>" | "<" | "<=" | ">" | ">=" ;
```

- Keywords are case-insensitive. Each one also has a symbol: `∧ ∨ ∃ ∈ ≠ ≤ ≥`
  (and `¬ ∀`, which parse but are rejected by G3).
- Strings use `'single'` or `"double"` quotes. A doubled quote escapes it (`'O''Brien'`).
- Relation and attribute names are matched case-insensitively against the Spider
  schema and written out with the schema's spelling. Names that aren't identifiers
  go in backticks: `` a.`Home Town` ``.
- Variable names are any identifiers that aren't keywords. Each may be bound only once
  per query.

## 2. Meaning

- `{ s.name | singer(s) ∧ s.age > 20 }`: the `name` of every tuple `s` of `singer`
  with `age > 20`.
- **Binding rule.** A scope is the whole query or one `EXISTS` body. Its tuple
  variables are the ones bound by membership atoms (`singer(s)`) among its
  **top-level conjuncts**. The top-level scope's variables are the free variables:
  they become the FROM list and are the only ones that may be projected.
  `EXISTS c (...)` must bind `c` inside its body.
- **Joins** are written as equalities between variables (`sc.singer_id = s.singer_id`).
  Two variables with no link between them form a cross product.
- Results follow SQL bag semantics, as Spider's gold does. Write `DISTINCT` when the
  question asks for different/distinct values.
- Comparisons: `=`, `!=`, `<`, `<=`, `>`, `>=`, `LIKE` (SQL `%`/`_` patterns) and
  `BETWEEN` (inclusive).

## 3. Scope of v1 (gate G3)

| In scope | Out of scope (G3 `scope`) |
|---|---|
| tuple bindings, projection, `DISTINCT` | aggregation (`count`, `max`, ...), GROUP BY / HAVING |
| selection: comparisons, `LIKE`, `BETWEEN` | ORDER BY / LIMIT, set operations |
| `∧` / `∨`, parentheses | `¬` / `NOT` (so also `NOT EXISTS`, `NOT LIKE`), `∀` / `FORALL` |
| `∃`, nested at most 2 levels (G3 `nesting`) | `∃` nested 3 or more levels |
| joins via tuple-variable links | |

The parser accepts the out-of-scope constructs on purpose. A query that uses
`count(...)` or `NOT` is then reported as a G3 scope failure rather than a G1 parse
failure, so the per-gate numbers in the report mean what they say.

## 4. Gates

| Gate | Category | Fails when |
|---|---|---|
| G1 | `parse` | no `{ ... }` in the output, or it does not follow the grammar (message has the column) |
| G2 | `schema` | unknown relation or attribute; unbound variable; variable bound twice; variable used outside the `EXISTS` that binds it; membership atom inside `OR`; projected variable not at the top level; type clash (below) |
| G3 | `scope` / `nesting` | out-of-scope construct (table above) / `∃` deeper than 2 |
| G4 | (caller) | the translated SQL fails to run on the database (`sql_runner.run_query`) |

Type checks are lenient on purpose, because Spider's own data is loosely typed:

- A `number` attribute compared with a non-numeric string is an error. `'1970'` is fine.
- A `number` attribute compared with a `text` attribute is an error, unless the two
  are linked by a foreign key.
- `LIKE` needs a string pattern on its right-hand side.
- `time`, `boolean` and `others` columns compare with anything.

Gates run in order, and the first gate that fails is reported with all of its errors.
Counting rules for the evaluation (slide 9): a query that fails a gate scores 0 on EM
and EX and counts as invalid. Repair successes and the direct-SQL fallback are
reported separately.

## 5. Translation (deterministic)

1. Every bound variable gets an alias `T1, T2, …` in binding order (Spider's style).
2. The scope's variables form `FROM … JOIN …`. Each variable is joined to the first
   already-placed variable it links to, and every link between them goes into
   `ON … AND …`. A variable with no link becomes a plain `JOIN` (a cross join).
3. The remaining conjuncts go into `WHERE`, joined by `AND`. An `OR` keeps its
   parentheses when other conditions sit next to it.
4. `∃` (default `exists_mode="join"`): an `∃` that is a top-level conjunct is unnested.
   Its variables join the enclosing FROM, and its conditions the enclosing WHERE.
   This is how Spider's gold writes "students who have a pet": none of the 259
   in-scope dev gold queries uses a subquery. The official EX also strips `DISTINCT`
   before comparing, so a semi-join would lose the gold's duplicate rows and fail EX.
5. An `∃` under `OR`, or any `∃` with `exists_mode="subquery"`, becomes a subquery:
   `outer.b IN (SELECT v.a FROM …)` when the body has a link `v.a = outer.b`,
   otherwise `EXISTS (SELECT * FROM …)`.
6. The projection becomes `SELECT [DISTINCT] T1.a, …`. A whole tuple variable becomes
   `*` (or `Tn.*` over a join).

**Check against gold.** `scripts/draft_gold_trc.py` rewrites every in-scope dev gold
SQL query as TRC and compiles it back. For all 259 such queries (out of 1034), the
result passes G1–G3 and matches gold on both EX and EM (259/259). Its output,
`reports/trc_gold_draft/gold_trc_draft.jsonl`, is a draft for the hand-checked gold
TRC set (pass `--ids` with the subset ids).

## 6. Examples

All ten are in `text2sql/trc/spec_examples.json`. `tests/test_trc.py` checks that each
one matches its gold query on EX and EM.

**1. selection + DISTINCT** (`dev_0008`, concert_singer): *What are all distinct countries where singers above age 20 are from?*

```
{ DISTINCT s.country | singer(s) AND s.age > 20 }
```

```sql
SELECT DISTINCT T1.Country FROM singer AS T1 WHERE T1.Age > 20
```

**2. BETWEEN** (`dev_0014`, concert_singer): *Show location and name for all stadiums with a capacity between 5000 and 10000.*

```
{ s.location, s.name | stadium(s) AND s.capacity BETWEEN 5000 AND 10000 }
```

```sql
SELECT T1.Location, T1.Name FROM stadium AS T1 WHERE T1.Capacity BETWEEN 5000 AND 10000
```

**3. LIKE** (`dev_0039`, concert_singer): *what is the name and nation of the singer who have a song having 'Hey' in its name?*

```
{ s.name, s.country | singer(s) AND s.song_name LIKE '%Hey%' }
```

```sql
SELECT T1.Name, T1.Country FROM singer AS T1 WHERE T1.Song_Name LIKE '%Hey%'
```

**4. projection of two attributes** (`dev_0069`, pets_1): *Find the id and weight of all pets whose age is older than 1.*

```
{ p.petid, p.weight | pets(p) AND p.pet_age > 1 }
```

```sql
SELECT T1.PetID, T1.weight FROM Pets AS T1 WHERE T1.pet_age > 1
```

**5. three-way join through tuple-variable links** (`dev_0037`, concert_singer): *List all singer names in concerts in year 2014.*

```
{ s.name | singer_in_concert(sc) AND singer(s) AND concert(c) AND sc.singer_id = s.singer_id AND sc.concert_id = c.concert_id AND c.year = 2014 }
```

```sql
SELECT T2.Name FROM singer_in_concert AS T1 JOIN singer AS T2 ON T1.Singer_ID = T2.Singer_ID JOIN concert AS T3 ON T1.concert_ID = T3.concert_ID WHERE T3.Year = 2014
```

**6. join + OR** (`dev_0057`, pets_1): *Find the first name of students who have cat or dog pet.*

```
{ DISTINCT st.fname | student(st) AND has_pet(hp) AND pets(p) AND st.stuid = hp.stuid AND p.petid = hp.petid AND (p.pettype = 'cat' OR p.pettype = 'dog') }
```

```sql
SELECT DISTINCT T1.Fname FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T3.PetID = T2.PetID WHERE T3.PetType = 'cat' OR T3.PetType = 'dog'
```

**7. EXISTS (one level), becomes IN (SELECT ...)** (`dev_0075`, pets_1): *Find the first name and age of students who have a pet.*

```
{ DISTINCT st.fname, st.age | student(st) AND EXISTS hp (has_pet(hp) AND hp.stuid = st.stuid) }
```

```sql
SELECT DISTINCT T1.Fname, T1.Age FROM Student AS T1 JOIN Has_Pet AS T2 ON T2.StuID = T1.StuID
```

**8. four-way join** (`dev_0099`, car_1): *Find the name of the makers that produced some cars in the year of 1970?*

```
{ DISTINCT m.maker | car_makers(m) AND model_list(ml) AND car_names(cn) AND cars_data(cd) AND m.id = ml.maker AND ml.model = cn.model AND cn.makeid = cd.id AND cd.year = 1970 }
```

```sql
SELECT DISTINCT T1.Maker FROM car_makers AS T1 JOIN model_list AS T2 ON T1.Id = T2.Maker JOIN car_names AS T3 ON T2.Model = T3.Model JOIN cars_data AS T4 ON T3.MakeId = T4.Id WHERE T4.Year = 1970
```

**9. OR across joined relations** (`dev_0151`, car_1): *Which distinctive models are produced by maker with the full name General Motors or weighing more than 3500?*

```
{ DISTINCT ml.model | car_names(cn) AND model_list(ml) AND car_makers(mk) AND cars_data(cd) AND cn.model = ml.model AND ml.maker = mk.id AND cn.makeid = cd.id AND (mk.fullname = 'General Motors' OR cd.weight > 3500) }
```

```sql
SELECT DISTINCT T2.Model FROM car_names AS T1 JOIN model_list AS T2 ON T1.Model = T2.Model JOIN car_makers AS T3 ON T2.Maker = T3.Id JOIN cars_data AS T4 ON T1.MakeId = T4.Id WHERE T3.FullName = 'General Motors' OR T4.Weight > 3500
```

**10. two nested EXISTS levels (the v1 maximum), Unicode syntax** (`dev_0084`, pets_1): *What is the last name of the student who has a cat that is 3 years old?*

```
{ st.lname | student(st) ∧ ∃ hp (has_pet(hp) ∧ hp.stuid = st.stuid ∧ ∃ p (pets(p) ∧ p.petid = hp.petid ∧ p.pet_age = 3 ∧ p.pettype = 'cat')) }
```

```sql
SELECT T1.LName FROM Student AS T1 JOIN Has_Pet AS T2 ON T2.StuID = T1.StuID JOIN Pets AS T3 ON T3.PetID = T2.PetID WHERE T3.pet_age = 3 AND T3.PetType = 'cat'
```

## 7. Notes for prompts and the gold set

- Bind every relation the question needs with a membership atom, then link the
  variables with equalities along the foreign keys in the serialized schema.
- `∃` and free variables give the same SQL under the default `join` mode. Use `∃` for
  relations that are only tested for existence and never projected; it reads closer to
  the question.
- Use `DISTINCT` exactly when the question says "different" or "distinct" (or the gold has it).
- Values stay as they appear in the question or database: `c.year = 2014`, `p.pettype = 'cat'`.
