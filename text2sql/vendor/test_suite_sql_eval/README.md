# Vendored: test-suite-sql-eval

Official Spider evaluation code from https://github.com/taoyds/test-suite-sql-eval,
commit `e97acc546ecbee8fa27fa8dbf025ef61493a876c` (2022-08-02). Apache 2.0, see LICENSE.

Only the four files that `text2sql/evaluation.py` needs are copied. Changes from upstream:

- Imports between these files are relative (`from .process_sql import ...`), so they
  work as a package and don't clash with the PyPI `parse` package.
- `process_sql.py` calls NLTK's `word_tokenize` with `preserve_line=True`, so NLTK's
  punkt data doesn't need downloading. On every gold query in Spider train and dev
  (9,693 strings) the tokens are identical to upstream.
- Regex patterns in `exec_eval.py` and `parse.py` are raw strings, which removes
  Python 3.12 SyntaxWarnings. Behavior is unchanged.

Don't edit these files for other reasons. Put changes in `text2sql/evaluation.py`.
