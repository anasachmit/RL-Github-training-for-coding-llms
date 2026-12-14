# holes.py explained

> Status: covers steps **A1** (types, `split_lines`, `split`), **A2** (AST helpers and the
> `function_body` strategy), **A3** (`check_invariants`) and **A4** (`decode_source`, `parse`,
> `check_source`, golden fixtures, stdlib corpus test). **A5** in progress: `function_body_no_doc`
> done; `block`, `tail`, `statement_span` next. The end-to-end worked example and the quiz are
> added as the next steps are built.

## 1. Overview

`holes.py` decides **where the gaps go** in a Python file and cuts the file around them. It is
the only place that knows what a "hole" is. It is pure: it never reads files or runs anything,
so it can be checked on thousands of files without risk. For scale: on the Python 3.12 standard
library (1,798 parseable files), `function_body` finds 50,114 holes and skips 1,117 functions
(725 trivial bodies, 243 one-liners, 149 abstract methods). `function_body_no_doc` finds the same
50,114 (the only function it accepts and `function_body` skips, `"Doc."; code` on one line, never
occurs there). `check_invariants` finds 0 violations in all of them (the corpus test,
`pytest -m corpus`, about 3 minutes per strategy on 16 cores).

**How it is tested** (`tests/test_holes.py`):

- unit tests per function (the "Tests:" line of each function below);
- **golden tests**: `tests/fixtures/*.py` are 13 small tricky files (CRLF, tabs, form feed, no
  final newline, comments, decorators, one-liners, semicolons, nesting, async, skipped
  functions). Their expected holes are written by hand in `GOLDEN`, for every registered
  strategy: a new strategy fails `test_golden_holes` until its expected holes are written. Every
  hole must also pass `check_source` (`test_golden_holes_pass_invariants`);
- **corpus test** (`-m corpus`, excluded from the normal run): every strategy on every `.py`
  file of the standard library, zero violations allowed.

`.gitattributes` marks `tests/fixtures/**` as `-text`, so git (`core.autocrlf=true` on Windows)
never converts their line endings, and `test_fixtures_keep_their_special_bytes` fails if anything
rewrites them anyway.

**Inputs:** a source file as one `str`, exactly as stored on disk (`\r\n`, tabs, form feeds and
all).
**Outputs:** `Hole` objects (where the gap is) and `(prefix, target, suffix)` strings (the
cut text). `extract.py` (Part B) writes them to `data/debug/<id>_holes.jsonl` and
`data/tasks.jsonl`.

```
   source: str (one .py file)
        |
        v
  strategy(source) ---------> list[Hole]          (A2+: e.g. "function_body")
        |                         |
        |      +------------------+
        |      |
        |      +--> check_invariants(source, hole) --> [] or ["boundary: ...", ...]   (A3)
        v      v
     split(source, hole) ----> (prefix, target, suffix)
                                  |        |        |
                      model sees -+        |        +- model sees
                                           +- model must write this (and tests check it)
```

Invariant everything relies on: `prefix + target + suffix == source`, byte for byte.

## 2. Function by function

### `_LINE` (module constant)

**Purpose:** the regular expression that defines what a line is.

```python
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+\Z")
```

- First alternative: any run of characters that are not `\r`/`\n`, then one line break.
  `\r\n` is tried before `\r`, so a Windows line ending counts as one ending, not two.
- Second alternative: a last line that does not end with a line break (`\Z` = end of text).

**Why:** see `split_lines` below.

### `Hole` (frozen dataclass)

**Purpose:** describe one gap: which lines, how they are indented, who produced it and inside
which function.

**Signature:** `Hole(start: int, end: int, indent: str, kind: str, qualname: str)`

| field | type | meaning |
|---|---|---|
| `start` | `int` | first line of the hole, 1-based (same numbering as `ast` `lineno`) |
| `end` | `int` | last line of the hole, 1-based, **inclusive** (same as `ast` `end_lineno`) |
| `indent` | `str` | leading whitespace of the first hole line, e.g. `"    "` |
| `kind` | `str` | name of the strategy that made it, e.g. `"function_body"` |
| `qualname` | `str` | enclosing definition, e.g. `"Stack.push"` or `"mean"` |

**Example:**

```python
>>> Hole(3, 5, "    ", "function_body", "mean")
Hole(start=3, end=5, indent='    ', kind='function_body', qualname='mean')
>>> Hole(0, 1, "", "k", "q")
ValueError: start must be >= 1 (lines are 1-based), got 0
```

**Logic (`__post_init__`, runs right after the dataclass sets the fields):**

1. `if self.start < 1: raise ValueError(...)`: lines are 1-based, there is no line 0.
2. `if self.end < self.start: raise ValueError(...)`: a hole has at least one line.
   `start == end` is allowed (a one-line hole).
3. `if self.indent.strip(" \t\f"): raise ValueError(...)`: removing all indentation characters
   must leave nothing. Otherwise the indent contains code or a line break, and the stub
   `indent + "pass\n"` would not be valid Python.

**Why designed this way:**

- **1-based, inclusive lines** are exactly what `ast` gives (`node.lineno`, `node.end_lineno`),
  so a strategy can copy them without `+1`/`-1` conversions, which is where off-by-one bugs come
  from. The `-1` happens in one place only, inside `split`.
- **A dataclass instead of a dict:** a typo like `hole["strat"]` fails silently with a dict but
  fails immediately with an attribute (`hole.strat` -> `AttributeError`). `to_dict()` still gives
  a dict for JSON.
- **`frozen=True`:** once a hole has passed `check_invariants` (A3), nothing can modify it.
  Frozen also makes holes hashable, so they can go in sets (the determinism check compares them).
- **`order=True`:** `sorted(holes)` sorts by `start`, then `end`, i.e. file order, which keeps
  outputs deterministic.
- **Validate in `__post_init__`:** a bad hole fails where it is created, with a clear message,
  instead of producing an empty target three steps later.
- **Alternative rejected:** storing character offsets instead of lines. Offsets are precise but
  `ast` reports lines, the length filter (3-40 lines) is in lines, and a hole made of whole lines
  is always cut at a line boundary, so the indentation of the stub is easy to get right.
- **Assumption to confirm:** `kind` holds the strategy name. Tell me if you meant the node type
  (function / method / async function) instead.

**Edge cases:** `indent=""` (module-level hole) and tabs or form feeds in `indent` are accepted.

**Tests:** `test_hole_valid`, `test_hole_invalid` (4 cases), `test_hole_single_line_and_tab_indent_allowed`,
`test_hole_is_frozen_and_sortable`.

### `Hole.to_dict`

**Purpose:** turn a hole into a plain dict for `json.dumps`.

**Signature:** `to_dict(self) -> dict`

**Example:**

```python
>>> Hole(3, 5, "    ", "function_body", "mean").to_dict()
{'start': 3, 'end': 5, 'indent': '    ', 'kind': 'function_body', 'qualname': 'mean'}
```

**Logic:** `return asdict(self)`: the standard library builds the dict from the fields, so it
can never forget a field that is added later.

**Tests:** `test_hole_valid`.

### `Skip` (frozen dataclass)

**Purpose:** record a function a strategy looked at but did not turn into a hole, and why.

**Signature:** `Skip(qualname: str, line: int, reason: str)`

| field | type | meaning |
|---|---|---|
| `qualname` | `str` | dotted name of the function, e.g. `"Base.run"` |
| `line` | `int` | line of its `def` keyword (for a decorated function, NOT the decorator line) |
| `reason` | `str` | one of `"abstractmethod"`, `"one-liner"`, `"trivial body"`, `"statement on the docstring line"` |

**Example:** `Skip(qualname='todo', line=4, reason='trivial body')` (see `scan_function_bodies`).

**Why:** without it, a function that "should" have a hole but doesn't is a mystery. With it,
`extract.py` can write every skip to `data/debug/` and the tests can check the reason, not just
the absence of a hole. Building tasks never needs it, which is why `function_body` (the
strategy) drops it and only `scan_function_bodies` returns it.

**Tests:** `test_function_body_skips_with_reasons`.

### `Strategy` (type alias) and `STRATEGIES` (registry)

```python
Strategy = Callable[[str], list[Hole]]
STRATEGIES: dict[str, Strategy] = {}
```

- `Strategy` documents the shape every strategy must have: take the source text, return holes.
  It has no effect at run time; it helps the reader and type checkers.
- `STRATEGIES` maps a name (`"function_body"`) to its function. It is empty until A2. The tests
  will be parametrized over it, so registering a strategy is enough to get it tested on the whole
  standard library.

### `split_lines`

**Purpose:** split a source into lines the same way Python's parser does, keeping each line's
own line break.

**Signature:** `split_lines(source: str) -> list[str]`

- `source`: the full text of a file.
- returns: the lines. Each ends with `"\n"`, `"\r\n"` or `"\r"`, except possibly the last one.
  `[]` for `""`. Line *n* of the file (1-based) is `split_lines(source)[n - 1]`.

**Example:**

```python
>>> split_lines("a = 1\r\nb = 2\x0c\nc = 3")
['a = 1\r\n', 'b = 2\x0c\n', 'c = 3']
```

The `\x0c` (form feed) stays inside line 2, and the last line has no line break.

**Logic:**

1. `return _LINE.findall(source)`: return every match of `_LINE`, in order.
   At any position, either a line break is coming (alternative 1 matches), or the rest of the
   text has none (alternative 2 matches it if it is not empty). So matches never leave a gap,
   and `"".join(result) == source`.

**Why designed this way:**

- **Not `str.splitlines()`:** it also breaks on `\f`, `\v`, `\x1c`, `\x1d`, `\x1e`, `\x85`,
  `\u2028`, `\u2029`. Python's parser does not, so after such a character every line number would be
  off by one compared with `ast`, and the hole would cut the wrong lines. This was checked
  before writing the code: with `"a = 1  # x\x0cb = 2\nc = 3\n"`, `ast` puts `c` on line 2 while
  `splitlines()` sees 3 lines. Form feeds really do appear in old files, including in the
  standard library.
- **Not `source.split("\n")`:** it loses the line breaks (so `\r\n` vs `\n` can't be
  restored) and treats `\r\n` as `\r` + break.
- **Keep the line breaks attached:** joining lines gives back the exact file, which makes the
  byte-for-byte invariant trivially true.

**Edge cases:** empty source -> `[]`; no final line break -> the last element has none;
mixed `\n`/`\r\n`/`\r` in one file -> each line keeps its own.

**Tests:** `test_split_lines_cases` (9 cases), `test_split_lines_ignores_non_python_line_breaks`
(8 characters), `test_split_lines_matches_ast_line_numbers` (compares with `ast` directly),
`test_split_lines_round_trip` (Hypothesis: random texts, join gives the source back).

### `split`

**Purpose:** cut a source into `(prefix, target, suffix)` around one hole.

**Signature:** `split(source: str, hole: Hole) -> tuple[str, str, str]`

- `source`: full text of the file.
- `hole`: the gap; `hole.end` must not be past the last line.
- returns: `prefix` = lines `1 .. start-1`, `target` = lines `start .. end`,
  `suffix` = lines `end+1 .. last`. `prefix` or `suffix` may be `""`.
- raises: `ValueError` if `hole.end` is past the last line.

**Example** (the `mean` function of the toy repo, hole = lines 3-5):

```python
>>> src = ('def mean(xs):\n'
...        '    """Return the arithmetic mean of a non-empty list."""\n'
...        '    if not xs:\n'
...        '        raise ValueError("empty list")\n'
...        '    return sum(xs) / len(xs)\n')
>>> split(src, Hole(3, 5, "    ", "function_body", "mean"))
('def mean(xs):\n    """Return the arithmetic mean of a non-empty list."""\n',
 '    if not xs:\n        raise ValueError("empty list")\n    return sum(xs) / len(xs)\n',
 '')
>>> split(src, Hole(4, 9, "", "k", "q"))
ValueError: hole ends at line 9 but the source has 5 lines
```

The docstring ends up in the prefix: the model gets it as the specification.

**Logic:**

1. `lines = split_lines(source)`.
2. `if hole.end > len(lines): raise ValueError(...)`: Python slicing never fails, it would
   silently return a shorter target, so check explicitly.
3. Convert 1-based inclusive lines to a 0-based slice: line *n* is `lines[n - 1]`, so lines
   `start..end` are `lines[hole.start - 1 : hole.end]` (a slice excludes its end index,
   which compensates for the `- 1`).
4. `prefix = "".join(lines[: hole.start - 1])`, `suffix = "".join(lines[hole.end :])`.

**Why designed this way:**

- **Return three strings, not a modified file:** the same split serves three uses: the prompt
  (prefix + suffix), the reward (target vs model output) and the lazy `pass` stub check
  (prefix + stub + suffix). Doing the cutting in one place means they can't disagree.
- **No check that `start` is valid:** `Hole` already guarantees `start >= 1` and
  `end >= start`, so only "past the end" is left to check here.

**Edge cases:** hole on line 1 -> `prefix == ""`; hole ending on the last line -> `suffix == ""`;
last line without a line break -> `target` has no final line break; CRLF and tabs are kept.

**Tests:** `test_split_function_body`, `test_split_keeps_crlf_and_tabs`,
`test_split_first_line_and_whole_file`, `test_split_last_line_without_line_break`,
`test_split_hole_past_end_raises`, `test_split_round_trip` (Hypothesis: random text and random
valid hole, checks `prefix + target + suffix == source` and the line counts).

### Decoding and parsing

#### `decode_source`

**Purpose:** turn the bytes of a `.py` file into text exactly as Python reads it, line endings
kept, and say which encoding to use to write it back.

**Signature:** `decode_source(data: bytes) -> tuple[str, str]`

- `data`: raw file content (the caller does `path.read_bytes()`; the function stays pure).
- returns `(text, encoding)`; `text.encode(encoding) == data` always holds.
- raises `SyntaxError` (unknown codec in the cookie, BOM contradicting it, or invalid UTF-8 on
  the first two lines without a cookie) or `UnicodeDecodeError` (invalid bytes further down).

**Example:**

```python
>>> decode_source(b'\xef\xbb\xbfx = 1\r\n')        # BOM + CRLF
('x = 1\r\n', 'utf-8-sig')                           # BOM removed, \r\n kept
>>> decode_source(b"# -*- coding: latin-1 -*-\nname = '\xe9'\n")
("# -*- coding: latin-1 -*-\nname = '\xe9'\n", 'iso-8859-1')
```

(`'\xe9'` is the character e-acute; `latin-1` is normalised to its official name `iso-8859-1`.)

**Logic:**

1. `encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)`: the standard library's
   own implementation of PEP 263 (it reads at most two lines: a coding cookie may only be on
   line 1 or 2).
2. `return data.decode(encoding), encoding`: `bytes.decode` never touches line endings.

**Why:**

- **Not `open(path).read()`:** text mode translates `\r\n` to `\n` (so the CRLF fixture would
  be tested as LF, and B4 would write the file back with different bytes), and it uses the
  platform's default encoding instead of the file's declared one.
- **Not `tokenize.open(path)`:** it detects the encoding correctly but also opens in text mode
  with newline translation.
- **Returning the encoding:** `verify` (B4) must write the stubbed file and then restore the
  original byte for byte. With `utf-8-sig`, encoding re-adds the BOM that decoding removed.

**Edge cases:** a BOM (`utf-8-sig`), a latin-1 cookie (one stdlib file needs it: the corpus
went from 1,797 to 1,798 files when this replaced plain UTF-8 decoding), invalid bytes (raise).

**Tests:** `test_decode_source` (3 cases, each also checks the exact round trip),
`test_decode_source_errors`; used by the golden and corpus tests to read files.

#### `parse`

**Purpose:** `ast.parse` without `SyntaxWarning` noise.

**Signature:** `parse(source: str) -> ast.Module`; raises `SyntaxError` (or `ValueError` for
null bytes on Python 3.11) like `ast.parse`.

**Example:** `parse('pattern = "\\d+"\n')` returns the tree silently, where `ast.parse` prints
`SyntaxWarning: invalid escape sequence '\d'` (Python 3.12+).

**Logic:** `ast.parse` inside `warnings.catch_warnings()` with
`warnings.simplefilter("ignore", SyntaxWarning)`; the filter is restored on exit.

**Why:** old code has many non-raw strings like `"\d"`. They are valid, but each parse prints a
warning, and checking holes parses the same file once per hole: the first stdlib run printed
hundreds of identical lines. Only `SyntaxWarning` is silenced, and only during parsing. All
parsing in `holes.py` goes through this function.

**Tests:** `test_parse_silences_syntax_warnings` (also shows that plain `ast.parse` does warn).

### AST helpers

Small functions that answer one question about one `ast` node. They are public (no leading
underscore) because the next strategies (`block`, `tail`, `statement_span`) need the same answers.
A quick reminder of the `ast` attributes they use: every statement node has `lineno` /
`end_lineno` (1-based lines) and `col_offset` (column where it starts, counted in UTF-8 bytes);
`FunctionDef`, `AsyncFunctionDef` and `ClassDef` also have `body` (list of statements) and
`decorator_list`.

#### `leading_whitespace`

**Purpose:** return the indentation at the start of a line.

**Signature:** `leading_whitespace(line: str) -> str`: the leading spaces, tabs and form feeds,
`""` if the line starts with code.

**Example:**

```python
>>> leading_whitespace("\t\tx = 1\n")
'\t\t'
>>> leading_whitespace("x = 1")
''
```

**Logic:** `return _LEADING_WS.match(line).group()`, where `_LEADING_WS` is the regex
`[ \t\f]*`. `match` anchors at the start of the string; the pattern can match zero characters,
so it never returns `None`.

**Why:** the hole's `indent` must be the exact characters used in the file (tabs stay tabs), so
that `indent + "pass\n"` lines up with the code around it. `line[:len(line) - len(line.lstrip())]`
would also work but `lstrip()` with no argument strips every Unicode space, which is more than
Python accepts as indentation.

**Tests:** used by every `function_body` test (the expected `indent` values), notably
`test_function_body_crlf_and_tabs` (`"\t\t"`).

#### `is_docstring`

**Purpose:** tell whether a statement is a docstring (a bare string literal statement).

**Signature:** `is_docstring(stmt: ast.stmt) -> bool`

**Example:**

```python
>>> is_docstring(ast.parse('"""Doc."""').body[0])
True
>>> is_docstring(ast.parse('f"Doc {x}"').body[0])     # f-string: not a docstring for Python
False
>>> is_docstring(ast.parse('x = "s"').body[0])         # assignment, not a bare string
False
```

**Logic:** three `isinstance` checks: the statement is an `ast.Expr` (an expression used as a
statement), its value is an `ast.Constant`, and that constant is a `str`.

**Why:** this is the exact rule `ast.get_docstring` applies. We don't call `get_docstring`
because it returns the cleaned-up text, and we need the node (to know where the docstring ends).

**Tests:** `test_function_body_minicalc` (docstring kept in the prefix),
`test_function_body_skips_with_reasons` (`d`: docstring-only body).

#### `first_line`

**Purpose:** return the first line a statement occupies, decorators included.

**Signature:** `first_line(stmt: ast.stmt) -> int`

**Example:**

```python
>>> g = ast.parse("@dec\ndef g():\n    pass\n").body[0]
>>> g.lineno, first_line(g)
(2, 1)
```

**Logic:** `min([stmt.lineno] + [d.lineno for d in decorators])`, with
`decorators = getattr(stmt, "decorator_list", [])` because only defs and classes have one.

**Why:** checked before writing it: for a decorated `def`, `ast` gives the line of the `def`
keyword as `lineno`, not the decorator's. If a function body starts with a decorated inner
function, a hole starting at `lineno` would leave `@wraps(...)` in the prefix, and
`prefix + "pass"` would be a decorator applied to `pass`: a syntax error.

**Tests:** `test_function_body_starts_at_decorator_of_first_statement`.

#### `starts_its_line`

**Purpose:** tell whether a statement begins its line, with only indentation before it.

**Signature:** `starts_its_line(stmt: ast.stmt, lines: list[str]) -> bool`, where `lines` is
`split_lines(source)` of the source the node came from.

**Example:**

```python
>>> src = "def f(): return 1\n"
>>> starts_its_line(ast.parse(src).body[0].body[0], split_lines(src))
False
>>> src = "def f():\n    return 1\n"
>>> starts_its_line(ast.parse(src).body[0].body[0], split_lines(src))
True
```

**Logic:**

1. If the statement has decorators, return `True`: Python only allows a decorator at the start of
   a line (`x = 1; @dec` is a syntax error).
2. Otherwise take its line, `lines[stmt.lineno - 1]`, and compare
   `stmt.col_offset == len(leading_whitespace(line))`.

**Why:** holes are whole lines. If code sits before the statement on its line (the `def f():`
of a one-liner, or `"Doc.";` before `x = 1`), the hole can't contain the statement without also
containing that code. Comparing `col_offset` (bytes) with a length in characters looks wrong, but
it is safe: indentation is ASCII (1 byte per character), so they are equal exactly when only
indentation precedes the statement. If code precedes it, `col_offset` is larger, whatever that
code's encoding. Checked on Python 3.12 with a tab, a form feed and a non-ASCII string before
the statement.

**Tests:** `test_function_body_skips_with_reasons` (`one`, `doc_one`, `semi`).

#### `is_trivial`

**Purpose:** tell whether a statement is a placeholder rather than real code.

**Signature:** `is_trivial(stmt: ast.stmt) -> bool`

**Example:**

```python
>>> [is_trivial(ast.parse(s).body[0]) for s in
...  ["pass", "...", "'a string'", 'raise NotImplementedError("x")', "raise ValueError", "return None"]]
[True, True, True, True, False, False]
```

**Logic:**

1. `ast.Pass` -> trivial.
2. An expression statement whose constant is `Ellipsis` (`...`) or a `str` (a bare string: a
   docstring, or a second string after it, which does nothing) -> trivial.
3. A `raise` whose exception is the name `NotImplementedError`, called or not
   (`stmt.exc.func if isinstance(stmt.exc, ast.Call) else stmt.exc`) -> trivial.
4. Anything else -> not trivial.

**Why:** a body made only of placeholders has nothing to learn, and `pass` is precisely the
lazy answer the `verify` step uses to detect useless tests. `raise ValueError` is not trivial: it
is real behaviour that tests can check.

**One definition for everyone:** both `_function_skip_reason` (the strategy) and invariant (5)
of `check_invariants` use this function. They first had slightly different rules (the strategy
ignored a second bare string, the invariant didn't), and the stdlib check found two functions
where they disagreed: a docstring followed by a second docstring and no code
(`test/test_tools/i18n_data/docstrings.py:test4` and one in `test_doctest.py`). The strategy
produced a hole that the invariant then rejected. Keeping one function makes that impossible.

**Tests:** `test_function_body_skips_with_reasons` (`p`, `e`, `n`, `n2`, `d2`),
`test_function_body_placeholder_followed_by_real_code_is_kept`, `test_invariant_trivial`.

#### `is_abstractmethod`

**Purpose:** tell whether a decorator is `@abstractmethod` or `@abc.abstractmethod`.

**Signature:** `is_abstractmethod(decorator: ast.expr) -> bool`

**Example:** `@abstractmethod` -> `True`, `@abc.abstractmethod` -> `True`, `@property` -> `False`.

**Logic:** an `ast.Name` with id `"abstractmethod"`, or an `ast.Attribute` (`x.y`) with attr
`"abstractmethod"`.

**Why:** an abstract method's body is a placeholder by design (subclasses provide the real
code), so tests never exercise it. It is recognised by name only: we can't know what an import
alias points to without running the code, and the two spellings cover normal usage.

**Tests:** `test_function_body_skips_with_reasons` (`Base.run`, `Base.stop`).

#### `iter_functions`

**Purpose:** yield the functions defined directly in a body, and the methods of its classes.

**Signature:** `iter_functions(body: list[ast.stmt], prefix: str = "") -> Iterator[tuple[node, str]]`

- `body`: a module's body (`tree.body`) or a class's body.
- `prefix`: qualname of the enclosing classes plus a dot, `""` at the top level.
- yields `(node, qualname)` in file order.

**Example:**

```python
>>> src = ("class Square:\n    def area(self):\n        return 1\n"
...        "    class Builder:\n        def build(self):\n            return 2\n"
...        "def outer():\n    def helper():\n        return 1\n    return helper()\n")
>>> [(n.lineno, q) for n, q in iter_functions(ast.parse(src).body)]
[(2, 'Square.area'), (5, 'Square.Builder.build'), (7, 'outer')]
```

`helper` is not yielded.

**Logic:** for each statement of `body`: a `FunctionDef`/`AsyncFunctionDef` is yielded with
`prefix + node.name`; a `ClassDef` is recursed into with `prefix + node.name + "."`; anything
else is ignored. It never looks inside a function.

**Why:**

- **Recursion into classes only:** a nested function is part of its parent's body, so it is
  already inside the parent's hole. A separate hole for it would make two overlapping tasks, and
  its code often depends on its parent's local variables.
- **Only direct children:** a function defined inside a module-level `if`/`try` (for example
  `try: import x` / `except ImportError: def fallback(): ...`) is not visited. That keeps the rule
  simple and matches the spec ("module-level functions and class methods"). Easy to extend later
  if the corpus shows many such functions.
- **A generator** because the caller processes one function at a time and may stop early.

**Tests:** `test_function_body_qualnames`.

### Strategies `function_body` and `function_body_no_doc`

The two strategies find the same functions and differ only in where the hole starts:

```
def mean(xs):                                          <- prefix for both
    """Return the arithmetic mean of a non-empty list."""   <- prefix (function_body)
                                                            <- HOLE   (function_body_no_doc)
    if not xs:                                         <- HOLE for both
        raise ValueError("empty list")
    return sum(xs) / len(xs)
```

So they share one implementation, `scan_function_bodies(source, include_docstring)`.

#### `_hole_body`

**Purpose:** return the statements of a function that go into its hole.

**Signature:** `_hole_body(node, include_docstring: bool) -> list[ast.stmt]`

**Example:** for `def mean(xs):\n    """Mean."""\n    return sum(xs) / len(xs)\n` (the `src` of
the `scan_function_bodies` example below), the statement types returned are `['Return']` with
`include_docstring=False` and `['Expr', 'Return']` with `include_docstring=True` (a docstring is
an `Expr` statement).

**Logic:** the whole `node.body` if `include_docstring` or if the first statement is not a
docstring; otherwise `node.body[1:]`.

**Why:** the one place where the two strategies differ, so that the skip rules and the hole
start can't drift apart between them.

#### `_function_skip_reason`

**Purpose:** decide whether a function is unfit for a `function_body(_no_doc)` hole.

**Signature:** `_function_skip_reason(node, lines: list[str], include_docstring: bool = False) -> str | None`:
the reason, or `None` if the function is fine. Private (leading underscore): only
`scan_function_bodies` uses it.

**Logic (order matters, the first matching reason wins):**

1. any decorator is `abstractmethod` -> `"abstractmethod"`;
2. `not starts_its_line(node.body[0], lines)` -> `"one-liner"`: the first statement (docstring
   or code) is on the `def` line, so no line holds only the body;
3. `code` = the statements after the docstring; `all(is_trivial(s) for s in code)` ->
   `"trivial body"`. `all([])` is `True`, so a docstring-only body lands here too. Judged on the
   code in **both** strategies: a docstring plus `pass` has nothing to implement either way;
4. `body = _hole_body(node, include_docstring)`; `not starts_its_line(body[0], lines)` ->
   `"statement on the docstring line"` (`"Doc."; return 1`). Can only happen without
   `include_docstring`: with it, `body[0]` is `node.body[0]`, which step 2 already proved starts
   its line. That is why `semi_doc` in `semicolons.py` is skipped by `function_body` but gets a
   hole from `function_body_no_doc`;
5. otherwise `None`.

**Why this order:** step 2 must come before step 4 so that a one-liner gets the clearer reason.
Step 3 must come before step 4 because step 4 reads `body[0]`, which doesn't exist for a
docstring-only body.

**Tests:** `test_function_body_skips_with_reasons` (one case per reason),
`test_function_body_no_doc_skips_with_reasons`.

#### `scan_function_bodies`

**Purpose:** find the holes of a file for either strategy, and the skipped functions with reasons.

**Signature:**
`scan_function_bodies(source: str, include_docstring: bool = False) -> tuple[list[Hole], list[Skip]]`

- `source`: full text of a Python file.
- `include_docstring`: `False` -> holes of kind `"function_body"`, `True` -> `"function_body_no_doc"`.
- returns: holes in file order, and skips in file order.
- raises: `SyntaxError` if the source doesn't parse (on Python 3.11, null bytes give
  `ValueError` instead).

**Example:**

```python
>>> src = ('def mean(xs):\n    """Mean."""\n    return sum(xs) / len(xs)\n'
...        'def todo():\n    raise NotImplementedError\n')
>>> scan_function_bodies(src)
([Hole(start=3, end=3, indent='    ', kind='function_body', qualname='mean')],
 [Skip(qualname='todo', line=4, reason='trivial body')])
>>> scan_function_bodies(src, include_docstring=True)
([Hole(start=2, end=3, indent='    ', kind='function_body_no_doc', qualname='mean')],
 [Skip(qualname='todo', line=4, reason='trivial body')])
```

**Logic:**

1. `kind` from `include_docstring`; `tree = parse(source)`, `lines = split_lines(source)`.
2. For each `(node, qualname)` from `iter_functions(tree.body)`:
   - `reason = _function_skip_reason(node, lines, include_docstring)`; if there is one, record a
     `Skip` and continue;
   - `start = first_line(_hole_body(node, include_docstring)[0])`: first line of the first
     statement of the hole, decorators included;
   - `end = node.end_lineno`: the last line of the function is the last line of its body;
   - `indent = leading_whitespace(lines[start - 1])`;
   - append `Hole(start, end, indent, kind, qualname)`.
3. Return `sorted(holes), skips`.

**Why:**

- **`function_body`, docstring excluded:** it stays in the prefix and acts as the specification
  the model implements (spec A2).
- **`function_body_no_doc`, docstring included:** a harder task. The model sees only the
  signature (name, parameters, annotations, decorators) and must infer what the function does
  from its name and the surrounding code. Comparing the two (Part C) shows how much the docstring
  helps.
- **Comments before the first statement of the hole stay in the prefix**, because `start` is the
  line of a *statement*. With `function_body` that means comments after the docstring; with
  `function_body_no_doc`, only comments between the `def` line and the docstring. Comments after
  the last statement go to the suffix, because `end_lineno` is the end of the last statement.
- **Parse errors are not caught here:** the module stays pure and honest; the caller (`extract.py`)
  decides to skip the file and records why.
- **Returning skips as well:** see `Skip`.

**Edge cases:** CRLF and tabs (the `indent` is copied from the file); multi-line strings inside
the body (covered by `end_lineno`); async functions; nested classes; functions without a
docstring (both strategies give the same lines).

**Tests:** all `test_function_body_*` and `test_function_body_no_doc_*` tests, and
`test_golden_holes` on the 13 fixtures for each strategy.

#### `function_body`

**Purpose:** strategy `"function_body"`: one hole per function/method body, docstring excluded.

**Signature:** `function_body(source: str) -> list[Hole]`, raises `SyntaxError` like
`scan_function_bodies`.

**Example:** with `src` from the previous example,
`function_body(src) == [Hole(start=3, end=3, indent='    ', kind='function_body', qualname='mean')]`.

**Logic:** `return scan_function_bodies(source)[0]`, then
`STRATEGIES["function_body"] = function_body` registers it.

**Why a separate function:** every strategy must have the same signature `str -> list[Hole]`
so the tests and `extract.py` can call any strategy the same way.

**Tests:** `test_function_body_registered`, `test_function_body_minicalc`,
`test_function_body_qualnames`.

#### `function_body_no_doc`

**Purpose:** strategy `"function_body_no_doc"`: like `function_body`, but the docstring is in
the hole.

**Signature:** `function_body_no_doc(source: str) -> list[Hole]`, raises `SyntaxError` like
`scan_function_bodies`.

**Example:** with the same `src`,
`function_body_no_doc(src) == [Hole(start=2, end=3, indent='    ', kind='function_body_no_doc', qualname='mean')]`.
For the `minicalc` file, the prefix of `mean` is just `"def mean(xs):\n"`.

**Logic:** `return scan_function_bodies(source, include_docstring=True)[0]`, registered as
`STRATEGIES["function_body_no_doc"]`.

**Tests:** `test_function_body_no_doc_registered`, `test_function_body_no_doc_minicalc`,
`test_function_body_no_doc_comment_before_docstring_stays_in_prefix`,
`test_function_body_no_doc_without_docstring_matches_function_body`,
`test_function_body_no_doc_skips_with_reasons`, plus the golden tests (`GOLDEN["function_body_no_doc"]`)
and the corpus test.

### Invariants

A strategy *proposes* holes; `check_invariants` *proves* each one is safe before it becomes a
task. The strategy and the checker are written differently on purpose: the strategy reasons about
functions and docstrings, the checker only about text, parsing and statements. A bug in one is
unlikely to be repeated in the other, so the checker catches it (it already caught one, see
`is_trivial`).

#### `STUB` (module constant)

```python
STUB = "pass\n"
```

The text that replaces the hole for the lazy-answer check: `prefix + hole.indent + STUB + suffix`.
It ends with `"\n"` even in a `\r\n` file: Python accepts mixed line endings, and this text is
only parsed (in `verify`, B4, it will be written to disk temporarily and then restored).

#### `statement_blocks`

**Purpose:** list every block of statements in a tree.

**Signature:** `statement_blocks(tree: ast.AST) -> list[list[ast.stmt]]`

**Example:** for the `mean` source of the worked example,
`[len(b) for b in statement_blocks(ast.parse(src))] == [1, 3, 1]`: the module body (1 statement,
the `def`), the body of `mean` (docstring, `if`, `return`), and the body of the `if` (the `raise`).

**Logic:**

1. Visit every node with `ast.walk(tree)`.
2. For each field of the node (`ast.iter_fields`), keep the value if it is a non-empty list
   whose items are all `ast.stmt`.

**Why generic:** blocks live in many fields with different names: `body`, `orelse` (else of
`if`/`for`/`while`/`try`), `finalbody`, and the `body` of `ExceptHandler` and `match_case` nodes
(which are not statements themselves, but `ast.walk` visits them). Testing "a list of statements"
finds all of them without a list of node types to maintain, so syntax added in future Python
versions is covered too.

**Edge cases:** `Module.type_ignores` is a list but not of statements, so it is skipped. The
order is `ast.walk`'s breadth-first order, not file order; nothing depends on block order.

**Tests:** `test_statement_blocks_finds_every_kind_of_block` (if, else, for, try, except,
finally, match case, function, module).

#### `SourceInfo` (class)

**Purpose:** compute once per file what checking its holes needs, so that checking N holes does
not parse the file N times.

**Signature:** `SourceInfo(source: str)`

| attribute | type | meaning |
|---|---|---|
| `source` | `str` | the file text |
| `lines` | `list[str]` | `split_lines(source)` |
| `tree` | `ast.Module \| None` | `ast.parse(source)`, `None` if it does not parse |
| `parse_error` | `str \| None` | e.g. `"SyntaxError: invalid syntax (<unknown>, line 1)"` |
| `starts` | `dict[int, list[tuple[list[ast.stmt], int]]]` | line -> every `(block, index)` whose statement starts on that line |

**Example:**

```python
>>> info = SourceInfo("def f():\n    a = 1; b = 2\n    return a\n")
>>> {line: [(i, type(block[i]).__name__) for block, i in v] for line, v in info.starts.items()}
{1: [(0, 'FunctionDef')], 2: [(0, 'Assign'), (1, 'Assign')], 3: [(2, 'Return')]}
```

Line 2 holds two statements (`a = 1` and `b = 2`, indexes 0 and 1 of the body of `f`).

**Logic (`__init__`):**

1. `lines = split_lines(source)`.
2. `tree = ast.parse(source)`; on `SyntaxError` (or `ValueError`, null bytes on 3.11) keep
   `tree = None` and the message in `parse_error`. Not raising lets `check_invariants` report an
   unparsable file as a violation like any other.
3. For every block and every statement in it, add `(block, index)` to
   `starts[first_line(stmt)]`. `first_line` includes decorators, consistent with how strategies
   compute `hole.start`.

**Logic (`rerun(kind)`):** run `STRATEGIES[kind](source)` the first time, store the result as a
`frozenset` in `_reruns[kind]`, return the stored set afterwards.

**Why:**

- **The cost that matters:** checking a hole needs the parsed file (for checks 2, 4, 5) and a
  second run of the strategy (check 6), but those depend on the file, not on the hole. With
  `SourceInfo`, the only per-hole parse left is the stub's (check 3), which differs for every
  hole. On the stdlib, that makes the full check about 3 minutes on 16 cores instead of several
  times longer.
- **The `starts` index:** `statement_run` needs "which statements start on line L?" for one
  line per hole. Building the dict once costs one pass over the file; looking up is instant.
- **A `frozenset` for reruns:** `hole in set` is O(1); in a list it would be O(number of
  holes), i.e. O(n^2) for a file with many functions.
- **Not frozen like `Hole`:** it holds a cache that fills up lazily.

**Edge cases:** a source that doesn't parse gives `tree = None`, empty `starts`; `rerun`
raises `KeyError` for an unknown name and lets a crashing strategy's exception through
(`check_invariants` handles both).

**Tests:** `test_source_info_reruns_strategy_once_per_file` (counts strategy calls: 2, not 3),
`test_source_info_must_match_source`, `test_invariants_minicalc_holes_are_clean` (same
result with and without a shared `SourceInfo`).

#### `statement_run`

**Purpose:** find the statements a hole covers, if it covers whole statements of one block.

**Signature:** `statement_run(info: SourceInfo, hole: Hole) -> list[ast.stmt] | None`

- returns statements `i..j` of one block, or `None` if the hole doesn't start and end on
  statement boundaries.

**Example** (same `info` as above):

```python
>>> [type(s).__name__ for s in statement_run(info, Hole(2, 2, "    ", "function_body", "f"))]
['Assign', 'Assign']                  # both statements of line 2
>>> statement_run(SourceInfo(mean_src), Hole(4, 5, "    ", "function_body", "mean"))
None                                  # line 4 is inside the `if`, line 5 is outside it
```

**Logic:** for each `(block, i)` in `info.starts[hole.start]`:

1. If the previous statement of the block ends on or after `hole.start`
   (`block[i - 1].end_lineno >= hole.start`), skip: it shares the first line (`a = 1; b = 2`
   with `i` at `b`), so the hole would cut it.
2. If `not starts_its_line(block[i], lines)`, skip: code precedes it on the line
   (`if x: y = 1` with `i` at `y = 1`).
3. Walk `j` from `i` forward:
   - if `block[j].end_lineno > hole.end`, stop: statement `j` runs past the hole;
   - if `block[j].end_lineno == hole.end` and the next statement starts after `hole.end` (or
     there is none), return `block[i : j + 1]`.
4. If no candidate worked, return `None`.

**Why:** this is invariant (4) made precise. "Starts and ends on statement boundaries" means
the hole is exactly a sequence of sibling statements, nothing more, nothing less: no statement
half inside, no statement shared with a line outside, no leading comment line (the hole must start
on a statement), and all from the same block (a hole covering the end of an `if` body and the
next statement after the `if` is two half-blocks, and `pass` would replace them with one).

**Tests:** `test_statement_run_covers_whole_statements`, `test_statement_run_semicolons`,
`test_invariant_boundary_only` (starts on a comment; spans two blocks),
`test_invariant_boundary_cuts_a_statement`.

#### `check_invariants`

**Purpose:** check that a hole is safe to turn into a task; return the violations (`[]` = OK).

**Signature:**
`check_invariants(source: str, hole: Hole, info: SourceInfo | None = None) -> list[str]`

- `source`: the file text; `hole`: the hole to check (`hole.kind` must name a registered
  strategy); `info`: a `SourceInfo(source)` shared between the holes of one file, built if `None`.
- returns: violations as `"<code>: <details>"` strings, in check order.
- raises: `ValueError` if `info` was built from another source (a silent mismatch would check
  the wrong file).

**The checks** (codes in the order they are reported):

| code | spec | violated when |
|---|---|---|
| `range` | - | the hole ends past the last line (returned alone: there is no target to check) |
| `round_trip` | (1) | `prefix + target + suffix != source` |
| `parse` | (2) | the source does not parse (checks 4-6 are then skipped) |
| `stub_parse` | (3) | `prefix + hole.indent + "pass\n" + suffix` does not parse |
| `indent` | (3b) | `hole.indent` is not the actual leading whitespace of line `hole.start` |
| `boundary` | (4) | `statement_run` returns `None` |
| `trivial` | (5) | every statement of the run `is_trivial` |
| `determinism` | (6) | `info.rerun(hole.kind)` does not contain this hole, the strategy is unknown, or it raises |

**Example** (`mean` from the worked example; its real hole is lines 3-5 with indent `"    "`):

```python
>>> check_invariants(mean_src, Hole(3, 5, "    ", "function_body", "mean"))
[]
>>> check_invariants(mean_src, Hole(4, 5, "    ", "function_body", "mean"))
["stub_parse: IndentationError: expected an indented block after 'if' statement on line 3 (<unknown>, line 4)",
 "indent: hole.indent is '    ' but line 4 starts with '        '",
 'boundary: lines 4-5 are not whole statements of one block',
 "determinism: strategy 'function_body' does not produce this hole again"]
>>> check_invariants(mean_src, Hole(3, 5, "", "function_body", "mean"))
["indent: hole.indent is '' but line 3 starts with '    '",
 "determinism: strategy 'function_body' does not produce this hole again"]
```

The last example is why check (3b) exists, see below.

**Logic:** build `info` if needed (or verify it matches), `split` (a `ValueError` becomes
`range`), then the checks in the table's order. `parse` is read from `info.tree`, because when
(1) holds the joined text *is* the source, so parsing it again would give the same answer.

**Why each check:**

1. **round_trip:** the task stores `target` and rebuilds files from `prefix`/`suffix`; one
   lost or added character (a `\r`, a trailing newline) and the rebuilt file is not the original.
2. **parse:** a hole in a file Python can't read can't be tested.
3. **stub_parse:** `verify` (B4) replaces the hole with `pass` and expects the *tests* to fail.
   If the stubbed file doesn't even parse, every test fails at import, which proves nothing about
   whether the tests check this function.
3b. **indent (extra, not in the spec):** found while writing the tests. With `indent=""`, the
   stubbed `mean` file *parses*: `pass` at column 0 becomes a module-level statement after a
   docstring-only function. Check (3) passes, but the stub is a different program (and the model's
   answer would be inserted at the wrong level). Comparing with the real indentation costs one
   string comparison.
4. **boundary:** see `statement_run`. A model can be asked to write statements, not half of an
   expression.
5. **trivial:** a target made only of placeholders teaches nothing, and `pass` would trivially
   "solve" it.
6. **determinism:** the same repo at the same commit must give the same tasks on every run and
   every machine; otherwise task ids drift and a task could move between the train and test sets.
   It is checked per hole as "re-running the strategy gives this hole again"; the corpus test (A4)
   also compares two full runs.

**Why return a list instead of raising:** `extract.py` wants to *count* rejection reasons
(funnel stats in B5), and a test wants to assert exactly which checks fail. The code before the
colon is stable, so callers can group by it.

**Edge cases:** an unknown `hole.kind` is tested with `in STRATEGIES` before running it, not by
catching `KeyError`, because a buggy strategy could raise `KeyError` itself and be misreported as
"unknown".

**Tests:** `test_invariants_minicalc_holes_are_clean`, `test_invariants_clean_on_tricky_sources`
(5 sources), and one test per code: `test_invariant_range`, `test_invariant_round_trip` (simulates
a buggy `split` with `monkeypatch`), `test_invariant_parse`, `test_invariant_stub_parse_and_indent`,
`test_invariant_indent_alone`, `test_invariant_boundary_only`, `test_invariant_boundary_cuts_a_statement`,
`test_invariant_trivial`, `test_invariant_determinism_unknown_strategy`,
`test_invariant_determinism_flaky_strategy`, `test_invariant_determinism_crashing_strategy`.

#### `check_source`

**Purpose:** run one strategy on one source and check everything about its output.

**Signature:** `check_source(source: str, kind: str) -> tuple[list[Hole], list[str]] | None`

- returns `(holes, violations)`, each violation prefixed with its hole
  (`"L3-5 mean: boundary: ..."`); `None` if the source does not parse.
- raises `KeyError` for an unknown strategy name.

**Example:**

```python
>>> check_source(minicalc_src, "function_body")
([Hole(start=3, end=5, indent='    ', kind='function_body', qualname='mean'),
  Hole(start=8, end=10, indent='    ', kind='function_body', qualname='log_call')], [])
>>> check_source("def f(:\n", "function_body")
None
```

**Logic:**

1. `info = SourceInfo(source)`; if `info.tree is None`, return `None`.
2. `found = strategy(source)`; if a second run `!= found`, add
   `"determinism: two runs of the strategy return different lists"`.
3. For each hole, `check_invariants(source, hole, info)`, prefixing each violation with
   `L<start>-<end> <qualname>`.

**Why:**

- **Two full runs compared as lists:** `check_invariants` checks determinism per hole with a
  set ("this hole comes back"), which misses a strategy that returns the same holes in a
  different order. Order matters because it decides the order of tasks in the output files.
- **`None` for unparsable sources:** the corpus contains files that are deliberately invalid
  (tests of the parser itself, or syntax newer than the running Python). That isn't a
  strategy bug, so it is not a violation; the caller counts these files as skipped.
- **A top-level function of plain data:** `ProcessPoolExecutor` sends work to other processes
  by pickling the function *by name* and its arguments. A module-level function in `holes.py`
  with `str` arguments can be found and run there; a lambda or a method of a test class can't.
  That is what lets the corpus test use all 16 cores.

**Tests:** `test_check_source`, `test_check_source_detects_unstable_order` (a strategy that
returns the same holes in flipped order on every other call), the golden tests and the corpus
test.

## 3. Worked example (toy repo `minicalc`)

*To be written when Part B gives the coverage, `T_f` and exit codes. The holes and checks for
`minicalc/stats.py` are already fixed by the tests: `mean` -> lines 3-5, `log_call` -> lines
8-10, both with `check_invariants(...) == []`.*

## 4. Check your understanding

*To be written at the end of Part A.*
