# mutants.py explained

> Status: **Q3 complete** (one step): mutants, quality, the command-line check, the worked example
> and the quiz. Pilot step 1: the full-suite runs (`k_full`, `Q_rel`) are off by default and
> become an audit option, `full_suite=True` / `--full-suite` (see "Why the full suite is off by
> default" below).

## 1. Overview

Probes (Q2) ask whether the tests accept answers that do no work at all. Mutants ask a finer
question: **which parts of the hidden code do the tests actually check?** A mutant is the
target with one small change inside the hole: `<` becomes `>=`, `+` becomes `-`, a constant
changes, a statement becomes `pass`. The tests **kill** a mutant when they fail on it. A
**survivor** is a change the tests cannot see: an answer that gets that part wrong still earns
the full reward, so RL does not teach it.

The mutation score of the covering tests on the hole, `Q_raw`, is a per-task measure of reward
quality that needs no model. Q4 stores it for every task, so tasks can be selected or weighted
by it.

**The operators** (only code inside the hole is mutated):

| operator | change |
|---|---|
| `arith_swap` | `+` <-> `-`, `*` <-> `/`, `//` -> `/`, `%` -> `*`, `**` -> `*`; the same for `+=`, `-=`, `*=`, ... |
| `compare_flip` | the negation: `==` <-> `!=`, `<` <-> `>=`, `>` <-> `<=`, `in` <-> `not in`, `is` <-> `is not` |
| `bool_swap` | `and` <-> `or` |
| `remove_not` | `not x` -> `x` |
| `constant` | `n` -> `n+1` (`0` <-> `1`), `True` <-> `False`, `""` -> `"x"`, any other string -> `""` (bytes alike) |
| `return_none` | `return <value>` -> `return None` |
| `delete_stmt` | one statement (with its block, if compound) -> `pass` |

**The record** `quality(task)`:

| key | meaning |
|---|---|
| `n` | mutants generated (at most `max_n`: 20 here, 10 in `exercises.py`) |
| `k_cov` | mutants killed by the task's covering tests `T_f` (the reward's tests) |
| `Q_raw` | `k_cov / n`: the share of the hole's mutations the reward notices |
| `survivors` | operator names of the mutants `T_f` did not kill, in mutant order |
| `error` | why a value could not be measured (the original code failing in the sandbox), else `None` |
| `k_full` | only with `full_suite=True`: mutants killed by the repo's whole stable suite (`data/tests/<id>.json`) |
| `Q_rel` | only with `full_suite=True`: `k_cov / k_full`, the same among the mutants the whole suite can kill (`None` if `k_full = 0`) |

**Why the full suite is off by default.** `T_f` is (B3) every stable test that executes at least
one line of the hole. A test that never executes the hole cannot detect a change inside it, so
the whole suite kills almost exactly the mutants `T_f` kills: `k_full ~ k_cov` by construction.
"Almost": coverage was measured once, on the original code, and misses effects such as state
shared between tests, or a generator that is called but never iterated (deleting its `yield`
changes what the call returns). Measured: `Q_rel = 1.0` on 27 of the 28 real tasks of Q3 and the
Q4 trial; the exception was 0.91. The full-suite runs were the most expensive part of `quality`
and brought almost no information. They stay available for audits.

**Reading `Q_raw` and `Q_rel` together (audit mode):** `Q_raw` is the reward's quality. A survivor can still be
harmless: an **equivalent mutant** has the same behaviour as the target (no test could ever kill
it). The whole stable suite gives a reference. A survivor it also misses is either equivalent or
untested everywhere in the repo; a survivor it kills shows a check that exists elsewhere but is
not in `T_f`. So a low `Q_rel` points at `T_f` (the coverage selection missed tests), while a low
`Q_raw` with `Q_rel = 1` points at the repo's tests themselves.

**Inputs:** a `Task`; its file in `work/repos/<id>/` (read only); `data/tests/<id>.json` (the
stable suite) and `data/repos.jsonl` (`test_runtime_s`, for the time limit).

**Data flow:**

```
 mutants(task):
   extract.load_parts --> prefix, target, suffix
   candidate_edits(file, start, end): walk the AST; for each node inside the hole, an Edit
       (character span + replacement text) per applicable operator
   apply each edit to the target --> body; drop duplicates and B4's `pass` stub
   group by operator, order each group by sha256(operator, body)
   round_robin: 1st of each operator, 2nd of each, ... keeping only bodies that compile --> max_n
 quality(task) = summarize(measure(task)):
   original target on T_f in the sandbox = 1?          (else error: no measurement)
   every mutant on T_f (score_many)                    --> killed_cov
   only with full_suite=True:
     survivors only: original on the full suite = 1?   (once per repo; else error: k_full unknown)
                     each survivor on the full suite   --> killed_full
   n, k_cov, Q_raw, survivors, error  (+ k_full = k_cov + survivors killed, Q_rel with full_suite)
```

## 2. Function by function

### Module constants

`OPERATORS` (fixed order, used by the sampling and the tables), `MAX_MUTANTS = 20`,
`MIN_TIMEOUT = 60` and `TIMEOUT_FACTOR = 5` (a mutant run's time limit is
`max(60, 5 x the original run time)`), the swap tables `ARITH_SWAP`, `COMPARE_FLIP`, `BOOL_SWAP`, and
the token patterns.

**Why a time limit tied to the original run time:** a mutant can loop forever (`i += 1` deleted
in a `while` loop). The run is then killed and counts as a kill, as is usual in mutation testing.
But the default 600 s of `reward.score` would make one such mutant cost ten minutes. Five times the
original run time (at least 60 s) is enough for a correct run, and pytest-timeout stops a looping
test after 30 s anyway.

### `Edit` and `Offsets`

**Purpose:** an `Edit` replaces `text[start:end]` (character offsets in the whole file) by new text.
`Offsets` converts ast positions to such offsets.

**Why a conversion is needed:** ast gives columns in **UTF-8 bytes**, Python strings count
**characters**. On a line with a two-letter string of accented letters before an operator (two characters,
four bytes in UTF-8), the byte column of the operator is two more than its character column. `Offsets.at` decodes the line's first
`col` bytes to count characters (skipped for ASCII lines, where both agree).

**Why `split_lines`:** ast numbers lines by `\n`, `\r\n` and `\r` only; `split_lines` (from
`holes.py`) splits the same way, so line numbers match.

**Tests:** `test_operators_are_found_across_parentheses_comments_and_unicode`.

### `find_token`

**Purpose:** find the operator between two operands.

**Signature:** `find_token(text, start, end, pattern) -> (start, end, token) | None`, where
`start..end` is the gap between the end of the left operand and the start of the right one.

**Logic:** skip what may stand before the operator (spaces, line breaks, backslashes, the
parentheses of the operands, comments), then match the pattern at that exact position. The token
is returned with its whitespace normalized (`"not   in"` -> `"not in"`).

**Example:** in `(a  # c + d` / `+ b)`, the gap after `a` is `  # c + d\n            + `; the
comment is skipped, so the operator found is the `+` of the second line, not the one in the
comment.

**Why edit the token instead of regenerating the code with `ast.unparse`:** `unparse` loses the
comments, quotes and layout of the expression and may change its parentheses; editing one token
keeps the mutant byte-identical to the target everywhere else, so the only difference the tests
can see is the mutation.

### `frozen_nodes`

**Purpose:** the nodes no mutation may touch: annotations (`-> int`, `x: "int" = 5`), f-strings,
and bare constant statements (docstrings, `...`).

**Why:** a mutation there changes nothing at run time. It would be an equivalent mutant by
construction, a guaranteed survivor that lowers `Q_raw` for nothing. f-string parts are also left
alone because their positions differ between Python versions.

**Tests:** `test_docstrings_annotations_and_fstrings_are_not_mutated`.

### `new_constant`

**Purpose:** the literal a constant becomes: `0` -> `1`, `1` -> `0`, `n` -> `n+1` (written in
decimal: `0x10` -> `17`), floats alike, `True` <-> `False`, `""` -> `"x"`, any other string ->
`""`, bytes alike; `None`, `...` and non-finite results: no mutant.

**Tests:** `test_constant` (15 literals), `test_new_constant`.

### `candidate_edits`

**Purpose:** every mutation of the code on the hole's lines, as `(operator, Edit)`.

**Logic:** parse the file; for each node (not frozen, with a position, starting and ending inside
the hole):

- `BinOp` / `AugAssign`: `find_token` between the operands, swap via `ARITH_SWAP`;
- `Compare`: one mutant per operator of a chain (`a < b <= c` gives two);
- `BoolOp`: one mutant per `and`/`or`;
- `UnaryOp(Not)`: remove `not` and the spaces after it;
- `Constant`: replace its span by `new_constant`;
- `Return` with a value other than `None`: replace the value by `None`;
- any statement, if it is not trivial (`pass`, docstring, `...`), not an `elif`, starts its
  line and ends it (no `;` neighbour): replace its whole lines by `pass` at its indentation, keeping
  the last line's line break. A decorated function goes from its first decorator.

Finally every edit outside the hole's characters is dropped.

**Why these conditions for `delete_stmt`:** replacing whole lines is what keeps the block valid.
On `a = 1; b = 2`, deleting `a = 1` would need cutting a line. An `elif` is the inner `If` of an
`if` in ast, and replacing its lines by `pass` would end the `if` and leave a stray `else`.

**Tests:** `test_arith_swap_constant_and_return_none`, `test_augmented_assignment`,
`test_compare_flip`, `test_chained_comparison_gives_one_mutant_per_operator`, `test_bool_swap`,
`test_remove_not`, `test_only_code_inside_the_hole_is_mutated`,
`test_delete_stmt_keeps_line_endings_and_skips_shared_lines_and_elif`,
`test_delete_stmt_takes_a_decorated_function_from_its_decorator`.

### `sample_key` and `round_robin`

**Purpose:** choose at most `max_n` mutants, the same ones on every run.

**Logic:** within each operator, bodies are ordered by `sha256(operator + body)` (a fixed
pseudo-random order). `round_robin` then takes the first **valid** body of each operator in
`OPERATORS` order, then the second of each, and so on.

**Why round robin:** a hole with fifteen string constants and one comparison would otherwise get
a sample of mostly constant mutants, and `Q_raw` would mostly measure whether the tests check
strings. One of each first keeps every kind of check represented.

**Why validity is checked here, lazily:** checking a body means compiling the whole file (a few
milliseconds). A big hole has more than 100 candidates; checking only those the round robin
reaches costs about `max_n` compilations.

**Tests:** `test_round_robin_spreads_the_sample_over_the_operators`,
`test_sample_is_fixed_and_diverse`.

### `mutants_for` and `mutants`

**Purpose:** `mutants_for(prefix, target, suffix, start, end, max_n, filename)` builds the mutants
from the file's parts (pure); `mutants(task, max_n=20)` reads the parts with `extract.load_parts`.

**Logic:** apply each candidate edit to the target; drop a body equal to the target or to an
earlier body, and a body that is just `pass` (B4's stub, already known to fail: it would add a
guaranteed kill); sort each operator's bodies; round robin with "compiles in the file" as the
validity test.

**Why compile:** every operator is a local edit of a valid file and should keep it valid; the
compiler is the safety net (`compile()`, not `ast.parse()`, as in Q2: it also catches errors such as
`return` with a value in an async generator).

**Tests:** `test_every_mutant_compiles_differs_and_is_unique`,
`test_a_mutant_that_does_not_compile_is_dropped`, `test_mutants_reads_the_task_file`, and
`test_real_mutants` (marker `realtasks`: the mutants of all 544 real tasks; at most 20 each, unique,
different from the target, the same on a second call).

### `original_passes_full_suite`

**Purpose:** whether the original code passes the repo's whole stable suite in the sandbox,
computed once per repo (every task of a repo puts its own target back: the same files).

**Why check it:** if a test of the suite fails even on the original code in the sandbox (a test
that needs the `.git` folder, which the copy leaves out, say), every mutant would look "killed"
by the full suite. `k_full` is then unknown, and `quality` says so instead of reporting a false
`Q_rel`.

### `Measurement`, `killed` and `measure`

**Purpose:** `measure` runs the experiment; `Measurement` keeps every mutant with its results.

**Logic:**

1. The original target on `T_f`, in the sandbox, must score 1.0; otherwise nothing can be measured
   (`error`).
2. Every mutant on `T_f` (`reward.score_many`, `workers` at a time): `killed_cov`.
3. Only with `full_suite=True`, and if some survive: the original on the full suite (once per
   repo) must score 1.0, else `error`; then **only the survivors** on the full suite:
   `killed_full`. Without it, `killed_full` is all `None` and `Measurement.full_suite` is False.

`killed` turns a result into "killed": reward 0.0, a timeout included. An isolation error raises:
that run says nothing about the mutant.

**Why only the survivors on the full suite:** the full suite contains `T_f`, so a mutant `T_f`
kills fails the full suite too. The full suite is the expensive run (up to the whole test suite
per mutant); on real tasks most mutants are killed by `T_f`, so this saves most of it. The one
assumption is that the repo's tests do not depend on their order, which build's repeated runs
make likely.

**Tests:** `test_fast_mode_is_the_default_and_runs_no_full_suite` (only the 7 runs on `T_f`),
`test_only_the_survivors_run_on_the_full_suite` (`full_suite=True`: 7 mutants on `T_f`, then 1 on
the suite), `test_quality_when_the_original_code_fails` (a broken full suite only matters in the
audit mode).

### `summarize` and `quality`

**Purpose:** `quality(task, max_n=20, workers=1, cov_timeout=None, full_timeout=None, cache=...,
full_suite=False)` returns `summarize(measure(...))`, the record of the table above: without the
full suite, `{n, k_cov, Q_raw, survivors, error}`; with it, `k_full` and `Q_rel` are added in their
old places. `Q_raw` and `Q_rel` are rounded to 4 decimals; a value that could not be measured is
`None`.

**Tests:** `test_quality_of_a_well_tested_task`, `test_quality_of_a_weak_task`,
`test_the_full_suite_kills_what_the_covering_tests_miss`.

### `first_change` and `main`

`python3 mutants.py [--per-repo 1] [--max-n 20] [--workers 4] [--show 2] [--full-suite] [--tasks ...]`
measures the same fixed sample as `reward.py` and `probes.py`: per task its record and the first
`--show` survivors as `old line -> new line`; then a table per operator (mutants generated,
survived) and the median, minimum and maximum of `Q_raw` (and of `Q_rel` with `--full-suite`).

**Tests:** `test_main_prints_quality_and_survivors`.

## 3. Worked example (toy repo `minicalc`)

**`mean`** (covering tests `test_mean`, `test_mean_empty`):

```python
    if not xs:
        raise ValueError("empty list")
    return sum(xs) / len(xs)
```

Its 7 mutants and what kills them:

| operator | mutant | killed by |
|---|---|---|
| `arith_swap` | `return sum(xs) * len(xs)` | `test_mean` (18 != 2) |
| `remove_not` | `if xs:` | `test_mean` (raises on `[1, 2, 3]`) |
| `constant` | `raise ValueError("")` | **survives**: `pytest.raises(ValueError)` never reads the message |
| `return_none` | `return None` | `test_mean` |
| `delete_stmt` | `raise ...` -> `pass` | `test_mean_empty` (`ZeroDivisionError`, not `ValueError`) |
| `delete_stmt` | `return ...` -> `pass` | `test_mean` |
| `delete_stmt` | the whole `if` -> `pass` | `test_mean_empty` |

`n = 7`, `k_cov = 6`, `Q_raw = 6/7 = 0.8571`. With `--full-suite`: the survivor also survives the
whole suite (`k_full = 6`), so `Q_rel = 1.0`: no test of the repo reads the message.

**`clamp`** (the weak task of `docs/probes_explained.md`, one test: `clamp(5, 0, 10) == 5`): 10
mutants. The two comparison flips and the two mutations of the final `return x` are killed. The
six mutations of the clamping branches (`return low`/`return high` -> `None` or `pass`, either `if`
deleted) survive: `Q_raw = 4/10 = 0.4`.

`python3 mutants.py --per-repo 2 --workers 4 --full-suite` (without `--full-suite`, the
`k_full ...` and `Q_rel ...` parts and the last line are not printed):

```
2 tasks, up to 20 mutants each, 4 pytest runs at a time
[  1/2] toy__minicalc:minicalc/stats.py:mean@L3
        n 7  k_cov 6  k_full 6  Q_raw 0.8571  Q_rel 1.0  survivors {'constant': 1}
        survives constant: 'raise ValueError("empty list")' -> 'raise ValueError("")'
[  2/2] toy__minicalc:minicalc/bounds.py:clamp@L3
        n 10  k_cov 4  k_full 4  Q_raw 0.4  Q_rel 1.0  survivors {'return_none': 2, 'delete_stmt': 4}
        survives return_none: 'return high' -> 'return None'
        survives delete_stmt: 'if x < low:' -> 'pass'

operator        mutants  survived
arith_swap            1         0
compare_flip          2         0
bool_swap             0         0
remove_not            1         0
constant              1         1
return_none           4         2
delete_stmt           8         4
Q_raw: median 0.63, min 0.40, max 0.86 over 2 tasks
Q_rel: median 1.00, min 1.00, max 1.00 over 2 tasks
```

**Reading it:** `mean` is a good task (only the message is unchecked); `clamp` is a poor one: an
answer that never clamps still earns the reward. Probes found `clamp`'s flaw with one answer
(`return x`); mutants show its extent (six of ten changes go unnoticed).

**On real tasks** (`python3 mutants.py`, one task per repo, 382 s): `Q_raw` from 0.38 to 1.0,
median 0.82. The lowest is the `ida-mcp` task the probes flagged, where for example `and` -> `or`
in its `all(...)` survives. `Q_rel` was 1.0 for all 12: the whole suites never killed a mutant
the covering tests missed. That supports the coverage selection of B3: `T_f` loses nothing,
here, compared with running every test.

## 4. Check your understanding

**Q1.** A task has probes that all score 0 but `Q_raw = 0.4`. Is it a good task for RL?
**A1.** Not a good one. The probes show that no one-line shortcut earns the reward; `Q_raw = 0.4`
shows that 60 % of small mistakes inside the hole go unnoticed. A model can earn the reward with
code that is wrong in many places (like `clamp` without its clamping), so the reward teaches
little about those parts.

**Q2.** Why are mutations made as text edits of one token, instead of changing the AST and calling
`ast.unparse`?
**A2.** `unparse` rewrites the whole expression: comments disappear, quotes and parentheses may
change. The mutant would then differ from the target in more than the mutation. Editing one token
at its exact position keeps every other byte identical. That requires converting ast's UTF-8 byte
columns to character offsets (`Offsets`).

**Q3.** Why does the sampling go operator by operator, and why are only the bodies it reaches
compiled?
**A3.** So one frequent kind of mutation (string constants, say) cannot fill the 20 places and make
`Q_raw` measure only that. Compiling the whole file costs milliseconds per body; a large hole has
over 100 candidates, but the round robin needs only about 20.

**Q4.** Why is the whole stable suite run only on the mutants that survive `T_f`?
**A4.** `T_f` is part of the whole suite: a mutant `T_f` kills makes the whole suite fail too. Only
the survivors can change `k_full`, and the whole suite is the expensive run.

**Q5.** `Q_rel` came out at 1.0 for every real task sampled. What does that say, and when would it
be lower?
**A5.** No test outside `T_f` killed a mutant that `T_f` missed: B3's coverage selection kept every
test able to see the hole. It would be lower if a test runs the hole's code in a way the coverage
measurement did not record, for example in a subprocess, or if `T_f` was cut short by a filter.
The artificial case in `test_the_full_suite_kills_what_the_covering_tests_miss` (`T_f` without
`test_mean_empty`) gives `Q_rel = 4/6`.
