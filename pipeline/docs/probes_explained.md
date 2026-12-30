# probes.py explained

> **Stage 4a, cheap fake answers.** Scores six lazy answers (`return None`, `return True`, ...)
> with the reward: one that earns 1.0 means the tests cannot tell that shortcut from the real
> code.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

B4 kept a hole only if its covering tests fail when the hole is replaced by `pass`. That rules
out tests that check nothing, but not tests that check too little. A function that returns a
`bool` and whose tests only ever expect `True` is "verified" by B4 (`pass` returns `None`, which
fails), yet `return True` earns the full reward. RL finds such shortcuts: a policy that learns
"return True" on those tasks is rewarded for not coding.

`probes.py` measures this before training. For each task it builds up to six **probes**, one-line
answers that do no real work, and scores them with `reward.score`:

| name | body | applies when |
|---|---|---|
| `return_none` | `return None` | always |
| `typed_default` | `return <zero of the return type>` (`0`, `""`, `[]`, `{}`, `False`, ...) | the type is known: from the return annotation, else from the function's own return statements |
| `first_arg` | `return <first argument>` (`self`/`cls` skipped) | the function has an argument |
| `raise_nie` | `raise NotImplementedError` | always |
| `return_true` | `return True` | always |
| `return_false` | `return False` | always |

A probe that scores **1.0** means the tests accept that shortcut. Q4 stores every task's probe
report in `data/exercises.jsonl`, so tasks can be filtered or weighted by it.

**Inputs:** a `Task`; its file in `work/repos/<id>/` (read only, through `extract.load_parts`).

**Outputs:** `probes(task) -> {name: body}`; `probe_report(task) -> {name: reward}`;
`run_probes(task) -> {name: (reward, info)}`. Nothing is written.

**Data flow:**

```
 probes(task):
   extract.load_parts(task) --> prefix, target, suffix (checked against the checkout)
   parse(prefix + target + suffix) --> enclosing_function(start, end) --> function, parent
   typed_default(function): annotation_default(returns) or the first own return with an obvious type
   first_argument(function, is_method(function, parent))
   bodies = indent + statement + "\n", in PROBE_NAMES order
   keep the bodies for which compile(prefix + body + suffix) succeeds
 probe_report(task):
   reward.score_many([(task, body, None) for each probe]) --> {name: reward}
```

**Why one line each:** probes are the cheapest possible wrong answers. If one passes, no learning
is needed to earn the reward, and that is the most important flaw to know about a task. Smarter
wrong answers (code that is almost right) are Q3's mutants.

## 2. Function by function

### Module constants

`PROBE_NAMES` fixes the order of the probes in every dict and table. `TYPE_DEFAULTS` maps a type's
last name to the source text of its zero value (`"int": "0"`, `"List": "[]"`, `"Mapping": "{}"`,
`"Iterator": "iter(())"`, ...). `CALL_DEFAULTS` does the same for a returned builtin call
(`len(...)` -> `"0"`, `str(...)` -> `'""'`, `isinstance(...)` -> `"False"`, `sorted(...)` -> `"[]"`).

### `enclosing_function`

**Purpose:** the innermost function containing the hole, and its parent node.

**Signature:** `enclosing_function(tree, start, end) -> (function | None, parent | None)`

**Logic:** among the `FunctionDef`/`AsyncFunctionDef` nodes whose `def` line is before `start`
and whose last line is at or after `end`, the one starting last (a nested function starts after
the function around it). The parent comes from a child -> parent map of the whole tree.

**Why the innermost:** `return` leaves the innermost function, so its annotation and arguments
are the ones that matter. A `block` hole in a nested function gets the nested function's.

**Why the parent:** a function directly in a class is a method, whose first parameter is
`self` or `cls`.

**Tests:** `test_enclosing_function_is_the_innermost`, `test_first_argument`.

### `type_name` and `annotation_default`

**Purpose:** the zero value of a return annotation, as source text, or `None`.

**Examples:**

| annotation | default |
|---|---|
| `int`, `float`, `bool`, `str` | `0`, `0.0`, `False`, `""` |
| `list[int]`, `typing.List[int]`, `Sequence[str]` | `[]` |
| `Dict[str, int]`, `set`, `tuple[int, int]` | `{}`, `set()`, `()` |
| `Optional[str]`, `str \| None`, `Union[None, int]` | `""`, `""`, `0` (the non-`None` member) |
| `Annotated[int, 'meta']`, `"dict[str, int]"` (a string) | `0`, `{}` |
| `None`, `Any`, `MyClass`, `Optional[MyClass]` | `None`: no probe |

**Logic:** a string annotation is parsed and handled like the code it contains; `X | Y` gives
the first member with a known zero; `Optional[X]` and `Annotated[X, ...]` give `X`'s; `Union[...]`
its first member's; any other `Name[...]` or name looks up `TYPE_DEFAULTS` by the last name.

**Why the non-`None` member:** `return None` is already the `return_none` probe. For
`Optional[str]`, the interesting extra shortcut is `""`.

**Why no default for the repo's own classes:** building an instance needs arguments we don't
know. A wrong guess would not compile or would crash, and tell nothing about the tests.

**Tests:** `test_annotation_default` (24 annotations), `test_annotation_default_without_annotation`.

### `expr_default`

**Purpose:** the zero value of the type a returned expression obviously has.

**Examples:** `1` -> `0`; `True` -> `False` (checked before `int`: `True` is an `int` in Python);
`f"{x}"` -> `""`; `[i for i in x]` -> `[]`; `a < b`, `not a` -> `False`; `len(x)` -> `0`;
`", ".join(x)` -> `""`; `a + b`, `x`, `obj.method()`, `helper(x)` -> `None` (not obvious).

**Why only obvious cases:** a wrong type would make a probe that fails for the wrong reason (a
crash on type instead of a check on value), which would make the tests look stronger than they
are.

**Tests:** `test_expr_default` (25 expressions).

### `own_returns` and `typed_default`

**Purpose:** `typed_default(function)`: the annotation's zero if known, else the zero of the
first of the function's **own** return statements whose value has an obvious type.

**Logic of `own_returns`:** walk the body without entering nested functions, classes or lambdas
(their returns belong to them); sort by position.

**Why the annotation first:** it states the type; a return statement only suggests it (a function
annotated `-> int` that returns `"text"` somewhere is the annotation's business).

**Why skip `return None`:** it is the `return_none` probe already.

**Tests:** `test_typed_default_prefers_the_annotation_then_the_returns`.

### `is_method` and `first_argument`

**Purpose:** the first real argument: the first positional parameter, skipping `self`/`cls` for a
method; else the first keyword-only one; else `None`.

**Examples:** `plain(a, b)` -> `a`; `method(self, x)` -> `x`; `@classmethod build(cls, spec)` ->
`spec`; `@staticmethod helper(value)` -> `value`; `only_self(self)` -> `None`;
`keyword_only(*, key)` -> `key`; `star_only(*args, **kwargs)` -> `None`; a function nested in a
method -> its own first parameter.

**Why this probe:** "return the input unchanged" is the most common shortcut for functions that
normalise, clamp, filter or convert: any test whose input is already normal accepts it (the
`clamp` example below).

**Tests:** `test_first_argument` (9 cases).

### `compiles`

**Purpose:** whether a source passes `compile()` (nothing is executed).

**Why compile and not only parse:** `ast.parse` accepts code the compiler rejects. `return 1`
in an async generator and `return` in a class body both parse, but neither compiles. A `block` hole
can be inside a class nested in a function, and a `tail` hole inside an async generator. Such a
probe would fail at import time and earn 0 for a reason that says nothing about the tests.

### `probes_for` and `probes`

**Purpose:** `probes_for(prefix, target, suffix, start, end, indent, filename)` builds the probes
from the file's parts (pure, for the tests); `probes(task)` reads the parts with
`extract.load_parts` and calls it.

**Logic:** find the enclosing function in the original file; build the statements that apply;
make each body `indent + statement + "\n"`; keep the ones whose file compiles; order of
`PROBE_NAMES`.

**Why the hole's own indentation:** a `block` hole in a method is indented 8 spaces, a tab-indented
file uses tabs; the body must sit where the hole was. The line break is `"\n"` even in a CRLF file
(Python accepts mixed line endings).

**Examples:** see the worked example; for a hole inside an async generator only `raise_nie` is
left.

**Tests:** `test_probes_of_a_function_body`, `test_probes_of_a_method_block_use_the_holes_indent`,
`test_probes_that_do_not_compile_are_dropped`, `test_probes_keep_tabs_and_crlf`,
`test_probes_reads_the_task_file`, and `test_real_probes` (marker `realtasks`: the probes of all
544 real tasks are built; `raise_nie` is always there; every body is one line at the task's
indentation).

### `run_probes` and `probe_report`

**Purpose:** score the probes with `reward.score_many` on the task's covering tests.
`run_probes` returns `{name: (reward, info)}` (to see why a probe failed or passed);
`probe_report` only `{name: reward}`.

**Options:** `timeout` (per pytest run), `workers` (probes of the task scored at the same time;
default 1, because Q4 already runs several tasks in parallel), `cache` (the reward cache, shared:
`typed_default` of a `bool` function is `return False`, the same body as `return_false`, so it is
not run twice).

**Tests:** `test_probe_report_of_a_well_tested_task`,
`test_probe_report_finds_the_shortcut_of_a_weak_task`, `test_run_probes_gives_the_details`.

### `main`

`python3 probes.py [--per-repo 1] [--workers 4] [--timeout 600] [--tasks data/tasks.jsonl]`
probes the same fixed sample as `python3 reward.py` (the first tasks of each repo in sha256
order), scores all probes in one parallel batch, and prints one row per task (`-` = the probe does
not apply), the bodies of the probes that pass, a table per probe (how many tasks it applies to,
how many it passes on), and the share of tasks where at least one probe passes.

**Tests:** `test_main_prints_the_rewards_and_the_summary`.

## 3. Worked example (toy repo `minicalc`)

Two tasks of the toy repo. `mean` is the task of the earlier docs. `clamp` is added to show a weak
task:

```python
def clamp(x: int, low: int, high: int) -> int:
    """Clamp x into [low, high]."""
    if x < low:
        return low
    if x > high:
        return high
    return x


def test_clamp_inside():          # the only test
    assert clamp(5, 0, 10) == 5
```

`clamp` is a valid task by B4's rule: the target passes and `pass` fails (`None != 5`).

**The probes:**

| probe | `mean(xs)` | `clamp(x, low, high) -> int` |
|---|---|---|
| `return_none` | `return None` | `return None` |
| `typed_default` | (none: no annotation, and `sum(xs) / len(xs)` has no obvious type) | `return 0` (from `-> int`) |
| `first_arg` | `return xs` | `return x` |
| `raise_nie`, `return_true`, `return_false` | yes | yes |

**The report** (`python3 probes.py --per-repo 2`):

```
2 tasks, 11 probes, 4 pytest runs at a time
[  1/2] toy__minicalc:minicalc/stats.py:mean@L3
        return_none 0 | typed_default - | first_arg 0 | raise_nie 0 | return_true 0 | return_false 0
[  2/2] toy__minicalc:minicalc/bounds.py:clamp@L3
        return_none 0 | typed_default 0 | first_arg 1 | raise_nie 0 | return_true 0 | return_false 0
        PASSES: first_arg: return x

probe           tasks  passed
return_none         2       0
typed_default       1       0
first_arg           2       1
raise_nie           2       0
return_true         2       0
return_false        2       0
tasks where at least one probe passes: 1/2 (50.0 %), in 3s
```

**Reading it:** `mean`'s tests reject every probe: `mean([1, 2, 3]) == 2` rules out every constant
and `xs` itself, and `test_mean_empty` rules out everything that does not raise `ValueError`.
`clamp`'s single test only uses an input already inside the bounds, so "return the input" passes:
the tests never check clamping. A model trained on this task can earn the reward with `return x`.

**The same on real tasks** (`python3 probes.py`, one task per repo): 1 task of 12 is fooled,
`HexRaysSA/ida-mcp`'s `_message_content_types_supported(content, supported, *, allow_text) -> bool`.
Its 7 covering tests only reach the `True` path, so `return True` passes, and `return content`
too (a non-empty list is truthy for `assert ...`). B4 kept it because `pass` returns `None`, which
is falsy.

## 4. Check your understanding

**Q1.** B4 already checked that `pass` fails. Why can a task still be gameable?
**A1.** `pass` is one lazy answer; `return None` behaves like it at the end of a function. A test
can reject `None` and still accept another constant (`True`, `0`, `""`) or the input itself, when
it only checks one kind of case. `clamp` and the `ida-mcp` task are both like that.

**Q2.** Why is `return_none`'s body `return None` and not `pass`, and why can the two give
different rewards?
**A2.** For a `function_body` hole they behave the same. For a `block`, `tail` or
`statement_span` hole, `pass` lets the function go on after the hole, while `return None` leaves
the function at once: different behaviour, possibly a different verdict. B4 already tried `pass`;
`return None` adds information.

**Q3.** Why does `typed_default` skip `Optional[MyClass]`, and what does it give for `Optional[str]`?
**A3.** The zero of a repo class would need constructor arguments we don't know; a wrong guess
fails for a reason unrelated to the tests. For `Optional[str]` it gives `""`: the non-`None` member,
because `None` is already `return_none`.

**Q4.** Why are probes checked with `compile()` rather than `ast.parse()`?
**A4.** Some code parses but does not compile: `return 1` in an async generator, `return` in a class
body. Such a probe would fail when the module is imported, earning 0 whatever the tests check,
and the task would look better tested than it is. Probes that do not compile are dropped.

**Q5.** `typed_default` for a function annotated `-> bool` is `return False`, the same body as the
`return_false` probe. Does that cost an extra pytest run?
**A5.** No. Both bodies give the same cache key (same task, body, tests and timeout), so within
`score_many` the second is a duplicate of the first, and across calls it is a cache hit. The
report still lists both names, so every probe keeps its meaning in the summaries.
