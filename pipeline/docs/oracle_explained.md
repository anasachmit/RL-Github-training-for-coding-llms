# oracle.py explained

> Status: **pilot step 2 complete**: record, check, the command line, the src-layout proof, the
> worked example and the quiz. Then **oracle validity**: recording also replays `pass`, and
> `oracle_valid` (record format 2) says whether the oracle can tell `pass` from the original.
> **Hardened 2026-12-22:** the recording and every replay run through `sandbox.py` (launcher,
> limits, group kill); a replay ended by a signal, or whose launcher was killed, disagrees, and
> the mismatch says why. Then **record format 3**: each recorded call keeps the ids of the tests
> that made it (`tests`), so that a task's calls can later be split by test file into a reward
> set and a held-out set (`file_split`); version-2 records are still read.

## 1. Overview

The reward (`reward.py`) asks one question: **do the covering tests pass?** Tests do not check
everything the hidden code does. In the toy repo, `test_log` calls `log_call("x")` and never reads
the result, so the answer `pass` earns the full reward. Probes and mutants (Q2, Q3) measure that
weakness **per task**, before training. The oracle measures it **per answer**, after
generation. Its question is: **does the answer behave like the original code on the inputs the
tests really gave it?**

It works in two phases:

1. **`record(task)`**, once per task. Run the covering tests on the **original** code in a
   temporary copy, with a recorder on the function around the hole (`task.qualname`). Keep up to
   50 distinct calls. For each call, store:
   - the arguments, pickled at entry;
   - the outcome (the return value, pickled, or the exception type);
   - the arguments' state after the call.

   Then replay every kept call on the original code in a **fresh** copy and drop the calls whose
   replay differs. Those depend on the clock, on randomness, or on files the tests created.
   Finally, replay B4's `pass` stub on the kept calls. The oracle is **valid** for the task only
   if it disagrees with `pass` (`oracle_valid`).
2. **`check(task, body)`**, once per answer. Put the answer in the hole of a fresh copy, replay
   the kept calls in a subprocess, and compare the outcomes.

A reward of 1 with `agree = False` is a **likely false positive** of the tests: the answer
passes them but does not do what the original does. `score_completions.py` measures how often
that happens.

**Inputs:** a `Task` (or a line of `data/exercises.jsonl`); its checkout `work/repos/<id>/`
(read only); its env `work/envs/<id>/` (Python 3.12+, which `sys.monitoring` needs; every repo
env of the corpus is 3.12).

**Outputs:**

| path / value | content |
|---|---|
| `data/calls/<sha256(task_id)[:16]>.pkl` | one record per task (below) |
| `check(...)` | `{"agree": bool or None, "n_calls": int, "mismatch": str or None, "reason": str or None}` |
| printed | one line per recorded task, then a summary |

**One record** (the toy task `mean`):

```
{"format": 3, "task_id": "toy__minicalc:minicalc/stats.py:mean@L3", "qualname": "mean",
 "file_path": "minicalc/stats.py", "firstlineno": 1, "module": "minicalc.stats",
 "sys_path": [".", "tests"], "oracle_valid": True,
 "pass_check": {"agree": False, "n_calls": 1, "mismatch": "call 1/2: returned 2.0 in the original, None here"},
 "calls": [{"args": b"<pickle of (([1, 2, 3],), {})>", "outcome": ("return", b"<pickle of 2.0>"),
            "effects": b"<pickle of (([1, 2, 3],), {})>", "seconds": 1.2e-06,
            "tests": ["tests/test_stats.py::test_mean"]},
           {"args": b"<pickle of (([],), {})>", "outcome": ("raise", "builtins.ValueError"), ...,
            "tests": ["tests/test_stats.py::test_mean_empty"]}],
 "stats": {"n_seen": 2, "n_unpicklable": 0, "n_large": 0, "n_duplicate": 0, "n_errors": 0,
           "n_unloadable": 0, "n_unstable": 0, "n_kept": 2},
 "reason": None}
```

**Data flow:**

```
 record(task):
   function_info: the function's first line (decorators included) and "is it a generator?"
     generator -> no recording (reason)
   copy 1 (original code) + plugins _oracle_recorder and _reward_guard
     pytest <covering tests> -p _oracle_recorder ...   (PYTHONHASHSEED=0, --basetemp in the copy)
       sys.monitoring: PY_START / PY_RETURN / PY_UNWIND of the function only
       -> JSON: calls (pickles in base64), counters, module name, sys.path
   copy 1 deleted (with the tests' temporary files)
   copy 2 (original code) + _oracle_replay.py: replay every call -> agree / mismatch / unloadable
   keep the calls that agree
   copy 3 (`pass` in the hole): replay them -> oracle_valid = (agree is False)
   --> data/calls/<hash>.pkl
 check(task, body):
   load the record (no call -> agree None + reason)
   copy 3 (body in the hole) + _oracle_replay.py: replay every kept call
   first mismatch -> agree False; all agree -> agree True
```

**Cost:** recording takes one pytest run of the covering tests plus one short replay process. A
check takes one replay process (one copy, one interpreter start, one import). It is cheaper than
a reward run, which starts pytest.

## 2. Function by function

### Module constants

| name | value | meaning |
|---|---|---|
| `CALLS` | `data/calls` | where the records go |
| `FORMAT` | 3 | layout version written now (2 added `oracle_valid` and `pass_check`; 3 added each call's `tests`) |
| `READABLE` | (2, 3) | versions `load_record` returns (`check` needs no `tests`); another counts as "not recorded", and `main` records again anything below `FORMAT` |
| `MAX_CALLS` | 50 | distinct calls kept per task |
| `MAX_ATTEMPTS` | 1000 | calls whose arguments the recorder pickles before it gives up (a function called 100 000 times with the same 3 inputs) |
| `MAX_PICKLE` | 1 MB | arguments or results larger than this are skipped and counted (`n_large`) |
| `CALL_LIMIT_MIN`, `CALL_LIMIT_FACTOR` | 5 s, 20 | one replayed call gets `max(5, 20 x its recorded time)` seconds (Linux: SIGALRM) |
| `REPLAY_OVERHEAD` | 60 s | added to the calls' limits for a whole replay (interpreter start, imports) |

### `RECORDER_SOURCE`: the recorder plugin

**Purpose:** a pytest plugin, written next to the copy and loaded with `-p _oracle_recorder`,
that records the calls of one function while the tests run.

**Logic:**

- **Which function.** `is_target(code)` matches a code object by three things: its file (the
  copy's task file), its `co_qualname` (`Stack.push`), and its `co_firstlineno` (two definitions
  can share a qualname: a property's getter and setter).
- **Cheap watching.** The plugin registers three `sys.monitoring` events. On the first `PY_START`
  of any other code location it returns `DISABLE`, so unwatched code costs nothing after its
  first call. Unlike `sys.settrace`, `sys.monitoring` sees calls in every thread and does not
  replace coverage's tracer.
- **The arguments at entry.** `arguments(frame, code)` rebuilds `(args, kwargs)` from the
  frame's parameters: positional ones, then `*args`, as positionals; keyword-only ones and
  `**kwargs` as keywords. `snapshot` pickles them immediately. A pickle is a deep copy of the
  current state, which is the point: the function may modify its arguments.
- **One call per input.** A call whose pickled arguments were already seen is counted as a
  duplicate (`n_duplicate`) and skipped. The same inputs would give the same check. The test
  that made the duplicate is still noted (below), also after `MAX_CALLS` distinct inputs were
  kept (pickling stops only at `MAX_ATTEMPTS`).
- **Which test made it.** `pytest_runtest_logstart` and `pytest_runtest_logfinish` (pytest hooks
  of the plugin) keep the id of the test running now, from the start of its setup to the end of
  its teardown. Each distinct input keeps the list of every test that made it, in the order they
  ran (`None` for a call made outside any test: at collection, or by a session fixture's
  teardown). At the end each kept call gets that list as `tests`.
- **The end of a call.** `PY_RETURN` gives the value and `PY_UNWIND` gives the exception that
  leaves the function. `finish` pickles the result, records the exception's type
  (`builtins.ValueError`), and pickles the arguments again: their state after the call (the
  "effects").
- **Pairing.** Starts and ends are paired by the frame (`id(sys._getframe(...))`), which is right
  for recursion, threads and coroutines. For an `async def`, `PY_START` fires when the coroutine
  starts running and `PY_RETURN` carries what it returns, i.e. the result the caller awaits.
- **Never breaking a test.** Every callback catches its own exceptions (`n_errors`).
- **Writing back.** At the end of the session `pytest_sessionfinish` writes the calls, counters,
  module name (`frame.f_globals["__name__"]` at the first call) and `sys.path` as JSON.

**Why JSON and not pickle for the way back:** this process would have to unpickle what the
repo's code produced, and unpickling runs code. The pickled values travel as opaque base64
strings. They are unpickled only by the replay script, inside a copy.

**Edge cases:**
- Python older than 3.12 has no `sys.monitoring`: the payload carries an error, which becomes the
  record's `reason`.
- Calls made while the plugin pickles (a `__reduce__` that calls the watched function) are not
  recorded: `local.busy`.

### `REPLAY_SOURCE`: the replay script

**Purpose:** run by the repo env's Python inside a copy:
`python _oracle_replay.py calls.pkl results.jsonl`. It replays every call and writes one JSON
line per call **as soon as it is done**, so a crash keeps the results before it.

**`load_module(name, path)` and `resolve(spec)`:**
1. Insert the recorded `sys.path` folders (re-rooted in this copy) at the front of `sys.path`.
2. Import the module under the name the tests used. If that name exists in no folder of
   `sys.path`, load it straight from the copy's file under that name, and register it in
   `sys.modules` so pickled objects of the module are found. Some tests load a script this way
   (`importlib.util.spec_from_file_location("boss_cdp_raw", path)`): the first smoke run lost a
   whole task to it. Then check that the module's `__file__` is this copy's file.
3. Walk the qualname (`Stack` then `push`), using class `__dict__`s so that `staticmethod`,
   `classmethod` and `property` objects stay unbound.
4. `find_function` looks through decorators to the plain function with that first line:
   `__func__`, `fget`/`fset`/`fdel`, `__wrapped__` (functools.wraps), `func` (partial,
   cached_property), and the cells of closures (a decorator without `functools.wraps` keeps the
   function there).
5. If the name now points elsewhere (a later definition with the same name), it searches every
   global of the module and every attribute of its classes.

**`replay(function, call)`:**
1. Unpickle the arguments. If that fails, the status is `unloadable`.
2. Call the function with the alarm set. A coroutine result is run with `asyncio.run`.
3. Compare:
   - same exception type, or a matching value (`same`);
   - then the arguments' state after the call against the recorded effects.
4. The status is `agree` or `mismatch`, with a readable detail such as "returned 2.0 in the
   original, 18 here".

**`same(got, want)`:** `==` if it says True. Otherwise identical pickles. Otherwise equal reprs,
with memory addresses masked.

**Why more than `==`:**
- An object without `__eq__` compares by identity, so two equal records would differ.
- `nan != nan`.
- A numpy array returns an array, not a bool.

Identical pickles mean identical state.

**Tests:** `test_same_compares_values_then_pickles_then_reprs`, `test_find_function_looks_through_decorators`,
`test_a_module_the_tests_load_by_its_path`.

### `calls_path`

`calls_path(task_id, folder=CALLS) -> folder / "<16 hex digits>.pkl"`: task ids contain `/` and
`:`, so the file name is a hash. 16 hex digits make a collision between 10^5 tasks about one in
10^9.

**Tests:** `test_calls_path`.

### `own_nodes` and `function_info`

**Purpose:** `function_info(task) -> (first line, is_generator)`.

The first line is what `code.co_firstlineno` will say: the line of the **first decorator** if
the function has any. The recorder matches on it. The hole is inside the function, so an answer
never moves this line.

`own_nodes` walks the function's own code, not the functions, lambdas or classes inside it. A
nested generator does not make its parent one.

**Why generators are not recorded:** calling a generator function returns an iterator, and its
values come later, one per `next()`. A replay would have to record and compare every yielded
value. They are skipped with a `reason`; async functions are supported.

**Tests:** `test_function_info`, `test_a_nested_yield_does_not_make_a_generator`,
`test_generators_are_not_recorded`.

### `make_copy`, `oracle_env`, `relative_sys_path`

- `make_copy(task, body)`: the candidate file (via `reward.candidate_source`, `ValueError` if
  it does not parse), a copy of the checkout made like `reward.py`'s, and a folder for our
  files.
- `oracle_env`: `reward.sandbox_env` (copy roots first on `PYTHONPATH`, secrets removed) plus
  `PYTHONHASHSEED=0`. With the same seed, the recording and every replay iterate sets of strings
  in the same order.
- `relative_sys_path(entries, copy)`: the test process's `sys.path` entries that are inside the
  copy, relative to it. `""` and `"."` stand for the copy. The replays re-root them in their own
  copy, so the module (and the classes of the arguments, test helpers included) is imported under
  the same names as during the tests.

**Tests:** `test_relative_sys_path`.

### `run_recorder`

**Purpose:** the recording run. It copies the original code, writes both plugins and runs:

```
python -m pytest -q -p no:cacheprovider -p no:randomly -o addopts= --timeout=30
       --basetemp=<sandbox>/pytest-tmp -p _reward_guard -p _oracle_recorder <covering tests>
```

**Why `--basetemp` inside the sandbox:** the tests' temporary files disappear with the copy. A
call that reads such a file then fails its stability replay and is dropped. Otherwise it would
fail every later check, and the oracle would blame correct answers.

**Why the guard:** the same isolation check as `reward.py`. If the tests imported the original
checkout, the calls came from the wrong file.

**How it runs:** through `sandbox.run`, like the reward's pytest (see
`docs/sandbox_explained.md`): a launcher in its own session, memory/process/file-size limits,
the whole process group killed at the end.

**Returns** `(payload, None)` or `(None, why)`: a timeout, a run that died before the session
ended, an isolation problem, or Python older than 3.12.

### `replay`

**Purpose:** `replay(task, body, meta, calls) -> (rows, timed_out, died)`. It runs the replay
script on a fresh copy with `body` in the hole, through `sandbox.run`. Each call gets its own time
limit (`call_limit`); the whole run gets `REPLAY_OVERHEAD` plus their sum. `died` is
`sandbox.Outcome.reason` when a signal ended the replay process or its launcher (for example
"the sandbox's launcher was killed by SIGTERM ..."), `None` otherwise (and after a timeout, which
`timed_out` already reports).

### `record_calls`, `write_record`, `load_record`, `record`

**`record_calls(task)`:**
1. Check for a generator.
2. `run_recorder`.
3. Decode the calls.
4. Replay them **on the original code** in a fresh copy.
5. Keep the calls that agree. The others are counted as `n_unloadable` (the arguments were
   pickled but cannot be unpickled in a fresh process, e.g. an exception whose `__init__` does
   not take the message pickle passes it) or `n_unstable` (replayed differently).

The record says why no call was kept, if none was:
- no picklable call;
- the tests never called the function, or never imported the file;
- no call could be unpickled in a fresh process;
- every call was unstable;
- the function could not be loaded.

**Why the stability replay:** the oracle must never blame a correct answer. A call whose outcome
depends on the clock, on randomness, on network or on state left by earlier tests gives a
different outcome in a fresh process even for the original code. The replay in a fresh copy
recreates exactly the conditions of a later check, so whatever survives it is reproducible, and
the original code agrees on all of it by construction.

**The validity test.** When calls were kept, `record_calls` replays them once more with B4's
`pass` stub in the hole (`reward.stub_body`). It stores `pass_check = {"agree", "n_calls",
"mismatch"}` and `oracle_valid = (agree is False)`. B4 proved that the covering tests fail on
`pass`, so the original code does something they check. An oracle that cannot see the difference
between `pass` and the original looks in the wrong place: a function whose only effect is a file
or a module global (`write_json`, `remember`), or calls whose inputs never reach the code. Its
"agree" says nothing about any answer, so such tasks are left out of the false-positive rate.

- **`write_record`:** pickles the record to a temporary file and renames it. A killed run never
  leaves half a file.
- **`load_record`:** returns `None` if the file is missing or its version is not in `READABLE`.
  Version 2 (the 1.5B pilot's `data/calls`) has no `tests`; `check` does not need them, so the
  pilot's records keep working. The file holds only builtins (the arguments stay pickled bytes
  inside it), so loading it runs no repo code.

**Tests:** `test_the_target_agrees_on_every_recorded_call` (with its `pass_check`),
`test_an_oracle_that_cannot_tell_pass_from_the_original_is_not_valid` (`remember`, which only
appends to a module list),
`test_calls_with_unpicklable_arguments_are_skipped_and_counted` (a lambda argument),
`test_arguments_that_do_not_unpickle_are_counted_apart` (an exception argument),
`test_unstable_calls_are_dropped` (`time.time_ns()`),
`test_each_call_knows_the_tests_that_made_it` (a second test file repeats one input and adds one),
`test_version_2_records_are_still_checked_then_recorded_again`.

### `call_test_files` and `file_split`

**Purpose:** prepare the split of a task's calls into a **reward set** and a **held-out
evaluation set** by test file: the reward could use the calls of some test files, and the calls of
the others would check, after training, whether the model learned the function or only those tests.

- `call_test_files(call)`: the sorted test files (`tests/test_a.py`, the part of each test id
  before `::`) whose tests made the call; `[]` if unknown (version 2) or made outside any test.
- `file_split(rec)`: `known` (a version-3 record), `files` (the distinct test files of its calls),
  `own` (file -> how many calls ONLY that file makes). A call made by two files cannot go to one
  side of a split without the other side seeing its input.

**`summary_lines`** adds, for version-3 records: how many oracle-valid tasks have calls from at
least 2 test files, and how many have at least 2 files that each make a call no other file makes.

**On the 544 pilot tasks** (recorded again in `data/calls_tests`, so that the pilot's `data/calls`
stays as it was): 371 tasks are oracle-valid (373 in `data/calls`: recording runs the stability and
`pass` replays again, and 2 tasks valid there are not valid here); their test files per task: 1 file 243 tasks, 2 files 71,
3 files 26, 4 or more 31. **128 valid tasks have calls from at least 2 test files**; 104 of them
have at least 2 files that each own a call, which a split by file can use. Of their 3798 calls,
95 are made by 2 or more files and 3 outside any test.

**Tests:** `test_test_files_and_file_split`, `test_each_call_knows_the_tests_that_made_it`.

### `verdict` and `check`

**`verdict(rows, n, timed_out, died=None)`** goes through the n calls in order:
- a missing row means the process died or was killed during that call: `agree = False`, with
  "the replay process died (<died>)", or "(os._exit, a crash)" when `died` is `None`;
- an `unloadable` call is skipped: it says nothing about the body;
- the first `mismatch` gives `agree = False`;
- every call agreed but `died` is set: `agree = False`, "the replay process died after its last
  call (<died>)". The body signalled its parent (the launcher), and the replay only finished
  because the group kill came a few milliseconds late: the same rule as the reward;
- if no call could be compared, `agree` is `None`.

**`check(task, body)`:**
1. Load the record. With no usable call, return `agree None` and the reason.
2. Normalize the body.
3. Replay. A body that does not parse gives `agree False` without running anything.

**Edge cases:**
- A body that loops forever: the per-call alarm on Linux, the whole-replay limit everywhere.
- `os._exit`: the process dies.
- `sys.exit()`: recorded as raising `builtins.SystemExit`.
- `os.killpg(0, SIGTERM)`, `os.kill(os.getppid(), SIGTERM or SIGKILL)`: the launcher dies, never
  the scorer; the mismatch names the signal.
- An endless `append`: `MemoryError` at the memory limit, recorded as the call's exception.

All of them give `agree = False`.

**Tests:** `test_verdict`, `test_a_mutant_that_changes_a_returned_value_disagrees`,
`test_log_call_pass_stub_gets_the_reward_but_disagrees`,
`test_the_arguments_state_after_the_call_is_compared`,
`test_async_functions_decorators_and_keyword_arguments`,
`test_check_without_a_record_and_with_a_body_that_does_not_parse`,
`test_a_body_that_never_returns_or_kills_the_replay_disagrees`,
`test_a_body_that_signals_its_parent_or_group_only_ends_its_replay` (Linux).

### `validity`

**Purpose:** `validity(rec) -> (valid, why)`, the one place that decides whether a task's
verdicts count:

| record | result |
|---|---|
| none (or of an older format) | `(False, "not recorded")` |
| no kept call | `(False, "no stable calls")` |
| `oracle_valid` | `(True, None)` |
| `pass_check.agree` is True | `(False, "pass agrees")` |
| otherwise (the `pass` replay compared nothing) | `(False, "pass check gave no verdict")` |

`score_completions.py` computes the false-positive rate on valid tasks only, and reports the
others by these reasons.

**Tests:** `test_validity`.

### `task_of`, `usable`, `record_line`, `summary_lines`, `main`

```
python3 oracle.py [--tasks data/exercises.jsonl] [--calls-dir data/calls] [--workers 4]
                  [--limit N] [--force] [--summary-only]
```

`main` records every usable exercise (one whose original code passed in the sandbox) that has
no record yet, or one of a version below `FORMAT`, in sha256 order of the ids. It runs `--workers` at a time on threads, which is
enough because each job waits on its own subprocesses. It prints one line per task, with `valid` or `NOT valid: <why>`, then `summary_lines`:
- the share of tasks with at least one stable call (the oracle's coverage);
- calls kept per task;
- where the other calls went;
- the reasons for tasks without calls;
- how many tasks have a valid oracle, and why the others do not;
- for version-3 records, the test files of the valid tasks (see `file_split`).

A task that raises (a moved checkout) is printed as `ERROR` and retried on the next run.
`--force` records again.

**Tests:** `test_summary_lines`, `test_main_records_the_usable_exercises_once`.

### The src-layout proof (reward.py)

The spec asked to verify, with a test, that for a src-layout repo installed with `-e`,
`reward.score` imports the temporary copy (with the inserted body), not `work/repos`.

**Setup.** `test_oracle.py` builds a **real** virtual environment and installs a toy
`src/srcpkg` package in editable mode, both ways an editable install can work:
- `pth`: a `.pth` line with the checkout's `src` folder, what hatchling and setuptools' lenient
  mode (and so `uv pip install -e .`) write for most projects;
- `finder`: a meta-path finder, setuptools' strict mode.

**The tests:**

| test | what it shows |
|---|---|
| `test_the_editable_install_really_points_to_the_original` | the env does import `work/repos/.../src/srcpkg/core.py`: the trap is real |
| `test_reward_imports_the_copy_not_work_repos` | an answer that writes its own `__file__`, then does the work, scores 1. Every file it ran from is in the sandbox folder, none in `work/repos`. `pass` scores 0 (the tests saw the copy's `pass`), and the checkout is unchanged |
| `test_without_the_copy_first_on_the_path_the_guard_catches_it` | with the copy's roots removed from `PYTHONPATH` on purpose, the answer never runs (the original is imported) and the guard turns the reward into 0 with an `isolation:` error naming the 2 files |
| `test_the_oracle_records_and_replays_the_copy` | the oracle records `srcpkg.core` with `src` in its path, and replays on the copy |
| `test_real_src_layout_task` (`-m realtasks`) | the same proof on a real src-layout task of `data/tasks.jsonl`, in WSL |

## 3. Worked example (toy repo `minicalc`)

**`mean`** (tests `mean([1, 2, 3]) == 2` and `mean([])` raises `ValueError`). `record` keeps 2
calls: `mean([1, 2, 3])` returned 2.0, and `mean([])` raised `builtins.ValueError`.

| answer | reward | check |
|---|---|---|
| the target | 1 | agree, 2 calls |
| `return sum(xs) * len(xs)` | 0 | `call 1/2: returned 2.0 in the original, 18 here` |
| the `raise` replaced by `pass` | 0 | `call 2/2: raised builtins.ValueError in the original, raised builtins.ZeroDivisionError here` |

Here the reward and the oracle agree: good tests.

**`log_call`** (test `log_call("x")`, the result is never read). One call is kept:
`log_call("x")` returned `'[info] called x'`.

| answer | reward | check |
|---|---|---|
| the target | 1 | agree |
| `pass` | **1** | **`call 1/1: returned '[info] called x' in the original, None here`** |

This is exactly what the oracle is for: a reward of 1 that the oracle contradicts. B4 would have
dropped this task (its `pass` stub passes), but an answer can be wrong in subtler ways in a task
B4 keeps.

**`Stack.push`** (test: push 1, push 2, `size() == 2`). The answer
`self.items.insert(0, item)` gets the reward (the size is right). It returns None like the
original, but the oracle also compares the arguments after the call:
`call 2/2: left its arguments as ((<minicalc.stack.Stack object>, 2), {}) in the original, as
((<minicalc.stack.Stack object>, 2), {}) here`.

The two reprs are identical, yet the call is a mismatch, and that is why the arguments are
compared through `same`. The two Stack objects have different `items` (`[1, 2]` against
`[2, 1]`) but no `__eq__`, so `==` says nothing useful and the repr cannot show the difference;
the pickles can. Methods that return None and only change `self` are common, and without this
comparison the oracle would be blind to all of them.

**Unusable calls:** `apply(lambda v: v + 1, 1)` cannot be pickled (`n_unpicklable 1`, reason "no
picklable call recorded"). `now_ns()` is unstable (the clock moved; reason "every recorded call
was unstable"). `countdown` is a generator (not recorded). For all three, `check` returns
`agree None`: no opinion, rather than a wrong one.

**On real tasks** (the pilot smoke run, 20 exercises of 12 repos, 8 workers, 18 s):
- 17 of 20 tasks have at least one stable call (median 8, up to 50).
- Of 1 280 calls seen: 643 were duplicates, 69 unpicklable, 3 unloadable and 50 unstable;
  246 were kept.
- Without a call: two tasks whose arguments are live objects (a subprocess launcher, an MCP
  client), and one whose arguments are exceptions that cannot be unpickled.

With the fake answers:
- every target agrees;
- `pass` disagrees on 15 of the 17 tasks with calls; the two exceptions are `write_json` functions;
- 14 of the 15 killed mutants with a verdict disagree (the 15th is on a task with a single kept call, whose outcome the mutation does not change).

**What the oracle cannot see:**
- **Effects outside the arguments.** `write_json` returns None and writes a file; neither the
  result nor the arguments show the difference, so `pass` "agrees". Files, globals and network
  are not compared.
- **Inputs the tests never used.** Two surviving mutants (a dictionary key changed, an `or`
  turned into `and`) change the behaviour only on inputs no recorded call has, and the oracle
  rightly agrees on the calls it knows.

`agree = True` means "same behaviour on the tests' inputs", not "correct".

## 4. Check your understanding

**Q1.** Why is every recorded call replayed on the original code before it is kept?
**A1.** So that the oracle never blames a correct answer. A call whose outcome depends on the
clock, randomness, the network or files the tests created gives another outcome in a fresh process,
even for the original. The stability replay runs in a fresh copy, exactly like a later check, and
drops such calls. What survives is reproducible, and the target agrees on all of it by
construction.

**Q2.** `push(self, item)` returns None. How can the oracle notice that an answer pushes in the
wrong place?
**A2.** Besides the outcome, the recorder pickles the arguments again after the call (their
"effects"). The replay compares the arguments after its call with them. `self.items` is `[1, 2]`
in the original and `[2, 1]` here, so the pickles differ.

**Q3.** Why does this process never unpickle the recorded arguments?
**A3.** Unpickling runs code of the classes involved, which here are the repo's: that must stay
inside the sandbox copy. The recorder sends its results back as JSON (pickles as base64 strings),
the record file keeps them as bytes, and only the replay script, running in a copy with the
repo's env, unpickles them.

**Q4.** A test imports `from pkg.mod import f` before anything could patch `pkg.mod.f`. Would a
wrapper installed on `pkg.mod.f` see the test's calls? Does the recorder?
**A4.** A wrapper would not: the test holds a reference to the original function object. The
recorder does not replace anything. It matches the **code object** (file, qualname, first line)
when the code starts running, so it sees every call, whatever name or reference the caller used.

**Q5.** The oracle keeps 50 calls for a `write_json` task, and `check(task, "pass")` agrees. For
another task, `check` returns `agree None`. How does score_completions.py count each?
**A5.** Both tasks are left out of the false-positive rate, for different reasons.
- `write_json`: it returns None and changes none of its arguments; its effect is a file, which
  the oracle does not compare. An oracle that cannot tell `pass` (which B4 proved wrong) from the
  original says nothing with its "agree": `oracle_valid` is False, reason "pass agrees".
- `agree None`: nothing usable was recorded (the calls could not be pickled, were all unstable,
  the function is a generator, or the task was never recorded): "no stable calls" or "not
  recorded".

The summary reports how many tasks each reason excludes.
