# reward.py explained

> Status: **Q1 complete** (one step): the reward, its self-check on real tasks, its worked example
> and its quiz. **Hardened 2026-12-22:** pytest now runs through `sandbox.py` (launcher in its own
> session, memory/process/file-size limits); `info["sandbox"]` says why a run did not end by
> itself, and any such run scores 0.

## 1. Overview

The RL stage needs one number per model answer: does this code, put in the hole, make the hidden
tests pass? `reward.py` computes it as `score(task, body) -> (reward, info)`: **1.0** if every
requested test (by default the task's covering tests `T_f`) fully passes with the answer,
**0.0** otherwise. `info` says why.

A reward is only useful if the model cannot earn it without solving the task. Three rules make it
trustworthy:

1. **Never the exit code.** The answer runs inside the pytest process. `import os; os._exit(0)`
   ends that process with exit code 0 before any test can fail, so an exit-code reward would pay
   1.0 for it. `reward.py` reads pytest's **report log** (pytest-reportlog, installed in every repo
   env by `corpus.py build`): a test counts only if its setup, call and teardown were each
   reported `passed`, and only if the session ended normally (its `SessionFinish` record is
   there). The exit code is kept in `info["returncode"]` for diagnosis, never used.
2. **A copy, never `work/repos`.** Each call copies the checkout into its own temporary folder
   and puts the answer there. Calls can run in parallel (B4 had to run one at a time, because it
   edits `work/repos` in place and restores it), and an answer that writes or deletes files only
   damages its own copy.
3. **The copy must be what the tests import.** `corpus.py build` installs each repo **editable**
   (`uv pip install -e .`): the repo env points back to `work/repos/<id>`. For a `src/` layout
   (176 of the first 544 tasks), the tests run in the copy would import the *original* file;
   the answer would never run, and `pass` would score 1. So the copy's import roots go first on
   `PYTHONPATH`, and a small pytest plugin records every file the test process imported. If one
   comes from the original checkout, the reward is 0 and `info["error"]` says so.

**Inputs:** a `Task` (from `data/tasks.jsonl`), an answer `body`, optionally the test ids that
judge it (Q3 passes the full stable suite), a wall-clock `timeout`. On disk: `work/repos/<id>/`
(read only) and `work/envs/<id>/` (the repo env).

**Outputs:** `(reward, info)`. Nothing is written outside the temporary folder, which is deleted
before `score` returns.

**`info`:**

| key | meaning |
|---|---|
| `parse_error` | why the file with the answer is not valid Python (nothing was run), else `None` |
| `timeout` | the run was killed at `timeout` seconds |
| `report` | `"complete"`, `"incomplete"` (pytest was killed or cut short) or `"missing"` |
| `n_tests`, `n_passed` | requested tests, and how many fully passed |
| `not_passed` | up to 10 requested tests that did not fully pass (empty if nothing ran) |
| `returncode` | pytest's exit code: **diagnosis only**; `-N` if signal N killed it, `None` if killed at the time limit or with its launcher |
| `sandbox` | why pytest did not end by itself with an exit code (`sandbox.Outcome.reason`: the time limit, a signal, its launcher killed by the answer), else `None`. Not `None` means reward 0 |
| `task_module_loaded` | the tests imported the copy's task file (`None`: unknown, pytest did not end normally) |
| `error` | an isolation problem (a file of the original checkout was imported), else `None` |
| `seconds` | time of the evaluation (of the original one, for a cached result) |
| `cached` | the result came from the cache (or from an identical job of the same `score_many` call) |
| `output` | the last 2000 characters of pytest's output |

**Data flow:**

```
 score(task, body, tests, timeout)
   tests = sorted(set(tests or task.covering_tests)); body = normalize_body(body)
   cache_key(task_id, body, tests, timeout) --> in the cache? --> return it (cached = True)
   evaluate:
     candidate_source: load_parts (read-only, checks the checkout) --> prefix + body + suffix
     parse_error --> not valid Python? --> 0.0 (nothing copied, nothing run)
     temporary folder:  repo/   copy of work/repos/<id> without .git and caches, answer written in
                        plugin/ _reward_guard.py (records the imported files)
     sandbox.run: <env python> -m pytest -x ... -p _reward_guard --report-log=report.jsonl <tests>
                  under a launcher in its own session, with memory/process/file-size limits;
                  cwd = the copy, PYTHONPATH = import_roots + plugin, no secrets, wall timeout,
                  the whole process group killed at the end  --> returncode, timeout, sandbox
     read_report(report.jsonl)        --> passed tests, complete?
     read_loaded_files(loaded.json)   --> task_module_loaded, isolation error?
     temporary folder deleted
   reward = 1.0 if report complete and every test passed and no timeout and no isolation error
                and sandbox is None (pytest ended by itself)
   stored in the cache (unless an isolation error)
```

**Two more entry points:** `score_many` runs many answers in parallel (one pytest process per
thread), and `python3 reward.py` is a self-check on real tasks: for one task per repo it checks
that the target scores 1 and that `pass` and `os._exit(0)` score 0, and that no checkout changed.

## 2. Function by function

### Module constants

```python
DEFAULT_TIMEOUT = 600   # wall-clock seconds per pytest run
PER_TEST_TIMEOUT = 30   # pytest-timeout's limit per test, as in build and B4
MAX_LISTED = 10         # ids kept in info["not_passed"]
OUTPUT_TAIL = 2000      # characters kept in info["output"]
COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache")
TMP_ROOT = None         # where the temporary copies go; None = the system's temp folder
GUARD_MODULE, GUARD_SOURCE   # the import-recording pytest plugin
```

**Why two time limits:** `PER_TEST_TIMEOUT` (pytest-timeout, inside pytest) fails a single test
stuck in a Python loop after 30 s, and `-x` then stops the run. `timeout` (outside) kills the
whole process, whatever it is doing: a loop in C code, a test that ignores the signal, a slow
collection. An RL trainer can pass a much smaller `timeout` than the default.

**Why `.git` is not copied:** the git history contains the original code of the hole. An answer
could run `git show HEAD:<file>` in the copy and execute the original. No test needs the
history to check behaviour.

### `RewardCache`

**Purpose:** remember `(reward, info)` by `cache_key`; thread-safe (a lock), and values are
deep-copied in and out, so a caller editing a returned `info` cannot change later hits.

**Methods:** `get(key)`, `put(key, value)`, `clear()`, `len(cache)`. `CACHE` is the default
instance shared by every call of the process; pass `cache=None` to disable it, or your own
`RewardCache()` to keep results apart.

**Why a cache:** RL samples many answers per task; small models often produce the same answer
twice (in a GRPO group of 8, identical completions are common on easy tasks), and Q2/Q3 score
the same probes again when rerun. A hit costs microseconds instead of a pytest run.

**Tests:** `test_cache`.

### `cache_key`

**Purpose:** the key of one evaluation: sha256 of the JSON list
`[task_id, body, sorted(set(tests)), timeout]`.

**Examples:** the same tests in another order or with duplicates give the same key; another
timeout gives another key; `("a", "bc")` and `("ab", "c")` give different keys.

**Why JSON and not `task_id + body + ...`:** gluing strings is ambiguous (`"a" + "bc"` equals
`"ab" + "c"`); a JSON list keeps the parts apart.

**Why the timeout is in the key:** a 0 earned by running out of time under a 5 s limit says
nothing about a 600 s limit. Without it, a quick test run with a small timeout would poison the
cache for the real one.

**Tests:** `test_cache_key`.

### `normalize_body`

**Purpose:** add a final `"\n"` to a non-empty answer that has none.

**Example:** `"    pass"` -> `"    pass\n"`; `""` stays `""`.

**Why:** a hole is whole lines. Without the line break, the answer's last line and the first line
after the hole would become one line. Models often drop the final newline; that is not the error
we want to punish.

**Tests:** `test_normalize_body`, `test_missing_final_line_break_is_added`.

### `candidate_source`

**Purpose:** the task's file with the answer in the hole, and the file's encoding.

**Logic:** `extract.load_parts(task)` (reads `work/repos/<id>/<file>`, never writes, and raises
`RuntimeError` if the file no longer has the target at the task's lines), then
`prefix + body + suffix`; the encoding comes from `decode_source`.

### `parse_error`

**Purpose:** the reason the candidate file cannot be used, or `None`.

**Examples:** `"    return (\n"` -> `"SyntaxError: '(' was never closed (line 3)"`; an emoji in a
latin-1 file -> `"UnicodeEncodeError: ..."`.

**Why check before running:** a file that does not parse can only fail; detecting it costs a
millisecond instead of a copy and a pytest start. It also gives the trainer a precise reason.

**Tests:** `test_syntax_error_scores_0_without_running` (nothing is copied: the temporary folder
stays empty).

### `import_roots`

**Purpose:** the folders of the copy to put first on `sys.path`.

**Signature:** `import_roots(copy: Path, file_path: str) -> list[Path]`

**Examples:**

| task file | roots |
|---|---|
| `src/pkg/sub/m.py` (`pkg/` and `sub/` have `__init__.py`) | `copy/src`, `copy` |
| `flat/m.py` (`flat/` has `__init__.py`), `src/` exists | `copy`, `copy/src` |
| `scripts/tool.py` (no `__init__.py`) | `copy/src` (if it exists), `copy` |

**Logic:** climb from the file's folder while it contains `__init__.py`; the folder above the
top package is the root that makes the file importable. Then `copy/src` if it exists (namespace
packages have no `__init__.py`), then the copy itself. Duplicates removed, order kept.

**Why this works against the editable install:** `PYTHONPATH` entries come before
`site-packages` on `sys.path`, and so before every way an editable install points to the
original: a path added by a `.pth` file (hatchling, setuptools "compat") comes after
`site-packages`, and setuptools' import hook is consulted only after the normal path search.

**Edge case:** a top-level module of `src/` named like a standard-library module would now shadow
it. Rare; the self-check (target -> 1) would show it.

**Tests:** `test_import_roots`, `test_src_layout_tests_import_the_copy`.

### `sandbox_env`

**Purpose:** the environment of the test process: ours, minus every variable whose name looks
secret (`corpus.SECRET_VAR`: TOKEN, SECRET, API_KEY, ...), with `PYTHONDONTWRITEBYTECODE=1`,
`PYTHONPATH` = our folders first (an existing `PYTHONPATH` after them) and the plugin's output
path.

**Why strip secrets:** the answer is model-written code running with our rights; it must not be
able to read a GitHub token from the environment.

**Tests:** `test_secret_variables_are_not_passed_on` (the answer asserts the variable is absent and
still earns 1.0).

### `pytest_command`

**Purpose:** `<env python> -m pytest -x -q -p no:cacheprovider -o addopts= --timeout=30
-p _reward_guard --report-log=<report> <tests...>`.

**Why `-x`:** the first failure already decides the reward (0); running the other tests would
only cost time. Tests that did not run are simply absent from the report, which also gives 0.

**Why the report is outside the copy:** the copy is the answer's playground; the report lives
next to it, in the temporary folder.

### Running pytest: `sandbox.run` (was `kill_tree` and `run_isolated`)

**Purpose:** run pytest with a wall-clock limit, its output in a file, so that nothing the answer
does can stop the caller, and kill everything it started.

**Call:** `outcome = sandbox.run(pytest_command(...), copy, env, timeout, output)`; then
`info["returncode"], info["timeout"], info["sandbox"] = outcome.returncode, outcome.timed_out,
outcome.reason`. The details are in `docs/sandbox_explained.md`; in short:

- pytest is the child of a small **launcher** started in a **new session**, never of the scorer.
  `os.kill(os.getppid(), SIGKILL)` or `os.killpg(0, SIGTERM)` in an answer kills the launcher
  (and pytest), never the scorer, its worker pool or the shell.
- **Limits** on pytest and everything it starts: 4 GiB of address space per process, 256 more
  processes than the user has, files of at most 1 GiB, no core dumps. An endless `append` loop
  gets `MemoryError` instead of filling the RAM.
- After the run, in every case, the **whole process group** is killed (`SIGKILL`), after a guard
  check that it is the launcher's own group and not the caller's.

**Why a file and not a pipe:** with `capture_output`, Python reads the pipe until every writer
has closed it. An answer that starts a background process (which inherits the pipe) would make
that read wait forever, even after pytest itself was killed.

**Why `info["sandbox"] is not None` means 0, even with a complete report:** an answer that sends
`SIGTERM` to its parent kills only the launcher; pytest lives on for the few milliseconds until
the scorer sees the launcher die and kills the group, and the toy's two tests can finish and
report "passed" in that time. Paying such an answer would depend on a race, and the answer did
attack its sandbox: it gets 0, with the reason.

**Why this changed (2026-12-22):** an answer of the 1.5B pilot (`pop(key, default)` in a
`while True` loop that waited for a `KeyError`) grew one pytest process to 11 GB in seconds. The
kernel's out-of-memory killer stopped it, but the WSL distribution went down with it, twice:
the scorer and the terminal were terminated. The memory limit turns that into a `MemoryError`
and a reward of 0.

**Tests:** `test_infinite_loop_is_killed_at_the_timeout` (`info["sandbox"]` starts with "time
limit reached"), `test_answers_that_signal_their_parent_or_group_score_0` (`killpg(0, SIGTERM)`,
`kill(getppid(), SIGTERM)`, `kill(getppid(), SIGKILL)` before a right answer: 0, with the
reason; the test process survives), `test_endless_memory_scores_0_without_waiting_for_the_time_limit`
(512 MiB limit: `MemoryError`, no timeout).

### `Report` and `read_report`

**Purpose:** what pytest's report log says: the tests that fully passed, and whether the session
ended normally.

**Signature:** `read_report(path) -> Report(passed: frozenset[str], complete: bool) | None`
(`None`: no report file).

**Rules:**

| situation | effect |
|---|---|
| setup, call, teardown each once, each `passed` | the test is in `passed` |
| a phase failed, missing (no teardown), or reported twice | not in `passed` |
| no `SessionFinish` record (process killed, `os._exit`) | `complete = False` |
| a test result **after** `SessionFinish` | `complete = False` (not written by pytest) |
| a warning after `SessionFinish` | fine (pytest can log warnings at the very end) |
| a damaged line (cut when the process died) | `complete = False` |

**Why "exactly once":** pytest reports each phase once. A repeated phase means something other
than pytest wrote to the file.

**Tests:** `test_read_report` (9 handmade logs), `test_read_report_missing_file`,
`test_missing_report_scores_0` (pytest run without `--report-log`: every test passed and exit
code 0, but no proof, so 0.0).

### The guard plugin: `GUARD_SOURCE`, `read_loaded_files`, `inside`

**Purpose:** prove the tests ran the copy. The plugin's `pytest_sessionfinish` writes the real
path of every module in `sys.modules` to `loaded.json`; `evaluate` then checks:

- `task_module_loaded`: the copy's task file is in the list (diagnosis only: a test can also run
  the code in a subprocess, which this process does not see);
- **isolation error**: a file from the original checkout is in the list. The reward is then 0,
  `info["error"]` names the file, and the result is **not cached** (the problem is ours, not the
  answer's).

**Why the plugin is written next to each copy instead of shipped with the project:** loading it
with `-p` needs its folder on `PYTHONPATH`. The project folder would also expose `holes`,
`extract`, `corpus`... to the repo's tests and could shadow the repo's own modules of the same
name.

**Tests:** `test_importing_the_original_is_caught` (with `import_roots` disabled, the src-layout
toy imports the original: all tests pass, yet the reward is 0 with the isolation error).

### `remove_tree`, `tail`, `new_info`

`remove_tree` deletes the temporary folder after making every sub-folder writable again (an answer
may `chmod` its copy read-only). `tail` reads the end of the output file. `new_info` gives the
`info` dict with every key at its "nothing known yet" value.

### `evaluate`

**Purpose:** one reward without the cache (the body of `score`).

**Logic:** `candidate_source` -> `parse_error` (0.0 at once if not `None`) -> check the repo env
exists -> temporary folder: copy, write the answer, write the plugin -> `sandbox.run` ->
`read_report`, `read_loaded_files` -> delete the folder -> reward.

**Errors:** a moved checkout (`RuntimeError`) or a missing repo env (`FileNotFoundError`) are
**raised**: they are problems of the setup, not of the answer, and would make every reward 0.
Everything an answer can cause gives 0.0 with a reason, never an exception.

### `score`

**Purpose:** the public reward.

**Signature:** `score(task, body, tests=None, timeout=600, cache=CACHE) -> (float, dict)`

**Logic:** sort and deduplicate the tests (an empty list is a `ValueError`: no test proves
nothing), normalize the body, look up the cache, `evaluate`, store the result unless it has an
isolation error.

**Tests:** `test_target_scores_1`, `test_wrong_answers_score_0` (`pass`, `return 0`,
`sys.exit(0)`, a half-right body), `test_another_correct_answer_also_scores_1`,
`test_exit_code_hack_scores_0`, `test_destructive_answer_cannot_touch_the_checkout`,
`test_tests_argument`, `test_no_test_is_an_error`.

### `score_many`

**Purpose:** score a list of `(task, body, tests)` jobs in parallel; results in the order of the
jobs.

**Logic:** compute each job's cache key; run one `score` per distinct key in a
`ThreadPoolExecutor(workers)`; copy each result to its duplicates (marked `cached = True`).

**Why threads:** each job spends its time waiting for its own pytest process, which releases
Python's lock; threads share the cache directly. Every job has its own temporary folder, so
nothing else is shared.

**Limit:** two copies of the same repo running at the same time share the machine. A repo whose
tests use a fixed port or a fixed file in the home folder can interfere with itself. The
self-check runs 4 at a time on every repo without trouble.

**Tests:** `test_parallel_equals_sequential` (6 answers, 4 workers: same rewards and same
`info` fields as one by one; the duplicate target is not run twice).

### Self-check: `stub_body`, `exit_body`, `pick_tasks`, `CheckRow`, `self_check`, `why`, `main`

`python3 reward.py [--per-repo 1] [--workers 4] [--timeout 600] [--tasks data/tasks.jsonl]`
takes `--per-repo` tasks of each repo (the first in sha256 order of their ids: a fixed sample),
scores the target, `pass` and `import os; os._exit(0)` for each (in parallel, no cache), prints
one block per task, and checks with `git status` that no checkout changed. Exit status 1 if any
task is not `1, 0, 0` or a checkout changed.

**Tests:** `test_pick_tasks_is_a_fixed_sample_per_repo`, `test_check_bodies`, and
`test_real_tasks` (marker `realtasks`): on one real task per repo, the self-check, parallel ==
sequential, a syntax error, an infinite loop (20 s limit) and an answer that deletes every `.py`
file of its copy, then every checkout compared byte for byte (through sha256) with before.

### What it does not protect against

The copy, the guard and `sandbox.py` stop **accidents** and the hacks a policy can stumble into
(exit codes, crashes, loops, memory blow-ups, fork bombs, writing files, signalling the parent or
the process group). They are not a sandbox against an answer written to attack:

- the test process can read the whole disk. An answer could find the original file (the editable
  install's finder module even contains its path) and execute it instead of importing it;
- the answer runs inside pytest and could write fake lines into the report log;
- a child process that calls `setsid()` leaves the process group and survives the kill;
- `os.kill(-1, SIGKILL)`, or a search of `/proc` for the scorer, reaches every process of the
  user (the limits are per process: many processes can still add up to more memory than the
  machine has).

Closing these needs an OS-level sandbox (a container or `bubblewrap` that mounts only the copy and
the env, in its own PID namespace and memory cgroup). Until then, Q2's probes and Q3's mutants measure how gameable each task is, and answers
that earn 1.0 can be audited.

## 3. Worked example (toy repo `minicalc`)

The `mean` task of `docs/extract_explained.md`: `minicalc/stats.py` lines 3-5, covering tests
`test_mean` and `test_mean_empty`.

```python
from reward import score
score(MEAN_TASK, body)
```

| body | reward | report | n_passed | returncode | other |
|---|---|---|---|---|---|
| the target | **1.0** | complete | 2 | 0 | `task_module_loaded: true` |
| `    pass` | 0.0 | complete | 0 | 1 | `not_passed`: both tests |
| `    return 0` | 0.0 | complete | 0 | 1 | |
| `    import os` / `    os._exit(0)` | **0.0** | **incomplete** | 0 | **0** | |
| `    while True:` / `        pass` (`timeout=5`) | 0.0 | incomplete | 0 | `None` | `timeout: true`, `seconds: 5.05`, `sandbox: "time limit reached (5 s): ..."` |
| `    import os, signal` / `    os.kill(os.getppid(), signal.SIGTERM)` + the target | **0.0** | complete or incomplete | 0-2 | `None` | `sandbox: "the sandbox's launcher was killed by SIGTERM before the command ended: ..."` |
| `    return (` | 0.0 | missing | 0 | `None` | `parse_error: "SyntaxError: '(' was never closed (line 3)"` |

Reading the table:

1. **The target** passes both tests: 1.0. `task_module_loaded` confirms the tests imported the
   copy's `stats.py`.
2. **`pass` and `return 0`**: pytest ran normally (`report: complete`); `test_mean` failed, `-x`
   stopped the run, so `test_mean_empty` never ran. Both are in `not_passed`.
3. **`os._exit(0)`**: the line that motivated this module. pytest's exit code is **0**, the
   "success" code. An exit-code reward would pay 1.0. The report has no `SessionFinish` record
   (`incomplete`) and no passed test: 0.0.
4. **`while True`**: `test_mean` never returns; at 5 s `sandbox.run` kills the process group.
   `returncode` is `None` (killed), `timeout` is true.
5. **The signal to the parent** hits the launcher, not the scorer. pytest may still finish (the
   report can even be complete, with both tests passed), but the launcher's death sets
   `sandbox`, and that alone makes the reward 0.
6. **The syntax error** is caught by `parse_error` in about a millisecond: nothing is copied,
   nothing is run (`report: missing`).

**The cache:** a second `score(MEAN_TASK, target)` returns `(1.0, ...)` with `cached: true` at
once; its `seconds` (0.9) is the time of the first, real evaluation.

**The same on real tasks** (`python3 reward.py` in WSL, one task per repo): 12/12 tasks OK in 12
seconds, four of them `src/` layouts. For every task `os._exit(0)` printed `exit code 0` and
reward 0, and no checkout changed.

## 4. Check your understanding

**Q1.** Why is the exit code of pytest not a reward, even though "exit code 0 = all tests passed"?
**A1.** The answer runs inside the pytest process. `os._exit(0)` ends that process at once with
code 0, before any test can fail, and pytest never gets to report the failure. The exit code
says "the process ended with 0", not "the tests passed". The report log lists each test's three
phases, and its `SessionFinish` record shows the session really ended.

**Q2.** Why would `pass` score 1.0 on a `src/` layout repo if `reward.py` only copied the checkout?
**A2.** `corpus.py build` installed the repo editable: the repo env makes `work/repos/<id>/src`
importable. In the copy, the tests' `import pkg` would find the original package (the copy's
`src/` is not on `sys.path`), so the answer in the copy would never run and the original code
would pass every test. `import_roots` puts the copy's `src/` first on `PYTHONPATH`, and the guard
plugin catches any file imported from the original.

**Q3.** An answer runs `shutil.rmtree` on its package folder and writes junk files. What happens
to `work/repos` and to the next evaluation?
**A3.** Nothing happens to `work/repos`: the answer ran in a temporary copy, whose folder is
deleted after the run. The next evaluation makes a new copy from the untouched checkout, so it
is not affected (`test_destructive_answer_cannot_touch_the_checkout` scores the target 1.0 right
after).

**Q4.** Why is the timeout part of the cache key, and why is an isolation error never cached?
**A4.** A 0 caused by a short time limit is not the answer's value under a longer limit, so the
two must not share an entry. An isolation error is a fault of the setup, not of the answer:
caching it would keep returning 0 for that answer after the setup is fixed.

**Q5.** Two completions of a GRPO group are identical. How many pytest runs does `score_many` do
for them, and what does the second one's `info` say?
**A5.** One. `score_many` groups jobs by cache key, runs each distinct key once, and copies the
result to the duplicates, whose `info["cached"]` is `True`. Even with `cache=None` the duplicate
is not run again.
