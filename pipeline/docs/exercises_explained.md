# exercises.py explained

> **Stage 4, the ranking signals of every task.** Runs the probes and the mutants on every task
> and stores the results next to it: an exercise is a task plus its quality measures.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

Q1-Q3 built three tools: a reward that cannot be faked (`reward.py`), cheap wrong answers
(`probes.py`) and mutants (`mutants.py`). `exercises.py` runs the last two on **every task** and
stores the result next to the task. A task plus its quality measures is an **exercise**. These
are the records later steps use to select and weight what the model trains on. A task that a
probe fools, or with a low `Q_raw`, rewards shortcuts and can be dropped or down-weighted, all
before any GPU time is spent.

**Inputs:** `data/tasks.jsonl` (from `extract.py run`); for each task its checkout
`work/repos/<id>/` (read only), its env `work/envs/<id>/`, `data/tests/<id>.json` and
`data/repos.jsonl`.

**Outputs:**

| path | content |
|---|---|
| `data/exercises.jsonl` | one line per task: every `Task` field, then `"probes"` and `"quality"` |
| `data/debug/exercises_errors.jsonl` | one line per failed attempt: `task_id`, `error` (retried next run) |
| printed | one progress line per task, then the summary per strategy of the whole file |

**One record** (the toy task `mean`, shortened):

```json
{"task_id": "toy__minicalc:minicalc/stats.py:mean@L3", "repo": "toy/minicalc", "split": "train",
 "strategy": "function_body", "file_path": "minicalc/stats.py", "qualname": "mean",
 "body_start": 3, "body_end": 5, "indent": "    ", "target": "...", "covering_tests": [...],
 "tests_runtime_s": 0.5, "n_target_lines": 3,
 "probes": {"return_none": 0.0, "first_arg": 0.0, "raise_nie": 0.0, "return_true": 0.0, "return_false": 0.0},
 "quality": {"n": 7, "k_cov": 6, "Q_raw": 0.8571, "survivors": ["constant"], "error": null}}
```

With `--full-suite`, `"quality"` also has `"k_full": 6` and `"Q_rel": 1.0`.

**Data flow:**

```
 data/tasks.jsonl --> minus the ids already in data/exercises.jsonl (its last line repaired if cut)
                  --> sha256 order of the ids, --limit
                  --> worker processes (--workers), one task each at a time:
                        build_exercise: probes.probe_report (time limit from the task's run time)
                                        mutants.quality      (10 mutants on T_f; same time rule;
                                                              own cache per task)
                  --> as each finishes: record appended to data/exercises.jsonl
                                        (or error appended to data/debug/exercises_errors.jsonl)
                                        + one progress line with the rate and the time left
 data/exercises.jsonl --> summarize per strategy (+ ALL) --> printed
```

**Cost:** in the default fast mode every task takes at most 17 pytest runs on its covering tests
(6 probes, the original code once, up to 10 mutants). The first version also ran up to 20
mutants and then the repo's **whole** suite for each survivor: 16 real tasks took 5 minutes with 8
workers (about 3 tasks per minute). The fast mode needs fewer than half the runs, and none of the
expensive ones (the pilot smoke run measures the new rate; see the report). The script is still
resumable and meant to run in tmux.

## 2. Function by function

### Module constants

`EXERCISES = data/exercises.jsonl` and `ERRORS = data/debug/exercises_errors.jsonl`, relative to
the current directory like every path of the project. `MAX_N = 10`: mutants per task in the
default fast mode.

### Fast mode, and why `Q_rel` is off by default

`Q_rel = k_cov / k_full` compared the mutants the covering tests kill with those the repo's
**whole** stable suite kills. It needed one full-suite run per surviving mutant, the most
expensive part of an exercise, and it almost never said anything:

- **By construction, `k_full` is about `k_cov`.** The covering tests `T_f` are (B3) every stable
  test that executes at least one line of the hole. A test outside `T_f` never executes the hole,
  so a change inside the hole cannot change what that test sees: it cannot kill the mutant. The
  whole suite can only kill what `T_f` already kills.
- **Why "about" and not "exactly":** coverage was measured once, on the original code, and some
  effects escape it. A test can depend on state another test left behind. A test can call a
  generator function without iterating it: the body never runs, yet a mutant that deletes the
  `yield` turns the generator into a plain function, and the test notices.
- **Measured:** `Q_rel` was 1.0 on 27 of the 28 real tasks measured (12 in Q3, 16 in the Q4
  trial). The one exception was 0.91 (CoreCoder's `_validate_session_title`).

So the default mode is `max_n = 10` and covering tests only. `Q_raw` then moves in steps of
0.1, which is enough to rank and filter tasks. `--full-suite` (usually with `--max-n 20`) brings
back `k_full` and `Q_rel` for an audit, into a separate output file.

**Tests:** `test_fast_mode_is_the_default_and_runs_no_full_suite` (in `test_mutants.py`: only the
7 mutant runs, all on `T_f`), `test_max_n_default_is_the_fast_mode`,
`test_full_suite_audit_adds_k_full_and_q_rel`.

### `exercise_timeout`

**Purpose:** the wall-clock limit of one probe run: `max(60, 5 x task.tests_runtime_s)` seconds,
the same rule as a mutant run on the covering tests (`mutants.MIN_TIMEOUT`,
`mutants.TIMEOUT_FACTOR`).

**Why not `reward.score`'s default (600 s):** a probe can make a test wait forever, e.g.
`return False` for "is the server ready?" in a polling loop. With 600 s such a probe would cost
ten minutes. A correct run takes `tests_runtime_s`, and pytest-timeout stops a stuck test after
30 s anyway.

**Why the same rule as the mutants:** a probe and a mutant can have the same body (`return None`
for a one-statement hole). With the same time limit they have the same cache key, so the second
one is not run.

### `build_exercise`

**Purpose:** the record of one task; this is what a worker process runs.

**Signature:** `build_exercise(row: dict, max_n: int = 10, full_suite: bool = False) -> dict`

**Logic:** `Task.from_dict(row)`; a new `reward.RewardCache()`; `probes.probe_report` and
`mutants.quality(..., full_suite=full_suite)` with that cache;
`{**task.to_dict(), "probes": ..., "quality": ...}`.

**Why a dict in and out:** it goes to another process and back, so it must be pickled. A plain
dict is the simplest thing to send, and it is already the format of both files.

**Why a cache per task:** a worker lives for the whole run. With the shared default cache it would
keep every `info` of every task it handled. Within one task the cache still serves its purpose:
identical bodies (a probe and a mutant, a `bool` function's `typed_default` and `return_false`)
run once.

**Errors:** anything raised (a checkout that no longer matches the task, a missing env, an
isolation error) is not handled here. The caller logs it, and the task is retried on the next
run.

**Tests:** `test_build_exercise` (every `Task` field unchanged, the probe report and the quality of
`mean`), `test_full_suite_audit_adds_k_full_and_q_rel`.

### `repair_tail` and `done_ids`

**Purpose:** `done_ids(path)` gives the task ids already in the exercises file, after
`repair_tail` has dropped a last line cut in the middle.

**Why repair:** records are appended one line at a time. If the run is killed during a write, the
file ends with half a line. Appending the next record would leave a broken line in the
**middle** of the file, which every later read would trip on. Dropping the half line loses one
task's work, and that task is simply redone.

**Tests:** `test_repair_tail` (a cut last line; a file without any complete line),
`test_done_ids_repairs_then_reads`.

### `todo_order`

**Purpose:** the tasks still to do, ordered by the sha256 of their ids.

**Why not the file order:** `data/tasks.jsonl` is grouped by repo. A run stopped after 50 tasks,
or started with `--limit 24`, would then cover one or two repos only. In sha256 order the repos
are mixed, so any prefix of the run is a fair sample, and the summary of a partial file already
means something. The order is fixed: the same tasks come first on every machine.

**Tests:** `test_todo_order_skips_done_and_mixes_repos`, `test_limit_takes_the_first_tasks_in_sha256_order`.

### `progress_line`

**Purpose:** one line per finished task, with the probes that passed (of those that apply),
`Q_raw` (and `Q_rel` when the record has it, i.e. with `--full-suite`), the rate of the run and an
estimate of the time left. A failed task shows `ERROR` and the exception.

**Example (an audit record):**
`[  10/16] he-yufeng__CoreCoder:corecoder/session.py:_validate_session_title@L28  probes 0/6  Q_raw 0.8333  Q_rel 0.9091  (5.2 tasks/min, ~0h01m left)`.
A fast-mode record has no `Q_rel ...` part.

**Tests:** `test_progress_line`.

### `run`

**Purpose:** build the records of a list of tasks, appending each record (or error) **as soon as
it is ready**.

**Signature:** `run(rows, out, errors, workers, max_n, full_suite=False, mp_context=None, emit=print) -> (written, failed)`

**Logic:** with `workers <= 1`, one task after the other in this process (simple to debug, and
what the tests use). Otherwise a `ProcessPoolExecutor` with one job per task; results are handled
in completion order (`as_completed`), so a slow task does not hold back the records of the
others. On Ctrl+C the pending jobs are cancelled. The records already written stay, and the next
run resumes.

**Why processes and not threads:** generating mutants parses and compiles files: pure Python work
that threads would run one at a time. Each worker scores its task's probes and mutants one after
the other, so `--workers` is exactly the number of pytest runs at the same time.

**Why errors go to a separate file:** a task that failed (say, a repo env missing during a
rebuild) must be retried, not skipped forever. If its error were written to `exercises.jsonl`, its
id would count as done.

**`mp_context`:** the multiprocessing start method. Production uses the platform's default. The
pool test uses `"fork"`, so that the workers inherit the test's replacement of the repo env by
the test's own Python.

**Tests:** `test_main_builds_every_exercise_once`, `test_a_failing_task_is_logged_and_retried`,
`test_worker_pool_gives_the_same_records` (Linux/WSL only: 2 workers give the same records as 1).

### `five_numbers`, `summarize` and `summary_lines`

**Purpose:** the summary per strategy (and `ALL` when there are several), over the **whole**
exercises file, not only this run's records.

**Per strategy:**

| line | meaning |
|---|---|
| `N exercises, U unusable` | unusable: the original code failed its tests in the sandbox (`quality.k_cov` is `None`), so nothing was measured |
| `some probe passes: F/usable (%)` | usable exercises where at least one probe scores 1.0: their reward accepts a one-line shortcut |
| `Q_raw min p25 median p75 max (n tasks)` | quartiles over the tasks where `Q_raw` was measured (not tasks without mutants) |
| `Q_rel ...` | the same for `Q_rel`; only printed when some records have it (`--full-suite`) |
| `surviving operators` | all surviving mutants, by operator, most frequent first, with their share |

**Why unusable exercises are left out of the probe percentage:** if the original code fails in
the sandbox, every probe "fails" too, for the wrong reason. Counting such a task as "not fooled"
would make the tests look better than they are.

**Why "inclusive" quartiles:** the same choice as `compare_strategies.py`: they stay between the
smallest and the largest value even for small samples.

**Tests:** `test_five_numbers`, `test_summarize_pools_per_strategy_and_all`,
`test_fast_records_have_no_q_rel_line`, `test_a_single_strategy_has_no_all_row`.

### `main`

**Options:** `--workers` (4), `--limit` (no limit), `--max-n` (10 mutants), `--full-suite` (audit:
adds `k_full` and `Q_rel`), `--tasks`, `--out`, `--errors`, `--summary-only` (print the summary of
`--out`, run nothing).

**Logic:** read the tasks, the done ids, the to-do list in sha256 order (cut at `--limit`); print
what will be done; `run`; print how many records were written and failed; print the summary of
the whole output file.

**Tests:** `test_main_builds_every_exercise_once`, `test_summary_only_runs_nothing`,
`test_missing_task_file`.

## 3. Worked example (toy repo `minicalc`)

`data/tasks.jsonl` holds the two toy tasks of the earlier docs: `mean` (well tested) and `clamp`
(only tested inside its bounds).

```
python3 exercises.py --workers 1
```

```
2 tasks: 0 already done, 2 to do now, 1 worker(s)
[   1/2] toy__minicalc:minicalc/stats.py:mean@L3  probes 0/5  Q_raw 0.8571  (6.5 tasks/min, ~0h00m left)
[   2/2] toy__minicalc:minicalc/bounds.py:clamp@L3  probes 1/6  Q_raw 0.4  (5.3 tasks/min, ~0h00m left)
-> 2 records written to data/exercises.jsonl, 0 failed

summary of data/exercises.jsonl:
function_body: 2 exercises, 0 unusable (the original code fails in the sandbox)
  some probe passes: 1/2 (50.0 %)
  Q_raw  min 0.40  p25 0.51  median 0.63  p75 0.74  max 0.86   (2 tasks)
  surviving operators: delete_stmt 4 (57 %), return_none 2 (29 %), constant 1 (14 %)
```

Step by step:

1. **To do:** no exercise file yet, so both tasks, in sha256 order of their ids (`mean` first
   here).
2. **`mean`:** 5 probes (no `typed_default`: no annotation, no obvious return type), all 0; 7
   mutants, 6 killed (see `docs/mutants_explained.md`). The record is appended at once.
3. **`clamp`:** 6 probes, `first_arg` (`return x`) passes; 10 mutants (exactly `MAX_N`), 4
   killed.
4. **Summary:** one of the two exercises is fooled by a probe; `Q_raw` is 0.40 and 0.86 (with two
   values, the inclusive quartiles interpolate between them); the survivors are `clamp`'s 6 (4
   deletions, 2 `return None`) and `mean`'s message constant.

**Run again:** `2 tasks: 2 already done, 0 to do now`, nothing is run, the file is unchanged, and the
summary is printed again.

**With `--full-suite`**, each line also shows `Q_rel 1.0`, and the summary has a `Q_rel` line:
1.00 for both, since `T_f` already contains every test that executes these holes.

**On real tasks** (first version, the equivalent of `--full-suite --max-n 20`; `--limit 16
--workers 8`, into a scratch file): 16 tasks of 12 repos in 5 minutes, 0 failures. One exercise is fooled by a probe (the `ida-mcp` task); `Q_raw` median 0.79
(0.38 to 1.00). `Q_rel` went below 1 for the first time, at 0.91 on CoreCoder's
`_validate_session_title`: one mutant the covering tests missed was killed by another test of the
suite.

## 4. Check your understanding

**Q1.** The run is killed while it writes the 200th record. What happens at the next start?
**A1.** `done_ids` finds that the file does not end with a line break, drops the half line
(with a warning), and reads the 199 complete records. The 200th task is not among the done ids, so
it is computed again with the others still to do. No broken line is ever left in the middle of
the file.

**Q2.** Why are the tasks processed in sha256 order of their ids instead of the order of
`data/tasks.jsonl`?
**A2.** The task file is grouped by repo. A partial run (stopped early, or `--limit`) would then
only cover the first repos, and its summary would describe them, not the corpus. The sha256 order
mixes the repos in a fixed way, so every prefix of the run is a fair sample.

**Q3.** A task fails because its repo env is missing. Why is it written to
`data/debug/exercises_errors.jsonl` and not to `data/exercises.jsonl`?
**A3.** Anything in `data/exercises.jsonl` counts as done and would never be retried. The failure is
a problem of the setup, not a property of the task; once the env is rebuilt, the next run must try
the task again, and it does because its id is not in the exercises file.

**Q4.** Why do exercises whose original code fails in the sandbox not count in "some probe passes"?
**A4.** In such a task every answer scores 0, the probes included, but not because the tests caught
them. Counting it as "not fooled" would make the corpus look better tested than it is; the summary
reports it as unusable instead.

**Q5.** Why can the default mode skip the full-suite runs without losing much information?
**A5.** `T_f` is every stable test that executes a line of the hole. A test outside it never
runs the hole, so a mutation there cannot change its outcome: the whole suite kills (almost) only
what `T_f` kills, and `Q_rel = k_cov / k_full` is (almost) always 1. It was 1.0 on 27 of 28 real
tasks. The exceptions come from effects coverage does not see (state shared between tests, a
generator that is never iterated), and an audit with `--full-suite` can still measure them.
