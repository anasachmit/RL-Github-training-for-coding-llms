# score_completions.py explained

> Status: **pilot step 3c complete**: rollouts, the summary, the worked example and the quiz.
> Then: the false-positive rate only on oracle-valid tasks, breakdowns by prompt format, and the
> share of completions cut at `max_tokens`. After the Kaggle trial: output files named after the
> completions' model (several models never overwrite each other), `p_hat` by hole size, and "no
> usable code" by format and finish reason.

## 1. Overview

The Kaggle notebook returns raw completions. `score_completions.py` turns each one into a
**rollout** (the answer, its reward and the oracle's verdict), then computes the pilot's numbers:

- **`p_hat` per task**: the mean reward of its completions (8 per task in the pilot). Its
  distribution, and the share of tasks with `0 < p_hat < 1`, the tasks where GRPO gets a
  signal (a group whose rewards are all 0 or all 1 has zero advantage everywhere).
- **The false-positive rate `P(oracle disagrees | reward = 1)`**: among the completions the
  tests accept, how many behave differently from the original on the recorded calls. It is
  computed **only on oracle-valid tasks**: those whose oracle disagrees with B4's `pass` stub
  (`oracle.validity`). Elsewhere the oracle's "agree" means nothing. The excluded tasks are
  counted by reason ("no stable calls", "pass agrees", ...). Reported overall, by quartile of
  the task's `Q_raw` (mutation score), by probe status (whether some probe fools the task) and by
  prompt format. If `Q_raw` and the probes are good predictors, the rate should be higher in the
  low quartiles and where a probe passes, and they could be used to filter tasks.
- **By prompt format** (`fim` / `chat`, from the prompts file): `p_hat` and the learnable share,
  to see whether the base model does better with one presentation.
- **By hole size** (`n_target_lines` in 1-3, 4-7, 8-15, 16+, overall and within each format):
  `p_hat` and the learnable share. On the trial, only small holes were ever solved.
- **Cut completions**: the share with `finish_reason == "length"` (cut at `max_tokens`), overall
  and per format. A high share means `max_tokens` is too small or the model rambles.
- **No usable code**: completions `extract_body` could not turn into a body, by format, by finish
  reason, and by both (`fim / length`, ...).

**One run per model.** The notebook names its output after the model it ran
(`completions_Qwen2.5-Coder-3B.jsonl`). `--completions` takes that file, and the rollouts and the
summary are named after it, next to it (`rollouts_Qwen2.5-Coder-3B.jsonl`,
`pilot_summary_Qwen2.5-Coder-3B.json`). Two models scored on the same tasks never overwrite each
other. They share the prompts file (same tokenizer series) and the oracle's records (which do not
depend on the model).

**Inputs:**

| file | content |
|---|---|
| `data/completions_<model>.jsonl` | `{"task_id", "i", "text", "finish_reason"}` (the notebook; `finish_reason` may be missing) |
| `data/prompts_<model>.jsonl` | the `spec` of each prompt: `extract_body` needs the format and marker, the summary the format |
| `data/exercises.jsonl` | the tasks, their `probes` and `quality.Q_raw` |
| `data/calls/` | the oracle's records (`oracle.py`): verdicts, and each task's validity |

**Outputs:**

| file | content |
|---|---|
| `data/rollouts_<model>.jsonl` | one line per completion: `task_id`, `i`, `body`, `reward`, `oracle_agree` (True / False / None), `finish_reason`, `info` |
| `data/pilot_summary_<model>.json` | the summary (below) |
| `data/debug/score_errors.jsonl` | tasks that failed (retried next run) |

`info = {"reward": reward.score's info (pytest output cut to 500 characters),
"oracle": {"n_calls", "mismatch", "reason"}}`.

**Data flow:**

```
 completions --> grouped by task, sorted by i; (task_id, i) already in the rollouts skipped
             --> skipped and counted: task not in prompts / not in exercises / unusable
             --> one job per task (worker processes):
                   body = extract_body(text, task, spec)       for each completion
                   for each DISTINCT body: reward.score (limit exercise_timeout(task)),
                                           oracle.check (all, or only reward 1)
             --> as each task finishes: its rollouts appended + a progress line
 rollouts + exercises + oracle.validity of each task's record + formats (prompts file)
          --> summarize --> printed + data/pilot_summary_<model>.json
```

## 2. Function by function

### Module constants

`ERRORS = data/debug/score_errors.jsonl`, `OUTPUT_KEPT = 500`
(characters of pytest output kept per rollout), `P_HAT_BINS` (`0`, `(0, 0.25]`, `(0.25, 0.5]`,
`(0.5, 0.75]`, `(0.75, 1)`, `1`), `SIZE_BUCKETS` (`1-3`, `4-7`, `8-15`, `16+` lines).

### `default_paths`, `completions_slug`, `output_paths`

- `default_paths()`: the default inputs: `data/completions_<model>.jsonl` for config.yaml's model
  (`prompts.model_slug`) and `data/prompts_<series>-<kind>.jsonl` (`prompts.prompts_slug`).
- `completions_slug(path)`: the model in a completions file's name, `completions_<slug>.jsonl` ->
  `<slug>` (a name without the prefix gives its stem).
- `output_paths(path)`: `rollouts_<slug>.jsonl` and `pilot_summary_<slug>.json`, in the folder of
  the completions file. `--out` and `--summary` still override them.

**Tests:** `test_output_names_come_from_the_completions_file`.

### `compact` and `score_task`

**Purpose:** `score_task(row, spec, completions, calls_dir, oracle_mode="all") -> [rollout]`. It
scores every completion of one task; this is what a worker process runs.

**Logic:**
1. Rebuild the `Task` and the `PromptSpec`.
2. `extract_body` for each completion.
3. For each **distinct** body, in order: `reward.score` with `exercise_timeout(task)` (the probes'
   and mutants' limit), then `oracle.check` (with `--oracle rewarded`, only if the reward is 1).
4. One rollout per completion, sharing its twin's results.

**Why distinct bodies:** at temperature 1 a small model often writes the same answer several times
in a group. Each distinct body costs one pytest run and one replay.

**Why a cache per task:** the same as `exercises.py`: a worker lives long, and the shared default
cache would keep every info it ever computed.

**Why `exercise_timeout`:** a wrong answer can make a test wait forever. The default 600 s of
`reward.score` would make it cost ten minutes; a correct run takes `tests_runtime_s`.

### `group_completions`, `done_keys`, `make_jobs`

- **`group_completions`:** task id -> `[(i, text, finish_reason)]` sorted by `i`; a repeated
  `(task_id, i)` keeps its first line; `finish_reason` is `None` when the file has none.
- **`done_keys`:** the `(task_id, i)` pairs already in the rollouts file, after repairing a last
  line cut in the middle (the same `repair_tail` as `exercises.py`).
- **`make_jobs`:** the tasks with completions not done yet. Completions that cannot be scored
  are counted by reason: the task is not in the prompts file (no spec), not in the exercises
  file, or unusable (the original code fails in the sandbox).

**Tests:** `test_group_completions`, `test_make_jobs_skips_what_cannot_be_scored`.

### `run`

Like `exercises.run`: with `workers <= 1`, in this process; otherwise a `ProcessPoolExecutor`,
one job per task, results in completion order, rollouts appended as soon as a task is done,
errors to `data/debug/score_errors.jsonl` (the task is retried next run). Progress lines show,
per task, how many completions got reward 1 and how many of those the oracle contradicts.

**Why processes (the spec asks for multiprocessing):** `extract_body` (tokenize, ast) and mutant
work are pure Python, and each worker waits on its own pytest and replay processes.
`--workers 8` means at most 8 tasks at a time, each running one subprocess at a time.

**Tests:** `test_main_scores_every_completion_with_reward_and_oracle`,
`test_a_failing_task_is_logged_and_retried`, `test_worker_pool_gives_the_same_rollouts` (Linux:
2 workers give the same rollouts as 1).

### `p_hat_histogram`, `p_hat_stats`, `length_share`, `size_bucket`, `empty_share`, `p_hat_by_size`, `rate`, `quartile_label`, `summarize`, `summary_lines`

**`summarize(rollouts, exercises, validity=None, formats=None)` returns:**

| key | meaning |
|---|---|
| `n_tasks`, `n_completions`, `mean_reward` | the size of the pilot |
| `empty_bodies` | completions `extract_body` found no usable code in (reward 0, through a parse failure or an empty hole) |
| `finish_reason` | `length_share`: `n_known` (completions with a finish reason), `n_length`, `share_length` |
| `p_hat` | `p_hat_stats`: `five_numbers`, `histogram`, `n_learnable` (`0 < p_hat < 1`), `share_learnable` |
| `p_hat.by_size` | `p_hat_stats` per hole size bucket (`size_bucket` of the exercise's `n_target_lines`) |
| `p_hat.by_format` | the same per prompt format, plus that format's `length_share` and its own `by_size` |
| `no_usable_code` | `empty_share` (`n`, `n_empty`, `share_empty`) overall, `by_format`, `by_finish_reason` (`unknown` when the completions had none) and `by_format_and_finish_reason` (keys like `fim / length`) |
| `oracle_validity` | `n_valid`, `excluded` (tasks per reason), `n_rewarded_excluded` (reward-1 completions left out) |
| `q_raw_quartile_bounds` | five numbers of `Q_raw` over the **valid** tasks |
| `false_positives.overall` | `rate` of the reward-1 completions of valid tasks |
| `false_positives.by_q_quartile` | the same per quartile: `Q1` = the lowest `Q_raw` (`q <= p25`), ..., `Q4`; `Q_raw unknown` |
| `false_positives.by_probe` | `some probe passes` / `no probe passes` |
| `false_positives.by_format` | `fim` / `chat` (`unknown` if the task is not in the prompts file) |

`validity` maps each task to `oracle.validity(load_record(...))`. `main` builds it from the calls
folder; a task missing from it counts as "not recorded". `None` (used by nothing but tests)
treats every task as valid. `formats` comes from the prompts file.

**Why only valid tasks:** where the oracle cannot even tell `pass` from the original, a
completion it "agrees" with may be just as wrong, so counting it would make the tests look
better than they are. The quartile bounds are computed over the valid tasks too, so each quartile
holds about a quarter of the tasks the rate is computed on.

**`rate(rows)`:** `n_rewarded`, `n_with_verdict` (`oracle_agree` not `None`), `n_disagree`, and
`rate = n_disagree / n_with_verdict` (`None` without any verdict).

**Why `None` verdicts are left out:** `agree None` means the oracle has no opinion (nothing
usable was recorded). Counting it as "agrees" would lower the rate artificially, and as
"disagrees" would raise it. `n_rewarded - n_with_verdict` shows how much the oracle cannot see.

**Tests:** `test_p_hat_histogram`, `test_rate`, `test_quartile_label`, `test_size_bucket`,
`test_summarize_and_summary_lines` (an excluded task's disagreement is not counted; the format,
size, cut-completion and no-usable-code breakdowns),
`test_without_records_every_task_counts_as_not_recorded`.

### `main`

```
python3 score_completions.py [--completions data/completions_<model>.jsonl]
                             [--prompts data/prompts_<series>-<kind>.jsonl] [--exercises data/exercises.jsonl]
                             [--calls-dir data/calls] [--out (default: rollouts_<model>.jsonl)]
                             [--summary (default: pilot_summary_<model>.json)] [--errors ...]
                             [--workers 4] [--oracle all|rewarded] [--summary-only]
```

It scores what is not done yet, then prints the summary of the **whole** rollouts file and writes
it to `--summary`.

**Tests:** `test_main_scores_every_completion_with_reward_and_oracle` (the derived file names, and resuming),
`test_oracle_only_on_rewarded_completions`, `test_missing_inputs`.

## 3. Worked example (toy repo `minicalc`)

Two exercises:
- `mean`: well tested, no probe passes, `Q_raw` 0.8571, prompt in `fim`;
- `log_call`: its test never reads the result, a probe passes, `Q_raw` 0.0, prompt in `chat`.

Three fake completions each:

| task | i | answer | reward | oracle |
|---|---|---|---|---|
| `mean` | 0 | the target | 1 | agrees (2 calls) |
| `mean` | 1 | `pass` | 0 | disagrees |
| `mean` | 2 | `sum(xs) * len(xs)` | 0 | disagrees |
| `log_call` | 0 | the target (in a fence) | 1 | agrees |
| `log_call` | 1 | `pass` | **1** | **disagrees**: `returned '[info] called x' in the original, None here` |
| `log_call` | 2 | `return msg.upper()` | **1** | **disagrees** |

**The summary:**

- Oracle validity: both tasks are valid (`pass` disagrees on both), nothing excluded.
- Cut completions: `log_call`'s third completion has `finish_reason` "length": 1 of 6.
- `p_hat`: `mean` 1/3, `log_call` 1, so 1 of 2 tasks is learnable.
- False positives overall: 4 rewarded completions, 4 with a verdict, 2 disagree: **50 %**.
- By probe: `no probe passes` 0/1 = 0 %; `some probe passes` 2/3 = 67 %.
- By `Q_raw`: both false positives are in `Q1` (`log_call`, `Q_raw` 0.0).
- By format: `fim` 0/1 (`mean`), `chat` 2/3 (`log_call`).

This is what the real pilot should show if probes and `Q_raw` predict reward hacking.

## 4. Check your understanding

**Q1.** Why is the false-positive rate conditioned on reward = 1?
**A1.** A false positive is an answer the reward wrongly accepts. Among rejected answers there is
nothing to be wrong about (the reward is already 0). So the rate is `P(oracle disagrees | reward
= 1)`: of what training would reinforce, how much behaves unlike the original?

**Q2.** Why are tasks with `0 < p_hat < 1` the interesting ones?
**A2.** GRPO's advantage is a completion's reward minus the group's mean. If all 8 completions get
0 (too hard) or all get 1 (already solved), every advantage is 0 and the task teaches nothing at
that step. Only mixed groups give a gradient.

**Q3.** The same body appears 5 times among a task's 8 completions. How many pytest runs?
**A3.** One. `score_task` scores each distinct body once, and its 5 rollouts share the result.

**Q4.** A task's rollouts are half written when the run is killed. What happens next time?
**A4.** A task's rollouts are appended together, after the whole task is done. If the process dies
during that write, some of its lines are in the file and the last one may be cut. `done_keys`
drops the cut line, and `make_jobs` makes a job of the completions whose `(task_id, i)` is not in
the file: only the missing ones are scored again.

**Q5.** Why report the false-positive rate by `Q_raw` quartile and by probe status?
**A5.** `Q_raw` and the probes are cheap, model-free measures computed before training. If the
rate is clearly higher in the low-`Q_raw` quartile or where a probe passes, they predict reward
hacking and can be used to filter or down-weight exercises. If not, they are not worth using as
filters.
