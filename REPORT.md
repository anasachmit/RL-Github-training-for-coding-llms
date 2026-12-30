# Mining verifiable, ranked RL exercises from GitHub: approach, comparison and results

> The [README](README.md) is the two-minute overview. This report explains each design choice,
> compares it with the alternatives, and gives the complete results of the December 2026 pilot.
> Every number comes from [`pipeline/docs/figures/pilot_numbers.json`](pipeline/docs/figures/pilot_numbers.json),
> rebuilt by [`make_figures.py`](pipeline/make_figures.py) from the pipeline's outputs.

## Summary

- **Goal.** Build RL post-training tasks for small code models automatically, from real
  repositories, with a reward that can be checked by execution. Then find out how far that reward
  can be trusted, exercise by exercise, before spending GPU time on it.
- **Approach.** Cut a function body out of a real file and use the repo's own tests as the reward.
  Keep the hole only if those tests fail when the body is `pass`. Then rank each exercise with
  three signals: probes (lazy fake answers), a mutation score, and a differential oracle built
  from the calls the tests really make.
- **Scale so far.** 300 repositories screened, 126 kept, 12 extracted: 544 exercises.
- **Pilot.** Qwen2.5-Coder 1.5B and 3B base models, 8 samples per exercise.
  - 26 % / 34 % of the exercises are learnable for GRPO (0 < pass rate < 1).
  - 38 % / 34 % of the rewarded answers are wrong on inputs the tests used. A manual audit
    confirms 38 of 40 as real bugs.
  - Probe-fooled exercises are 18 % of the exercises the oracle can judge, but they produce 71 % /
    58 % of the wrong rewards.

## 1. The problem

An RL exercise for a code model needs four things:

1. **Real code and a realistic context**, so that what is learned transfers to real work.
2. **An automatic check** that runs the answer, so that the reward is verifiable.
3. **A difficulty the model can reach**: GRPO compares the samples of one prompt, and an
   exercise that every sample passes, or every sample fails, has zero advantage.
4. **A reward that measures the intent.** A policy optimises the reward it is given. If the check
   can be passed without solving the task, the model learns the shortcut.

Real repositories bring 1 and 2 for free: real code, and tests that run it. But tests are written
to catch regressions, not to grade answers. They often execute a function without checking what it
returns, or check one case out of many. So point 4 is the hard part, and it varies exercise by
exercise. This project automates the creation of exercises and **measures point 4 for each one**.

## 2. The approach, step by step

### 2.1 Repositories (`corpus.py`)

GitHub search for recent Python repositories (created after 2025-01-01, after the base model's
training cutoff, so that it cannot have memorised them) with a permissive licence. Each candidate
is cloned at a pinned commit and installed in its own environment with `uv`. Its test suite is run
several times, and only the tests that pass every time are kept: a flaky test would make a flaky
reward. A date split holds out the newest repositories as a test set.

| Repositories | Count |
|---|---|
| found by the search | 300 |
| rejected: heavy ML dependencies (torch...) | 58 |
| rejected: install failed | 54 |
| rejected: too few stable tests | 47 |
| rejected: test suite slower than the limit | 8 |
| rejected: too many packages | 6 |
| rejected: other | 1 |
| **kept** (101 train / 25 test) | **126** |

### 2.2 Exercises (`holes.py`, `extract.py`)

For each kept repository:

1. **Per-test coverage** (coverage.py contexts): which test executes which line.
2. **Candidate holes**: function bodies after the docstring (other strategies, such as a block or
   a statement span, exist but were not used in the pilot), with length filters.
3. **Covering tests** `T_f`: the stable tests that execute at least one line of the hole.
4. **The `pass` check**: the hole is replaced by `pass` and `T_f` is run. The hole is kept only if
   `T_f` passes on the original code and **fails on `pass`**. A test that runs a line is not
   necessarily a test that checks it.

![From GitHub search to verified, ranked exercises](pipeline/docs/figures/funnel.svg)

| Holes in the 12 extracted repositories | Count |
|---|---|
| candidate holes (function bodies) | 4 046 |
| too short / too long | 739 / 488 |
| no stable test executes them | 876 |
| **covered by at least one test** | **1 943** |
| checked with the `pass` stub (the check stops once a repo has 50 kept) | 682 |
| rejected: the tests still pass with `pass` | 105 |
| rejected: too many covering tests / unresolvable test ids | 28 / 5 |
| **kept** (408 train / 136 test) | **544** |

The pilot exercises are function bodies with a median of 10 lines (at most 40). They have a median
of 6 covering tests, which run in 0.8 s.

### 2.3 The reward (`reward.py`, `sandbox.py`)

The answer is written into the hole of a **temporary copy** of the repository. The covering tests
are run there, and the reward is 1.0 only if **every** covering test reports its setup, call and
teardown as "passed" in pytest's report log, and the session finished. Anything else gives 0.0: a
parse error, a failure, a missing or cut-off report, a time limit, or a sandbox violation.

Each rule exists because the simpler version failed (section 3.2):

- the per-test report, never the exit code;
- the copy put first on `PYTHONPATH`, plus a plugin that rejects any import of the original file;
- execution through a sandbox: a launcher process in its own session, with memory, process and
  file-size limits, and the whole process group killed at the end.

### 2.4 Ranking signals (`probes.py`, `mutants.py`, `exercises.py`, `oracle.py`)

| Signal | What is computed | Cost per exercise | What it tells |
|---|---|---|---|
| **Probes** | the reward of six lazy answers: `return None`, a typed default, `return <first argument>`, `raise NotImplementedError`, `return True`, `return False` | 6 reward runs | whether a free exploit exists |
| **Mutation score `Q_raw`** | up to 10 small mutations of the original body (constant, arithmetic or comparison operator, boolean, `not`, `return None`, deleted statement); `Q_raw` = the share the tests catch | up to 10 reward runs | how much of the function's behaviour the tests pin down |
| **Oracle validity** | the calls the tests make to the function are recorded (arguments, result, arguments after the call), replayed on the original to drop unstable ones, then replayed on `pass` | 1 test run + 2 replays | whether the oracle can judge this exercise at all (it must tell `pass` from the original) |
| **Differential oracle** | each answer is replayed on the recorded calls and compared with the original | 1 replay per answer | whether a rewarded answer is wrong on inputs the tests used |

Distribution of the signals over the 544 exercises:

- **Probes:** 75 exercises (13.8 %) are fooled by at least one probe. By probe: `return <first
  argument>` 44, typed default 40, `return True` 11, `return False` 5, `return None` 1,
  `raise NotImplementedError` 1.
- **Mutation score:** median `Q_raw` 0.70 (quartiles 0.50 / 0.70 / 0.90). The mutants the tests
  miss most often change a constant (699) or delete a statement (475), ahead of boolean swaps
  (190), `return None` (184) and flipped comparisons (129).
- **Oracle:** valid for 373 exercises. For the others, no recorded call survived the stability
  replay (138), or `pass` agrees with the original on every recorded call (33), typically a
  function whose only effect is a file or a global.

### 2.5 Pilot protocol (`make_prompts.py`, `kaggle/generate.ipynb`, `score_completions.py`)

| | |
|---|---|
| models | Qwen2.5-Coder-1.5B and Qwen2.5-Coder-3B, **base** models |
| prompt | fill-in-the-middle: the file around the hole within a token window, the model's FIM tokens; optional comment above the hole, drawn from a fixed set |
| sampling | vLLM on a Kaggle T4, 8 samples per exercise, temperature 1.0, top-p 1.0, at most 768 tokens |
| answer | `extract_body`: cut at stop tokens, at a repeat of the code around the hole, and at the first dedent; re-indent to the hole |
| scoring | each distinct answer: sandboxed reward (time limit 5x the tests' runtime, at least 60 s) and differential oracle |
| metrics | `p_hat` per exercise (mean reward of its 8 samples), learnable share (0 < `p_hat` < 1), false-positive rate P(oracle disagrees \| reward = 1) on oracle-valid exercises |

## 3. How it compares

### 3.1 With other ways of building RL tasks for code

| | Competitive programming sets (e.g. DeepCoder, AceCoder) | Repository-level agentic environments (e.g. SWE-Gym, SWE-smith, R2E-Gym) | Repository completion benchmarks (e.g. RepoBench) | **This project** |
|---|---|---|---|---|
| task | write a program from a statement | fix an issue or a bug in a whole repository, as a multi-turn agent | complete the next line(s) of a file | fill a function body in a real file |
| code and context | synthetic, self-contained | real repositories | real repositories | real repositories |
| check | test cases, curated or generated | the repository's tests | comparison with the reference text (no execution) | the repository's own tests, in a sandboxed copy, after a `pass` check |
| infrastructure | run small programs | a container per repository or task, long rollouts | none | one virtual environment per repository, no container, CPU only |
| natural model size | any | usually large agents | any | small models (0.5B-7B) on one GPU |
| reward trust measured per task | no | no | not applicable | **yes**: probes, mutation score, differential oracle |

What this choice gains:

- real code with a cheap, executable check that fits small models;
- a task that maps directly onto the fill-in-the-middle pretraining of code models;
- a measured trust level for every exercise.

What it gives up:

- holes are narrower than agentic repository tasks: no navigation, no multi-file edits;
- the tests are the specification, so the hole's intent is only as clear as its tests and
  docstring;
- recent repositories limit memorisation but do not rule it out.

### 3.2 With the naive design choices it replaces

Each row is a simpler design that was tried or measured, and what went wrong with it.

| Naive choice | Measured consequence | Choice made |
|---|---|---|
| reward = pytest's exit code | `os._exit(0)` in the answer gives exit code 0 on every one of the 24 self-check tasks (2 per repository); an exit-code reward would pay 1.0 for it | per-test report log, finished session required |
| run the tests in the original checkout | the repositories are installed in editable mode: on `src/` layouts, the tests imported the original file, and `pass` scored 1 | temporary copy first on `PYTHONPATH`, plus an import guard |
| keep every hole a test executes | of the 682 holes checked, 105 (15 %) have tests that still pass with `pass`: `pass` would earn the reward | the `pass` check |
| treat reward = 1 as correct | 38 % (1.5B) and 34 % (3B) of rewarded answers are wrong on the tests' own inputs | the differential oracle; ranking before training |
| no ranking of exercises | the 18 % of oracle-valid exercises that a probe fools produce 71 % / 58 % of the wrong rewards | probes (and the mutation score, section 3.4) |
| chat prompts for a base model | in a 20-exercise trial with the 1.5B base model, 38 % of chat answers had no usable code (the model continued a fake conversation) and 61 % were cut at the token limit, against 3 % and 23 % with FIM | FIM prompts for base models; chat only for instruct models |
| run answers as children of the scorer, without limits | an answer with an endless `append` loop grew to 11 GB, and the kernel's out-of-memory kill took the whole WSL VM down | sandbox: launcher in its own session, resource limits, process-group kill |
| resume scoring by (exercise, sample) id | the rollouts of a 20-exercise trial were silently reused in the full run | each rollout stores the hash of its completion; a mismatch stops the run |

### 3.3 Two model sizes

![Share of exercises where GRPO gets a learning signal](pipeline/docs/figures/learnability.svg)

| | 1.5B | 3B |
|---|---|---|
| mean reward | 0.106 | 0.137 |
| exercises solved at least once | 148 | 191 |
| learnable exercises (0 < `p_hat` < 1) | 143 (26.3 %) | 186 (34.2 %) |
| never solved / always solved | 396 / 5 | 353 / 5 |
| learnable, 1-3 / 4-7 / 8-15 / 16+ lines | 47 / 38 / 26 / 11 % | 47 / 50 / 37 / 14 % |
| answers cut at the token limit | 20.8 % | 22.8 % |
| answers with no usable code | 6.8 % | 4.2 % |

The two models share 125 learnable exercises; 61 are learnable only for the 3B, and 18 only for
the 1.5B. The 3B has a higher pass rate on 115 exercises and a lower one on 52. Its gain is in
4-15 line holes. Holes of 16 lines or more stay out of reach for both, which makes the hole size a
usable difficulty knob.

![Pass rate per exercise over 8 samples](pipeline/docs/figures/p_hat.svg)

Most exercises are never solved by these small base models (73 % and 65 %). This is the usual
regime for RL on small models: training would start from the learnable band and widen it.

### 3.4 Ranking signals compared

Which signal, computed before any training, best predicts that the reward will be wrong?

![Rewarded answers that the oracle shows wrong](pipeline/docs/figures/false_positives.svg)

![Rewarded but wrong, by mutation score](pipeline/docs/figures/fpr_by_mutation.svg)

| False-positive rate | 1.5B | 3B |
|---|---|---|
| all oracle-valid exercises | 38.3 % (138 / 360) | 34.3 % (158 / 461) |
| a probe fools the tests | **49.7 %** (98 / 197) | **42.0 %** (92 / 219) |
| no probe fools the tests | 24.5 % (40 / 163) | 27.3 % (66 / 242) |
| `Q_raw` Q1 (<= 0.50) | 46.9 % (90 / 192) | 39.6 % (91 / 230) |
| `Q_raw` Q2 (0.50-0.70) | 25.8 % (23 / 89) | 31.4 % (33 / 105) |
| `Q_raw` Q3 (0.70-0.86) | 35.5 % (11 / 31) | 25.0 % (14 / 56) |
| `Q_raw` Q4 (> 0.86) | 29.2 % (14 / 48) | 28.6 % (20 / 70) |

Probe status and mutation score together (1.5B; disagreements / rewarded answers with a verdict):

| | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| no probe fools the tests | 26 % (18/69) | 18 % (6/33) | 24 % (5/21) | 28 % (11/40) |
| a probe fools the tests | 59 % (72/123) | 30 % (17/56) | 60 % (6/10) | 38 % (3/8) |

The same table for the 3B:

| | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| no probe fools the tests | 27 % (25/92) | 29 % (14/48) | 22 % (9/40) | 29 % (18/62) |
| a probe fools the tests | 48 % (66/138) | 33 % (19/57) | 31 % (5/16) | 25 % (2/8) |

Reading:

- **The probes are the stronger signal.** They are binary, they cost 6 reward runs, and they
  double the rate in both models.
- **The mutation score separates only its bottom quartile.** Q2 to Q4 are flat at 25-35 %. With at
  most 10 mutants per exercise, `Q_raw` moves in coarse steps.
- **The two signals overlap.** Probe-fooled exercises sit mostly in Q1 (123 and 138 of their
  rewarded answers), where the rate peaks. Among exercises no probe fools, `Q_raw` predicts almost
  nothing (18-29 % in every quartile). The cells with a probe in Q3 and Q4 have 8 to 16 answers,
  too few to read.
- **For training, a probe filter is cheap and effective.** Dropping probe-fooled exercises would
  lower the false-positive rate from 38.3 % to 24.5 % (1.5B) and from 34.3 % to 27.3 % (3B). The
  price is about half of the rewarded answers: the weak tests of these exercises reward correct
  answers too. Repairing those exercises (stronger tests, or the oracle as an extra reward term)
  may be worth more than dropping them.

## 4. Further results

### 4.1 Is the oracle right? A manual audit

40 of the 138 disagreements of the 1.5B, stratified by probe status x `Q_raw` quartile, were read
one by one ([full audit](pipeline/docs/oracle_audit.md)):

| Class | Count |
|---|---|
| real bug: wrong on an input the tests used | 38 |
| different but equivalent (`OrderedDict` vs `dict`, `300` vs `300.0`) | 2 |
| oracle artifact (unstable call, pickling, side effect) | 0 |

The bugs the tests let through fall into a few kinds:

- **Strings and formatting:** labels, Markdown, HTML. The tests check that something is
  produced, not what.
- **Fallback branches:** `None` handling, defaults, the "nothing to do" case.
- **Side effects on the arguments,** which only the oracle compares.

Only 9 of the 138 disagreements show the same repr on both sides, the signature of the equivalent
cases. Even if all 9 were harmless, the rate would be 35.8 % instead of 38.3 %.

The rate is also high in every hole size bucket: 34-44 % for the 1.5B and 29-45 % for the 3B. For
the 3B it rises with the hole size (29 % for 1-3 lines, 45 % for 16+).

### 4.2 Why answers have no usable code

Answers that `extract_body` cannot turn into a body score 0 without running a test. Causes:

| Cause | 1.5B, stopped | 1.5B, cut at the limit | 3B, stopped | 3B, cut at the limit |
|---|---|---|---|---|
| only comments (`# TODO: implement`...) | 113 | 1 | 28 | 0 |
| syntax error | 54 | 78 | 34 | 73 |
| unfinished (open bracket, string or block) | 17 | 7 | 13 | 7 |
| empty | 11 | 0 | 23 | 0 |
| only an echo of the prompt | 8 | 0 | 3 | 0 |
| not Python (prose, another language) | 3 | 2 | 0 | 0 |
| **total** | 206 of 3 448 | 88 of 904 | 101 of 3 360 | 80 of 992 |

The 1.5B often writes a comment where the code should be. The comment above the hole, used to vary
the prompts, seems to invite it. The 3B does so four times less.

### 4.3 A held-out set inside each exercise

Every recorded call keeps the ids of the tests that made it. 128 of the oracle-valid exercises have
calls from at least 2 test files, and 104 of them have 2 or more files that each make a call no
other file makes. Those calls can be split by file: one part for the reward, the other kept to
check after training whether the model learned the function or only the reward's tests.

### 4.4 Cost

All ranking work is CPU-only. On a 16-core WSL machine with 8 workers:

| Step | Time for 544 exercises |
|---|---|
| probes and mutation score (up to 17 reward runs per exercise) | about 1 hour (8.8 exercises per minute) |
| oracle recording, with stability and `pass` replays | 5 minutes |
| scoring 8 samples per exercise with reward and oracle | 20 minutes (8 workers) to 36 minutes (4 workers) |

## 5. Threats to validity

- **Scale.** 544 exercises from 12 repositories, function bodies only, two models of one family,
  one sampling setting. Repository-level effects are large: a few repositories with weak tests
  weigh a lot.
- **The oracle sees only inputs the tests used.** It measures what the tests miss on those inputs,
  not correctness in general, so the true rate of wrong rewards is at least what it reports. It
  judges 373 of the 544 exercises.
- **The audit covers 40 cases of one model**, read by the author.
- **Memorisation.** Repositories created after the models' training cutoff limit it, but code
  copied from older projects may still be known.
- **The sandbox** stops accidents (loops, memory, fork bombs, signals), not a deliberate attacker.

## 6. Next steps

1. Extract the remaining 114 repositories, adding the block and statement-span strategies.
2. Train with GRPO on one GPU (TRL, LoRA). Use the tests as the reward, track the oracle's
   false-positive rate during training, and compare three task pools at equal compute: all
   exercises, probe-filtered, and oracle-augmented reward.
3. Use the per-file split of recorded calls as a held-out check of what the model learned.
4. Use the hole size as a curriculum knob, keeping the model near a 50 % pass rate.

## Reproducing

The commands are in the [README](README.md#quick-start). To rebuild the numbers and figures of this
report from the pipeline's outputs:

```bash
cd ~/run                                        # the folder that holds data/
python /path/to/repo/pipeline/make_figures.py   # -> pipeline/docs/figures/pilot_numbers.json and *.svg
```
