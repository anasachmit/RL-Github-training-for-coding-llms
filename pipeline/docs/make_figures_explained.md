# make_figures.py explained

> **Reporting.** Turns the pipeline's outputs into the numbers and the five figures of the README
> and REPORT.md, in two steps so that the repository keeps the numbers even though `data/` is not
> versioned.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

The README and REPORT.md show five figures and quote many numbers. They must come from the real outputs,
and they must be rebuildable by someone who only cloned the repository (`data/` and `work/` stay on
the machine that ran the pipeline). So the script has two steps:

1. **`collect`** reads `data/` and writes `docs/figures/pilot_numbers.json`: a small file with only
   the numbers the README uses. It is committed.
2. **`plot`** reads that file and writes `docs/figures/*.svg`. It needs nothing else.

**Inputs of `collect`** (run from the folder that holds `data/`; in WSL `~/repos_for_training`):

| file | written by | used for |
|---|---|---|
| `data/candidates.jsonl`, `data/rejected.jsonl`, `data/repos.jsonl` | `corpus.py` | repos found, rejected (by reason), built (train / test) |
| `data/extract_stats.jsonl` | `extract.py` | the hole funnel of each extracted repo |
| `data/exercises.jsonl` | `exercises.py` | how many tasks a probe fools, the median `Q_raw` |
| `data/pilot_summary_<model>.json` | `score_completions.py` | learnability and false positives, one per model |

**Outputs:** `pilot_numbers.json`, `funnel.svg`, `learnability.svg`, `p_hat.svg`,
`false_positives.svg`, `fpr_by_mutation.svg`, all in `docs/figures/` next to the script.

**Data flow:**

```
 data/*.jsonl + data/pilot_summary_<model>.json
    --> collect: corpus counts, rejection groups, funnel sums, probe/Q_raw, model_numbers per model
    --> docs/figures/pilot_numbers.json                      (committed)
    --> plot: plot_funnel, plot_learnability, plot_p_hat, plot_false_positives, plot_fpr_by_mutation
    --> docs/figures/*.svg                                    (committed)
```

## 2. Function by function

### Constants

`FIGURES` (`docs/figures` next to the script, wherever it is run from), `NUMBERS`
(`pilot_numbers.json`), `SIZES` (the hole size buckets of `score_completions.py`), `PROBES` (the two
probe statuses), and the colours: one blue per model, darker for the bigger one, and orange for the
last stage of the funnel.

### `rejection_group`

**Purpose:** put each `corpus.py` rejection reason into one of six groups for the funnel's note:
heavy ML dependencies, install failed, too few stable tests, suite slower than the limit, too many
packages, other. **Example:** `"only 0 stable passing tests"` -> `"too few stable tests"`.

**Tests:** `test_rejection_group` (one reason of each group).

### `model_size`, `pilot_models`

`model_size("Qwen2.5-Coder-1.5B")` is 1.5 (the number before the final `B`; `inf` if there is
none). `pilot_models(data)` lists the models with a `pilot_summary_<model>.json`, smallest first,
leaving out backups such as `pilot_summary_<model>.with_trial.json`.

**Why smallest first:** the models get their colours in that order, so the bigger model is always
the darker bar, and the order is the same on every figure.

**Tests:** `test_model_size_and_order`.

### `model_numbers`, `collect`

`model_numbers(summary)` keeps, from a pilot summary: tasks, completions, mean reward, learnable
`[k, n]` overall and by hole size, the `p_hat` histogram, oracle-valid tasks and why the others are
excluded, the false-positive rate `[disagree, with a verdict]` overall, by probe status, by `Q_raw`
quartile and by hole size, the quartile bounds of `Q_raw`, answers cut at the token limit, and
answers with no usable code (with their causes). Keys an older summary lacks stay empty. Every rate
is stored as a pair, never as a percentage: the figures print both, and nothing is rounded twice.

`collect(data, models=None)` adds the corpus counts (candidates, rejected by group, built, train /
test), the sums of the extraction funnel over the extracted repos (holes, right length, covered,
checked, kept) with the rejections by reason, and the exercise counts (tasks a probe fools, by
probe; surviving mutants by operator; median and quartiles of `Q_raw`). A missing file is a
`FileNotFoundError` that names it.

**Tests:** `test_model_numbers`, `test_collect` (a handmade `data/` with two models and a backup),
`test_collect_needs_the_data_files`.

### `setup`, `save`, `grouped_bars`, `share`

`setup` selects the `Agg` backend (no screen) and a quiet style: no top or right frame, light
horizontal grid lines only, left-aligned bold titles. Two SVG settings matter:
`svg.fonttype = "none"` keeps text as text (sharp at any zoom, a few KB, searchable on GitHub), and
`svg.hashsalt` makes the internal ids the same on every run. `save` writes without a date, so a
figure whose numbers did not change gives a byte-identical file and no git diff.

`grouped_bars` draws one bar per model in each group, with the percentage (and `k/n` when asked)
on top of the bar, so no reader has to estimate a value from the axis. `share([k, n])` is `k / n`.

### `plot_funnel`, `plot_learnability`, `plot_false_positives`, `plot`

| figure | shows | why it is there |
|---|---|---|
| `funnel.svg` | two horizontal funnels: repositories (found, built, extracted), then the holes of the extracted repos (candidates, right length, covered, checked with the `pass` stub, kept, oracle-valid); the rejection groups in a note | how much filtering a trustworthy task needs: 4 046 candidate holes give 544 tasks |
| `learnability.svg` | the share of tasks with `0 < p_hat < 1`, by hole size and overall, one bar per model | GRPO learns only from tasks with mixed results; the hole size is the obvious difficulty knob |
| `p_hat.svg` | the distribution of `p_hat` over its bins, one bar per model, the learnable band shaded | most tasks are never solved: where the learnable band sits |
| `false_positives.svg` | the share of rewarded answers the oracle shows wrong, with and without a probe that fools the tests, and overall, with `k/n` | the reward is wrong often, and a cheap probe computed before training says where |
| `fpr_by_mutation.svg` | the same rate by `Q_raw` quartile, with the quartile bounds, one bar per model | compares the mutation score with the probes as a predictor (only its bottom quartile stands out) |

`plot(numbers, folder)` writes the five files and returns their paths.

**Tests:** `test_plot_writes_the_five_figures` (titles, model names, a percentage, a `k/n`, the
quartile labels, no date in the file), `test_share`.

### `main`

```
python3 make_figures.py [collect | plot | all] [--data data] [--figures docs/figures] [--models SLUG ...]
```

`all` (the default) collects, then plots. `plot` alone needs only the numbers file, and stops with a
message if it is missing.

**Tests:** `test_main_collects_then_plots`.

## 3. Worked example: the pilot of December 2026

In WSL, from `~/repos_for_training`:

```
python3 /mnt/c/.../pipeline/make_figures.py
numbers -> .../pipeline/docs/figures/pilot_numbers.json (Qwen2.5-Coder-1.5B, Qwen2.5-Coder-3B)
figure -> .../pipeline/docs/figures/funnel.svg
figure -> .../pipeline/docs/figures/learnability.svg
figure -> .../pipeline/docs/figures/p_hat.svg
figure -> .../pipeline/docs/figures/false_positives.svg
figure -> .../pipeline/docs/figures/fpr_by_mutation.svg
```

A part of `pilot_numbers.json`:

```json
"extraction": {"repos": 12, "holes": 4046, "length_ok": 2819, "covered": 1943, "checked": 682, "kept": 544},
"Qwen2.5-Coder-3B": {"learnable": [186, 544], "fpr": [158, 461],
                     "fpr_by_probe": {"no probe passes": [66, 242], "some probe passes": [92, 219]}, ...}
```

Reading the figures:

1. **Funnel.** The biggest losses are holes no test runs (876) and holes too short or too long
   (1 227). The `pass` check examines covered holes in a fixed order and stops once a repo has 50
   kept, which is why only 682 of the 1 943 covered holes were checked: that drop is a budget,
   not a filter. Of the 682 checked, 544 (80 %) have tests that fail on `pass`; the others have
   tests that do not check the result (105), too many covering tests (28) or test ids that do
   not resolve (5).
2. **Learnability.** Small holes (1-3 lines) are learnable for 47 % of tasks with both models;
   the 3B gains on 4-15 line holes (38 -> 50 %, 26 -> 37 %); holes of 16+ lines stay hard (11 %,
   14 %). Overall 26 % (1.5B) and 34 % (3B) of tasks give GRPO a signal.
3. **False positives.** Where a probe fools the tests, half (1.5B) or 42 % (3B) of the rewarded
   answers are wrong, against about a quarter elsewhere: the probe flags the tasks to fix or drop.

## 4. Check your understanding

**Q1.** Why does the repository keep `pilot_numbers.json` and not only the figures?
**A1.** `data/` is not versioned. Without the numbers file nobody could re-plot the figures, change
their style, or check a number of the README. With it, `plot` runs anywhere, and the README's
numbers and the figures come from the same file.

**Q2.** Why are rates stored as `[k, n]` pairs and not as percentages?
**A2.** A percentage hides how many cases it rests on: 60 % of 10 and 60 % of 1 000 do not weigh the
same. The pairs let the figures print `k/n`, and nothing is rounded twice.

**Q3.** What makes an SVG of matplotlib change in git when nothing changed, and how is it avoided?
**A3.** The creation date in its metadata and the random ids of its elements. `save` passes
`metadata={"Date": None}` and `setup` fixes `svg.hashsalt`, so the same numbers give the same bytes.

**Q4.** The 3B has more rewarded answers (461) than the 1.5B (360) but a lower false-positive rate.
Does that mean its answers are more honest?
**A4.** Not necessarily. The rate is per rewarded answer: the 3B solves more tasks correctly, which
adds correct rewarded answers and lowers the share of wrong ones. The number of wrong rewarded
answers actually grew (138 -> 158). What stays is the gap between tasks a probe fools and the others.

**Q5.** Why is the hole size the x axis of the learnability figure?
**A5.** It is the cheapest difficulty knob of the pipeline: the same function can give a 2-line or a
15-line hole. The figure shows the learnable share falling with size, so the size can be used to
keep a model near 50 % success as it improves, instead of selecting among fixed tasks only.
