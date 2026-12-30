# compare_strategies.py explained

> **Research tool.** Runs every hole strategy on one repo and compares how many verified tasks
> each one yields, to choose which strategies to extract.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

`holes.py` offers five ways to cut holes (`function_body`, `function_body_no_doc`, `block`,
`tail`, `statement_span`). They don't give the same number of tasks, nor equally good ones: a
strategy can propose many holes that no test executes, or holes the tests execute without
checking. `compare_strategies.py` measures, for every repo and every strategy, how holes survive
each step of the pipeline, so the choice of strategy is based on numbers.

It adds no new logic: every measurement is a call to the `extract.py` function that does that
step (B2 `find_holes`, B3 `find_covered`, B4 `verify_repo`), so the comparison measures exactly
what the pipeline does.

**Inputs:** `data/repos.jsonl`, `data/tests/<id>.json`, `work/repos/<id>/`,
`work/envs/<id>/bin/python` (from `corpus.py build`) and `work/cov/<id>.coverage` (B1; measured if
missing).

**Outputs:**

| path | content |
|---|---|
| `data/strategy_report.csv` | one row per (repo, strategy), then one `ALL` row per strategy pooled over the repos |
| `data/debug/strategy_rows.jsonl` | the cache: one finished (repo, strategy) row per line, with the raw lengths |

**The CSV columns:**

| column | meaning |
|---|---|
| `repo`, `split`, `strategy` | which row (`repo = ALL` for pooled rows) |
| `n_files` | source files the strategy ran on |
| `n_holes` | holes the strategy proposed |
| `n_length_ok` | holes that passed B2 (invariants + length filter) |
| `n_covered`, `pct_covered` | of those, how many / what % have `\|T_f\| > 0` (B3) |
| `n_verify_examined` | holes of the sample whose tests were run (B4) |
| `n_verify_kept`, `pct_verified` | how many / what % of them passed (real code passes, stub fails) |
| `n_verify_capped` | sample holes skipped by `--max-covering` (not in the percentage) |
| `lines_min` ... `lines_max`, `lines_mean` | length distribution of the B2 holes, in lines (quartiles p25, median, p75) |
| `chars_median` | median length of their targets in characters |
| `seconds` | time spent on the row |

**Data flow:**

```
 data/repos.jsonl --> for each repo:
     ensure_coverage (B1 data, measured if missing) --> CoverageMap
     for each strategy not in the cache:
         extract.find_holes     (B2) --> n_holes, n_length_ok, lengths, chars
         extract.find_covered   (B3) --> n_covered
         extract.verify_repo    (B4, the first --verify-sample holes in sha256 order)
                                     --> n_verify_examined, n_verify_kept, n_verify_capped
         --> row --> data/debug/strategy_rows.jsonl (cached at once)
 all rows --> pooled_rows (ALL per strategy) --> data/strategy_report.csv + printed summary
```

## 2. Function by function

### Module constants

```python
REPORT = extract.DATA / "strategy_report.csv"
CACHE = extract.DATA / "debug" / "strategy_rows.jsonl"
COLUMNS = ["repo", "split", "strategy", "n_files", ...]
```

Paths relative to the current directory (`extract.DATA` is `Path("data")`), like every script of
the project. `COLUMNS` fixes the CSV's column order; cache rows carry two more keys, `lengths` and
`chars`, which are not written to the CSV.

**Why `import extract` and `extract.find_holes(...)` instead of `from extract import find_holes`:**
it shows at each call which module does the work, and it lets the tests replace a function (e.g.
`monkeypatch.setattr(extract, "verify_repo", ...)`) for this script too. A `from` import would
keep its own reference to the original function.

### `pct`

**Purpose:** a percentage with one decimal, or `None` when there is nothing to divide.

**Signature:** `pct(part: int, whole: int) -> float | None`

**Examples:** `pct(1, 4) == 25.0`, `pct(2, 3) == 66.7`, `pct(0, 5) == 0.0`, `pct(0, 0) is None`.

**Why `None` and not 0:** "0 % of holes verified" and "no hole to verify" are different facts. A 0
would make a strategy with no holes look like a strategy whose holes all fail. In the CSV, `None`
is an empty cell.

**Tests:** `test_pct`.

### `length_stats`

**Purpose:** summarise hole lengths in lines.

**Signature:** `length_stats(lengths: list[int]) -> dict` with `lines_min`, `lines_p25`,
`lines_median`, `lines_p75`, `lines_max`, `lines_mean` (all `None` for an empty list).

**Examples:** `[5]` -> all 5 (mean `5.0`); `[4, 1, 3, 2]` -> min 1, p25 1.75, median 2.5,
p75 3.25, max 4, mean 2.5.

**Logic:** `statistics.quantiles(lengths, n=4, method="inclusive")` for the three quartiles (it
needs at least two values, so a single value is its own quartiles), `min`, `max`,
`statistics.fmean`.

**Why quartiles and `inclusive`:** min/median/max alone hide the shape (are most holes short with
a few long ones?); the middle half of the holes lies between p25 and p75. The default `exclusive`
method extrapolates beyond the data for tiny samples (two values can give a p25 below the
minimum); `inclusive` stays within `[min, max]`.

**Tests:** `test_length_stats`.

### `ensure_coverage`

**Purpose:** load B1's coverage map, measuring it first if `work/cov/<id>.coverage` does not exist.

**Signature:** `ensure_coverage(record, paths, suite_timeout) -> extract.CoverageMap`; raises
`RuntimeError` if measuring fails.

**Logic:** if the file is missing, `extract.install_coverage` + `extract.run_coverage` (B1); then
`extract.load_coverage_map(..., load_stable_tests(paths))`.

**Why reuse it:** coverage depends on the repo and its tests, not on the strategy; measured once,
it serves all five strategies (and `extract.py run`).

**Tests:** `test_compare_one_on_minicalc` (reuses the toy repo's coverage file).

### `compare_one`

**Purpose:** measure one strategy on one repo.

**Signature:**
`compare_one(record, paths, cmap, strategy, limits, verify_sample, max_covering, timeout) -> dict`

**Example** (the toy repo, `function_body`, `verify_sample=5`):

| key | value |
|---|---|
| `n_files`, `n_holes`, `n_length_ok` | 2, 2, 2 |
| `n_covered`, `pct_covered` | 2, 100.0 |
| `n_verify_examined`, `n_verify_kept`, `pct_verified` | 2, 1, 50.0 (`mean` kept, `log_call` rejected) |
| `lines_min`, `lines_median`, `lines_max`, `chars_median` | 3, 3.0, 3, 75.0 |
| `lengths`, `chars` | `[3, 3]`, `[83, 67]` |

**Logic:**

1. `extract.find_holes` (B2): the proposed holes and those that pass.
2. `extract.find_covered` (B3): those with `|T_f| > 0`.
3. If `verify_sample > 0`: `extract.verify_repo(..., limit=verify_sample, max_per_repo=10**9, max_covering=...)`.
   `limit` stops after that many holes have been run; the huge `max_per_repo` means "never stop
   because enough were kept": here we want a fixed-size sample, not 50 tasks.
4. `capped` = verdicts rejected by `--max-covering`; `examined` = the others (their tests ran);
   `kept` = the verdicts that passed.
5. Length statistics over the B2 holes, and the raw `lengths`/`chars` for pooling.

**Why a sample for "% verified":** verifying is two test runs per hole; every hole of five
strategies on every repo would take hours (CoreCoder alone has about 700 B2 holes over the five
strategies). B4's order is a sha256 of the task id, so the first N holes are a fair pseudo-random
sample, the same on every run.

**Why the percentages have different denominators:** `pct_covered` is over the B2 holes (all of
them are checked); `pct_verified` is over the holes actually verified (the sample). Each answers
one question: "how many holes have tests at all?" and "of the holes with tests, how many have tests
that really check them?".

**Tests:** `test_compare_one_on_minicalc` (the row above; `max_covering=1` caps `mean`, so 1
examined, 0 kept; `block` on the toy repo has one 2-line hole, removed by the length filter, so
every percentage is `None`).

### `pooled_rows`

**Purpose:** pool the per-repo rows of each strategy into one `ALL` row.

**Signature:** `pooled_rows(rows: list[dict]) -> list[dict]`, one row per strategy.

**Example:** two repos for strategy `s`: a small one with 2 holes, 1 covered (50 %), and a big one
with 6 holes, all covered (100 %). The `ALL` row says 8 holes, 7 covered: **87.5 %**, not the 75 %
an average of the two percentages would give.

**Logic:** sum every count over the strategy's rows, recompute the percentages from the sums,
compute the length statistics over all the holes (`lengths` of every row concatenated).

**Why sums and not averages:** the question is "what fraction of this strategy's holes survive?".
Each hole should count once; averaging per-repo percentages would give a 2-hole repo the same
weight as a 200-hole one. The same goes for quartiles: the median of all holes is not the average
of per-repo medians, which is why the cache keeps the raw lengths.

**Tests:** `test_pooled_rows_sum_counts_rather_than_average_percentages`.

### `write_report`

**Purpose:** write the CSV: per-repo rows sorted by (repo, strategy), then the `ALL` rows.

**Signature:** `write_report(rows: list[dict], path: Path) -> None`

**Logic:** `csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")`; `extrasaction="ignore"`
drops the `lengths`/`chars` keys instead of failing on them.

**Why `newline=""`:** the `csv` module writes its own line endings (`\r\n`, the CSV standard); with
Windows text mode they would become `\r\r\n` (blank lines in Excel). The Python docs ask for
`newline=""` with `csv` for this reason.

**Tests:** `test_write_report` (the header is exactly `COLUMNS`; rows sorted; the `ALL` row last).

### `print_summary`

**Purpose:** print the pooled comparison, one line per strategy: holes proposed, holes after B2,
% covered, % verified (and over how many), and the length quartiles. `-` stands for `None`.

### `main`

**Purpose:** parse the command line, measure every (repo, strategy) not cached yet, write the
report.

**Signature:** `main(argv: list[str] | None = None) -> None` (`argv` lets the tests call it with
arguments).

**Options:** `--repo` (default: every repo), `--strategies` (default: all five), the B2 length
options, `--verify-sample` (20; 0 = no verification), `--max-covering`, `--timeout` (600 s per
pytest run), `--suite-timeout` (900 s for B1), `--fresh` (forget the cache).

**Logic:**

1. The repos (`--repo`, or all of `data/repos.jsonl`), the cache (unless `--fresh`).
2. For each repo with strategies not cached: `ensure_coverage` (a repo whose coverage fails is
   skipped with a message), then `compare_one` for each strategy, each row appended to the cache
   **as soon as it is measured** and printed.
3. `write_report` with the rows of the requested repos and strategies, then `print_summary`.

**Why a cache:** like `extract.py run`, a comparison over many repos can take hours; an
interruption loses at most the row being measured. The CSV is rebuilt from the cache every time,
so it always matches the requested repos and strategies.

**Tests:** `test_main_writes_the_report_and_caches_rows` (the CSV rows for 2 strategies on the toy
repo; a second run with `verify_repo` replaced by a function that fails proves every row comes
from the cache).

## 3. Worked example (toy repo `minicalc`)

The toy repo of `docs/extract_explained.md` (`mean` and `log_call` in `minicalc/stats.py`, three
tests, `test_log` asserting nothing), compared on two strategies:

```
python3 compare_strategies.py --strategies function_body block --verify-sample 5
```

**`function_body`:**

1. B2: 2 source files (`minicalc/__init__.py`, `minicalc/stats.py`), 2 holes (`mean` lines 3-5,
   `log_call` lines 8-10), both 3 lines long: `n_holes = n_length_ok = 2`, lengths `[3, 3]`,
   chars `[83, 67]`.
2. B3: `T_f(mean) = {test_mean, test_mean_empty}`, `T_f(log_call) = {test_log}`: both covered,
   `pct_covered = 2 / 2 = 100.0`.
3. B4 (sample of up to 5): `mean` KEPT (stub exit 1), `log_call` REJECTED (stub exit 0):
   `n_verify_examined = 2`, `n_verify_kept = 1`, `pct_verified = 50.0`.
4. Lengths: min 3, quartiles 3.0 / 3.0 / 3.0, max 3; median characters `(67 + 83) / 2 = 75.0`.

**`block`:**

1. B2: one compound statement inside a function, the `if not xs:` of `mean` (lines 3-4): 2 lines,
   below the 3-line minimum: `n_holes = 1`, `n_length_ok = 0`.
2. Nothing left: `pct_covered` and `pct_verified` are `None` (empty cells), no length statistics.

**The CSV** (`data/strategy_report.csv`, main columns):

| repo | strategy | n_holes | n_length_ok | pct_covered | n_verify_examined | pct_verified | lines_median |
|---|---|---|---|---|---|---|---|
| toy/minicalc | block | 1 | 0 | | 0 | | |
| toy/minicalc | function_body | 2 | 2 | 100.0 | 2 | 50.0 | 3.0 |
| ALL | block | 1 | 0 | | 0 | | |
| ALL | function_body | 2 | 2 | 100.0 | 2 | 50.0 | 3.0 |

With one repo, each `ALL` row equals its repo row; with several, it pools them.

**The printed summary:**

```
strategy                holes len ok   %cov  %verif   (n)  lines p25/med/p75
block                       1      0      -       -     0              -/-/-
function_body               2      2  100.0    50.0     2        3.0/3.0/3.0
```

**Reading it:** on this repo, `function_body` yields tasks and `block` none (its only block is too
short). Half of the covered `function_body` holes fail verification, which is the `log_call`
lesson: coverage counts tests that *run* the code, verification keeps only tests that *check* it.

## 4. Check your understanding

**Q1.** A strategy has `pct_covered = 95` but `pct_verified = 40`. What does that say about its
holes?
**A1.** Almost all of its holes are executed by some stable test, but for most of them the tests
don't notice when the code is replaced by `pass`: the tests run that code without checking its
result (like `test_log`). Only 40 % of the covered holes make real tasks.

**Q2.** Why does the `ALL` row recompute percentages from summed counts instead of averaging the
per-repo percentages?
**A2.** So that every hole counts once. Averaging percentages gives a repo with 2 holes the same
weight as one with 200; with a 2-hole repo at 50 % and a 6-hole repo at 100 %, the average says 75 %
while 7 of the 8 holes (87.5 %) are covered.

**Q3.** Why is "% verified" measured on a sample, and why is the sample fair?
**A3.** Verifying a hole means running its covering tests twice; doing it for every hole of every
strategy on every repo would take hours. The sample is the first `--verify-sample` holes in B4's
order, the sha256 of their task ids: spread over the whole repo like a random draw, but the same
on every run.

**Q4.** Why does `compare_one` call `verify_repo` with `max_per_repo=10**9`?
**A4.** In the pipeline, `max_per_repo` stops verification once enough tasks are kept. For a
comparison we want a fixed number of holes *examined* (`limit`), whatever their outcome; stopping
after N kept holes would examine more holes for a strategy with many failures and fewer for one
with few, which would bias the percentage.

**Q5.** What happens if the script is interrupted after measuring three of the five strategies
of a repo, and why?
**A5.** The three finished rows are already in `data/debug/strategy_rows.jsonl` (each row is
appended as soon as it is measured). The next run skips them and measures only the two missing
strategies; the CSV is rebuilt from the cache at the end. `--fresh` would start over.
