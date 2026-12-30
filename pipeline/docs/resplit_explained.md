# resplit.py explained

> **Train / test split.** Splits the repos by date, so that held-out tasks come from repos the
> training set never saw, and relabels every file derived from them.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

`corpus.py build` puts each repo in `train` or `test` by a sha256 of its name (`assign_split`).
That split is random in time: a test repo can be older than most train repos. The research claim
is about repos the model has **never seen**, and the honest test of that is temporal: train on
the older repos, test on the newest ones, the way a trained model is used (on code written after
its training). `resplit.py` replaces the hash split by a date split: the most recent 20 % of the
repos (by GitHub `created_at`) become `test`, the rest `train`.

It also keeps every file that **copies** a repo's split in step. `extract.py run` writes the repo's
split into each task, each stats line and each strategy-cache row; if only `repos.jsonl` changed, a
repo moved to `test` would keep tasks labelled `train`. Test code would then end up in training,
which is exactly the leak the split exists to prevent.

**Inputs:** `data/repos.jsonl` (from `corpus.py build`; the fields `name`, `created_at`, `split`).

**Outputs** (each file rewritten only if at least one split changes, after a backup):

| path | what changes |
|---|---|
| `data/repos.jsonl` | the `split` of every repo |
| `data/tasks.jsonl` | the `split` of each task (key `repo`) |
| `data/extract_stats.jsonl` | the `split` of each repo's stats line |
| `data/exercises.jsonl` | the `split` of each exercise (Q4; skipped while it doesn't exist) |
| `data/debug/strategy_rows.jsonl` | the `split` of each cached `compare_strategies.py` row |
| `<file>.<UTC time>.bak` | a byte-for-byte copy of each file before it is rewritten |

Every other field and the order of the lines and keys are kept: only the value of `split`
changes.

**Data flow:**

```
 data/repos.jsonl --> assign_date_splits --> {name: "train" | "test"}, cut-off, undated repos
                         (order by (created_at instant, name); the last 20 % -> test)
     --> printed: counts, % test, cut-off, how many repos moved
     --> update_file(data/repos.jsonl, key "name")      --> backup + rewrite, if changed
     --> update_file(each DERIVED file, key "repo")    --> backup + rewrite, if changed
```

**When to run it:** once now (to replace the hash split), and again after `corpus.py build` adds
repos (build still gives a new repo a hash split). It is idempotent: on an unchanged corpus a
second run prints `unchanged` for every file and writes nothing. Do not run it while
`extract.py run` is running: both write `data/tasks.jsonl`.

## 2. Function by function

### Module constants

```python
TEST_FRACTION = 0.2
DERIVED = (DATA / "tasks.jsonl", DATA / "extract_stats.jsonl", DATA / "exercises.jsonl",
           DATA / "debug" / "strategy_rows.jsonl")
```

`DATA` is `corpus.DATA`, `Path("data")`: relative to the current directory, like every script of
the project. `DERIVED` lists the files whose rows copy their repo's split under the key `repo`. A
new file that copies a split must be added here, or `resplit.py` will leave it stale.

### `SplitResult`

**Purpose:** the outcome of a date split, as a frozen dataclass.

| field | meaning |
|---|---|
| `splits` | `{repo name: "train" \| "test"}` for every repo |
| `n_test` | how many repos are in `test` |
| `cutoff` | `created_at` of the oldest test repo, as written in the file (`None` if no test repo) |
| `last_train` | `created_at` of the newest dated train repo (`None` if there is none) |
| `undated` | sorted names of the repos without a usable `created_at` (all in `train`) |

**Why both `cutoff` and `last_train`:** together they show where the cut falls. If they are equal,
the cut falls inside a group of repos created at the same second, and the name decided (see the
worked example).

### `parse_created`

**Purpose:** turn a `created_at` value into an instant that can be compared, or `None`.

**Signature:** `parse_created(value: object) -> datetime | None`

**Examples:** `"2025-01-06T06:43:57Z"` -> 2025-01-06 06:43:57 UTC;
`"2025-01-06T06:43:57"` -> the same instant (no offset: read as UTC); `None`, `""`, `"yesterday"`,
`"2025-13-01T00:00:00Z"` (month 13) and `20250106` (not a string) -> `None`.

**Logic:** `datetime.fromisoformat` (Python 3.11 and later accept GitHub's trailing `Z`); a
`ValueError` means `None`; a result without a time zone gets UTC.

**Why parse instead of sorting the strings:** ISO strings sort correctly only when they all use the
same offset. `"2025-01-01T01:00:00+02:00"` is 23:00 UTC on December 31, so it is *older* than
`"2025-01-01T00:00:00Z"`, but it sorts *after* it as text. GitHub always writes `Z` today, but a
`created_at` from another source would silently put a repo in the wrong split.

**Why UTC for a string without an offset:** Python refuses to compare a datetime that has a time
zone with one that has none (`TypeError`). GitHub's times are UTC, so it is the right reading.

**Tests:** `test_parse_created_reads_github_dates_as_utc_instants`,
`test_parse_created_returns_none_for_unusable_values`.

### `n_test_repos`

**Purpose:** how many repos go to `test`: `test_fraction` of all the repos, rounded half up.

**Signature:** `n_test_repos(n_repos: int, test_fraction: float) -> int`

**Examples:** `(126, 0.2)` -> 25 (25.2); `(10, 0.25)` -> 3 (2.5 rounds up); `(5, 0.2)` -> 1;
`(3, 0.1)` -> 0; `(0, 0.2)` -> 0.

**Logic:** `floor(n_repos * test_fraction + 0.5)`.

**Why not `round()`:** Python's `round` rounds halves to the even neighbour (`round(2.5) == 2`,
`round(3.5) == 4`). The result is correct but surprising in a printed count. Rounding half up is
what a reader expects.

**Tests:** `test_n_test_repos_rounds_half_up`.

### `assign_date_splits`

**Purpose:** the split itself: the most recent `test_fraction` of the repos in `test`, the others
in `train`.

**Signature:** `assign_date_splits(rows: list[dict], test_fraction: float) -> SplitResult`; raises
`ValueError` if a name appears twice.

**Example:** ten repos created on January 1 to 10, `test_fraction = 0.2`: the repos of January 9
and 10 are `test`, `cutoff` is January 9's `created_at`, `last_train` is January 8's.

**Logic:**

1. Reject duplicate names: one repo on two lines could get two different splits.
2. Separate the rows whose `created_at` parses (`dated`) from the others (`undated`).
3. Sort `dated` by `(instant, name)`.
4. `n_test = min(n_test_repos(len(rows), test_fraction), len(dated))`; the last `n_test` of the
   sorted list are `test`, everything else (undated included) is `train`.

**Why sort by `(instant, name)`:** the name breaks ties (two repos created at the same second) and
makes the result independent of the order of the lines in the file: the same corpus always gives
the same split.

**Why undated repos go to `train`:** without a date we cannot say the repo is newer than the train
repos, so putting it in `test` could break the "test is newer" guarantee. In `train` it does no
harm. It is printed as a warning, because many undated repos would shrink the dated part.

**Why the count is over all repos, undated included:** the test set should be `test_fraction` of
the corpus, not of its dated part. The `min` caps it when there are too few dated repos.

**Edge cases:** `n_test = 0` (a tiny corpus): `cutoff` is `None`, everything is `train`. No dated
train repo (all dated repos are test): `last_train` is `None`.

**Tests:** `test_the_most_recent_fraction_goes_to_test`,
`test_result_does_not_depend_on_the_order_of_the_lines`, `test_ties_are_broken_by_name`,
`test_dates_are_compared_as_instants_not_as_text`,
`test_undated_repos_go_to_train_and_still_count_in_the_total`,
`test_test_set_is_capped_at_the_dated_repos`, `test_no_test_repo_gives_no_cutoff`,
`test_duplicate_names_are_rejected`.

### `relabel`

**Purpose:** set each row's `split` to its repo's new split.

**Signature:** `relabel(rows, splits, key) -> (new_rows, n_changed, n_unknown)`; `key` is the field
naming the repo (`"name"` in `repos.jsonl`, `"repo"` in the derived files).

**Example:** `relabel([{"repo": "a/b", "split": "train"}], {"a/b": "test"}, "repo")` ->
`([{"repo": "a/b", "split": "test"}], 1, 0)`.

**Logic:** for each row, look up its repo. Unknown repo: count it and keep the row. Different
split: copy the row with the new split (`{**row, "split": new}`). Otherwise: keep the row.

**Why a copy and not `row["split"] = new`:** the caller's rows stay as they were read, so a
function that looks at old and new rows side by side sees both. Updating an existing key keeps its
position, so a rewritten line keeps the same layout and a diff shows only the changed value.

**Why unknown repos are left alone:** a task of a repo that is no longer in `repos.jsonl` (removed
by hand, say) has no new split to take. Guessing one would be wrong, and deleting the row is not
this script's job. The count is printed.

**Tests:** `test_relabel_counts_changes_and_leaves_unknown_repos_alone`.

### `backup_path`

**Purpose:** a backup name next to the file that does not exist yet.

**Signature:** `backup_path(path: Path, stamp: str) -> Path`

**Example:** `data/repos.jsonl`, stamp `20261216T101500Z` -> `data/repos.jsonl.20261216T101500Z.bak`;
if that exists, `...T101500Z-2.bak`, then `-3`, and so on.

**Why a time stamp without `:`:** `:` is not allowed in Windows file names. The stamp is UTC (`Z`)
so backups made from Windows and from WSL sort in the same order.

**Why `.bak`:** `.gitignore` already ignores `*.bak`. `data/` may already hold other backups, e.g.
`candidates.jsonl.bak`; they are never touched: a new name is always chosen.

**Tests:** `test_backup_path_never_reuses_a_name`.

### `rewrite_jsonl`

**Purpose:** back up a JSONL file, then replace it with new rows.

**Signature:** `rewrite_jsonl(path: Path, rows: list[dict], stamp: str) -> Path` (the backup).

**Logic:** `shutil.copy2` to the backup (exact bytes); write the rows to `<file>.tmp`, one
`json.dumps(row)` per line with `"\n"` endings; `os.replace(tmp, path)`.

**Why write to a temporary file and `os.replace`:** `os.replace` is atomic. If the script is
killed during the write, the file is either the old one or the new one, never half of each. A
half-written `repos.jsonl` would break every later step.

**Why `newline="\n"`:** on Windows, text mode would write `"\r\n"`, and the file would change on
every line, not only where a split changed.

**Tests:** `test_rewrite_jsonl_keeps_the_old_bytes_in_the_backup`.

### `update_file`

**Purpose:** relabel one file and describe the result in one line.

**Signature:** `update_file(path, splits, key, stamp, dry_run) -> str`

**The possible lines:**

```
data/exercises.jsonl: not there, skipped
data/tasks.jsonl: 544 rows, unchanged
data/tasks.jsonl: 544 rows, 120 would be relabelled                      (--dry-run)
data/tasks.jsonl: 544 rows, 120 relabelled (backup data/tasks.jsonl.<stamp>.bak)
data/tasks.jsonl: 545 rows, 1 for repos not in repos.jsonl (left as they are), 120 relabelled (...)
```

**Why no rewrite when nothing changed:** no new backup per run and no new modification time, so
running the script twice is harmless (idempotent).

### `main`

**Purpose:** the command line: split, print, write.

**Signature:** `main(argv: list[str] | None = None) -> None`

**Options:** `--test-fraction` (default 0.2, strictly between 0 and 1), `--dry-run`.

**Logic:**

1. Read `data/repos.jsonl`; stop if it is missing or empty (wrong folder, or no build yet).
2. `assign_date_splits`; stop on duplicate names.
3. Print one warning per undated repo (on stderr), the counts and the % of test repos (and the %
   asked), the cut-off and the newest train date, and how many repos moved each way.
4. One time stamp for the run; `update_file` on `repos.jsonl` (key `name`), then on every `DERIVED`
   file (key `repo`).

**Why the derived files are checked even when `repos.jsonl` is unchanged:** a derived file can be
stale on its own, for example tasks extracted from a copy of `repos.jsonl` that still had the old
split. Each file is compared row by row with the current split.

**Tests:** `test_main_splits_by_date_backs_up_and_relabels_the_tasks`,
`test_a_second_run_changes_nothing`, `test_dry_run_writes_nothing`,
`test_undated_repos_are_warned_about`, `test_main_rejects_a_fraction_outside_0_1`,
`test_main_stops_without_repos`.

## 3. Worked example (toy repo `minicalc`)

A split needs several repos, so `toy/minicalc` (the toy repo of `docs/extract_explained.md`) sits in
a toy corpus of five. The old hash split had put `minicalc` in `test`:

| name | created_at | old split |
|---|---|---|
| toy/minicalc | 2025-03-10T09:00:00Z | test |
| toy/geo | 2025-01-20T14:30:00Z | train |
| toy/parser | 2025-06-02T08:15:00Z | train |
| toy/units | 2025-06-02T08:15:00Z | train |
| toy/legacy | `null` | train |

`data/tasks.jsonl` holds one task of `minicalc` (`mean`, labelled `test`) and one of `units`
(labelled `train`).

```
python3 resplit.py
```

1. **Count:** 5 repos, 20 %: `floor(5 * 0.2 + 0.5) = 1` test repo.
2. **Undated:** `toy/legacy` has no date: `train`, with a warning.
3. **Order** the 4 dated repos by (instant, name): `geo` (January 20), `minicalc` (March 10),
   `parser` (June 2, 08:15), `units` (June 2, 08:15). `parser` and `units` were created at the same
   second; the name puts `parser` first.
4. **Cut:** the last 1 is `test`: `units`. Without the name rule, the order of the two June repos
   (and so the test set) would depend on the order of the lines in the file.
5. **Moves:** `units` train -> test, `minicalc` test -> train: 2 rows of `repos.jsonl` change, and
   both tasks change (`mean` becomes `train`, `convert` becomes `test`).

**The output:**

```
warning: toy/legacy has no usable created_at: put in train
5 repos: 4 train, 1 of them undated, 1 test (20.0 % test; asked 20 %)
cut-off: test = created on or after 2025-06-02T08:15:00Z (newest train repo: 2025-06-02T08:15:00Z; ties broken by name)
moved: 1 to test, 1 to train
data/repos.jsonl: 5 rows, 2 relabelled (backup data/repos.jsonl.20261216T115247Z.bak)
data/tasks.jsonl: 2 rows, 2 relabelled (backup data/tasks.jsonl.20261216T115247Z.bak)
data/extract_stats.jsonl: not there, skipped
data/exercises.jsonl: not there, skipped
data/debug/strategy_rows.jsonl: not there, skipped
```

The cut-off and the newest train date are equal: that is the sign the cut fell inside a tie
(`parser` and `units`), decided by the name.

**`data/repos.jsonl` after:**

```
{"name": "toy/minicalc", "created_at": "2025-03-10T09:00:00Z", "split": "train"}
{"name": "toy/geo", "created_at": "2025-01-20T14:30:00Z", "split": "train"}
{"name": "toy/parser", "created_at": "2025-06-02T08:15:00Z", "split": "train"}
{"name": "toy/units", "created_at": "2025-06-02T08:15:00Z", "split": "test"}
{"name": "toy/legacy", "created_at": null, "split": "train"}
```

Same lines in the same order; only the `split` values changed. A second `python3 resplit.py`
prints `moved: 0 to test, 0 to train` and `unchanged` for both files, and writes nothing.

## 4. Check your understanding

**Q1.** Why split by date instead of keeping the hash split from `corpus.py`?
**A1.** The claim is about repos the model has never seen. With a hash split, a test repo can be
older than the train repos: its code (or code copied from it) may already be in a train repo, and
the test no longer matches how the model is used, on code written later. With a date split, every
test repo is newer than every train repo (up to ties), which is the honest version of "unseen".

**Q2.** Why does `resplit.py` also rewrite `data/tasks.jsonl`, when the spec only names
`repos.jsonl`?
**A2.** Each task copies its repo's split when `extract.py run` writes it. If only `repos.jsonl`
changed, a repo moved to `test` would keep tasks labelled `train`, and training would use code
from a test repo: the very leak the split prevents. The same goes for `extract_stats.jsonl`,
`exercises.jsonl` and the strategy cache.

**Q3.** Two repos were created at the same second and the cut falls between them. Which goes to
`test`, and why have a rule at all?
**A3.** The one whose name sorts last (the sort key is `(instant, name)`). Without a rule, the
order would come from the order of the lines in `repos.jsonl`, so rewriting the file in another
order could change the test set. With the rule, the same corpus always gives the same split.

**Q4.** A repo's `created_at` is `null`. Where does it go, and why there?
**A4.** To `train`, with a warning. Without a date we can't show it is newer than the train repos,
so in `test` it could break the "test is newer" guarantee; in `train` it does no harm. It still
counts in the total, so the test set stays 20 % of the corpus while there are enough dated repos.

**Q5.** Why are the dates parsed instead of compared as strings?
**A5.** ISO 8601 strings sort correctly only with the same offset. `"2025-01-01T01:00:00+02:00"` is
23:00 UTC the day before, so it is older than `"2025-01-01T00:00:00Z"`, but it sorts after it as
text. Parsing compares instants, whatever the offset.
