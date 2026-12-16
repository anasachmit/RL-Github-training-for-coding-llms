"""Re-split data/repos.jsonl by creation date: the most recent repos become the test set.

corpus.py build puts each repo in "train" or "test" by a hash of its name. That split ignores
time: a test repo can be older than most train repos. The question our evaluation asks is "does
training help on repos the model has never seen?", and the honest form of it is temporal: train on
older repos, test on the newest ones, the way a model is used after training (on code written
later). A date split also keeps the test repos out of reach of anything copied into the older
train repos.

    python3 resplit.py                        # the most recent 20 % of repos -> test
    python3 resplit.py --test-fraction 0.25
    python3 resplit.py --dry-run              # print what would change, write nothing

What it writes, each file only if a split actually changes, each after a backup
(<file>.<UTC time>.bak, next to it):

  data/repos.jsonl                  the "split" field of every repo
  data/tasks.jsonl, data/extract_stats.jsonl, data/exercises.jsonl,
  data/debug/strategy_rows.jsonl    the "split" each row copied from its repo, kept in step

Rerun it after corpus.py build adds repos (build gives a new repo a hash split). Do not run it
while extract.py run (or another script writing these files) is running.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from corpus import DATA, read_jsonl

TEST_FRACTION = 0.2

# Files whose rows copy their repo's split (key "repo" = "owner/repo"). They must follow
# repos.jsonl: a repo moved to test that kept "train" tasks would put test code in training, the
# very leak the split exists to prevent. A file that does not exist (yet) is skipped.
DERIVED = (DATA / "tasks.jsonl", DATA / "extract_stats.jsonl", DATA / "exercises.jsonl",
           DATA / "debug" / "strategy_rows.jsonl")


@dataclass(frozen=True)
class SplitResult:
    """The outcome of a date split (see assign_date_splits).

    Attributes:
        splits (dict[str, str]): repo name -> "train" | "test", for every repo.
        n_test (int): how many repos are in test.
        cutoff (str | None): created_at of the oldest test repo, as written in repos.jsonl;
            None if no repo is in test.
        last_train (str | None): created_at of the newest dated train repo; None if there is none.
        undated (list[str]): sorted names of the repos without a usable created_at (all in train).
    """
    splits: dict[str, str]
    n_test: int
    cutoff: str | None
    last_train: str | None
    undated: list[str]


def parse_created(value: object) -> datetime | None:
    """Parse a created_at value into a timezone-aware datetime, or None if it is not usable.

    Args:
        value (object): the created_at field of a row, normally an ISO 8601 string such as
            "2025-01-06T06:43:57Z" (GitHub's format).

    Returns:
        datetime | None: the instant, in UTC if the string had no offset; None for None, a
        non-string or a string that is not ISO 8601.

    Example:
        >>> parse_created("2025-01-06T06:43:57Z").isoformat()
        '2025-01-06T06:43:57+00:00'
        >>> parse_created("yesterday") is None
        True
    """
    if not isinstance(value, str):
        return None
    try:
        when = datetime.fromisoformat(value)  # Python 3.11+ accepts GitHub's trailing "Z"
    except ValueError:
        return None
    # A naive and an aware datetime cannot be compared (TypeError). GitHub times are UTC, so a
    # string without an offset is read as UTC.
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


def n_test_repos(n_repos: int, test_fraction: float) -> int:
    """How many repos go to test: test_fraction of n_repos, rounded half up.

    Args:
        n_repos (int): number of repos in the corpus (dated or not).
        test_fraction (float): the wanted share of test repos, e.g. 0.2.

    Returns:
        int: the number of test repos.

    Example:
        >>> n_test_repos(126, 0.2), n_test_repos(10, 0.25), n_test_repos(3, 0.1)
        (25, 3, 0)
    """
    # Not round(): Python rounds halves to even (round(2.5) == 2), a surprise in a printed count.
    return math.floor(n_repos * test_fraction + 0.5)


def assign_date_splits(rows: list[dict], test_fraction: float) -> SplitResult:
    """Put the most recent test_fraction of the repos in test and the others in train.

    Repos are ordered by (created_at as an instant, name); the last n_test_repos(len(rows), ...)
    of that order are test. Repos without a usable created_at cannot be ordered, so they go to
    train (the caller warns about them); they still count in the total, so the test set stays
    test_fraction of the corpus as long as there are enough dated repos.

    Args:
        rows (list[dict]): the rows of data/repos.jsonl (only "name" and "created_at" are read).
        test_fraction (float): the wanted share of test repos, 0 < test_fraction < 1.

    Returns:
        SplitResult: the split of every repo, the cut-off and the undated repos.

    Raises:
        ValueError: if two rows have the same name (a corrupt repos.jsonl: one repo, two splits).

    Example:
        Five repos created on days 1 to 5 with test_fraction=0.2: the day-5 repo is test,
        cutoff is its created_at, last_train is the day-4 repo's.
    """
    names = [row["name"] for row in rows]
    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"repos listed twice in repos.jsonl: {', '.join(duplicates)}")
    dated, undated = [], []
    for row in rows:
        when = parse_created(row.get("created_at"))
        if when is None:
            undated.append(row["name"])
        else:
            dated.append((when, row["name"], row["created_at"]))
    # Sorting on (instant, name) breaks ties by name and makes the result independent of the
    # order of the lines in the file. Instants, not strings: "...T01:00:00+02:00" is earlier
    # than "...T00:00:00Z" of the same day, although it sorts after it as text.
    dated.sort()
    n_test = min(n_test_repos(len(rows), test_fraction), len(dated))
    cut = len(dated) - n_test  # dated[cut:] are the test repos
    splits = {name: "train" for name in undated}
    for i, (_, name, _) in enumerate(dated):
        splits[name] = "test" if i >= cut else "train"
    return SplitResult(splits=splits, n_test=n_test,
                       cutoff=dated[cut][2] if n_test else None,
                       last_train=dated[cut - 1][2] if cut else None,
                       undated=sorted(undated))


def relabel(rows: list[dict], splits: dict[str, str], key: str) -> tuple[list[dict], int, int]:
    """Set each row's "split" to its repo's new split.

    Args:
        rows (list[dict]): rows of a JSONL file; not modified.
        splits (dict[str, str]): repo name -> new split (SplitResult.splits).
        key (str): the field naming the row's repo: "name" in repos.jsonl, "repo" elsewhere.

    Returns:
        tuple[list[dict], int, int]: the new rows (same order, same key order), how many rows
        changed split, and how many rows name a repo absent from splits (left unchanged).

    Example:
        >>> relabel([{"repo": "a/b", "split": "train"}], {"a/b": "test"}, "repo")
        ([{'repo': 'a/b', 'split': 'test'}], 1, 0)
    """
    out, changed, unknown = [], 0, 0
    for row in rows:
        new = splits.get(row.get(key))
        if new is None:
            unknown += 1  # e.g. a task of a repo since removed from repos.jsonl: not ours to decide
        elif row.get("split") != new:
            changed += 1
            row = {**row, "split": new}  # a copy: the caller's rows stay as they were read
        out.append(row)
    return out, changed, unknown


def backup_path(path: Path, stamp: str) -> Path:
    """Choose a backup name next to path that does not exist yet.

    Args:
        path (Path): the file to back up, e.g. data/repos.jsonl.
        stamp (str): a time stamp without ":" (not allowed in Windows file names),
            e.g. "20261216T101500Z".

    Returns:
        Path: data/repos.jsonl.<stamp>.bak, or data/repos.jsonl.<stamp>-2.bak (-3, ...) if taken.
        The name ends in ".bak", which .gitignore already ignores.
    """
    candidate = path.with_name(f"{path.name}.{stamp}.bak")
    n = 1
    while candidate.exists():  # two runs in the same second must not overwrite a backup
        n += 1
        candidate = path.with_name(f"{path.name}.{stamp}-{n}.bak")
    return candidate


def rewrite_jsonl(path: Path, rows: list[dict], stamp: str) -> Path:
    """Back up path, then replace it with rows (one JSON object per line, "\\n" endings).

    Args:
        path (Path): an existing JSONL file.
        rows (list[dict]): its new content.
        stamp (str): the backup time stamp (see backup_path).

    Returns:
        Path: the backup, a byte-for-byte copy of the old file.
    """
    backup = backup_path(path, stamp)
    shutil.copy2(path, backup)  # the exact old bytes (and modification time)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:  # "\n" on Windows too
        for row in rows:
            f.write(json.dumps(row) + "\n")  # the same format as corpus.append_jsonl
    os.replace(tmp, path)  # atomic: a crash leaves the old file or the new one, never half of one
    return backup


def update_file(path: Path, splits: dict[str, str], key: str, stamp: str, dry_run: bool) -> str:
    """Relabel one JSONL file and describe what was done, in one line.

    Args:
        path (Path): the file; a missing file is reported and skipped.
        splits (dict[str, str]): repo name -> new split.
        key (str): the field naming the row's repo ("name" or "repo").
        stamp (str): the backup time stamp.
        dry_run (bool): if True, count the changes but write nothing.

    Returns:
        str: e.g. "data/tasks.jsonl: 544 rows, 120 relabelled (backup data/tasks.jsonl.<stamp>.bak)".
    """
    if not path.exists():
        return f"{path.as_posix()}: not there, skipped"
    rows = read_jsonl(path)
    new_rows, changed, unknown = relabel(rows, splits, key)
    line = f"{path.as_posix()}: {len(rows)} rows, "
    if unknown:
        line += f"{unknown} for repos not in repos.jsonl (left as they are), "
    if not changed:
        return line + "unchanged"
    if dry_run:
        return line + f"{changed} would be relabelled"
    backup = rewrite_jsonl(path, new_rows, stamp)
    return line + f"{changed} relabelled (backup {backup.as_posix()})"


def main(argv: list[str] | None = None) -> None:
    """Parse the command line, split by date, print the result and write the files.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]); lets the tests call it.

    Raises:
        SystemExit: on a bad --test-fraction, a missing or empty data/repos.jsonl, or duplicate
            repo names.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-fraction", type=float, default=TEST_FRACTION,
                        help=f"share of the repos (the most recent) put in test (default {TEST_FRACTION})")
    parser.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    args = parser.parse_args(argv)
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be strictly between 0 and 1")

    repos_path = DATA / "repos.jsonl"
    rows = read_jsonl(repos_path)
    if not rows:
        sys.exit(f"error: {repos_path.as_posix()} is missing or empty "
                 "(run from the folder that holds data/, after corpus.py build)")
    try:
        result = assign_date_splits(rows, args.test_fraction)
    except ValueError as e:
        sys.exit(f"error: {e}")

    for name in result.undated:
        print(f"warning: {name} has no usable created_at: put in train", file=sys.stderr)
    n = len(rows)
    undated = f", {len(result.undated)} of them undated" if result.undated else ""
    print(f"{n} repos: {n - result.n_test} train{undated}, {result.n_test} test "
          f"({100 * result.n_test / n:.1f} % test; asked {100 * args.test_fraction:g} %)")
    if result.cutoff is None:
        print("cut-off: none (no repo in test)")
    else:
        print(f"cut-off: test = created on or after {result.cutoff} "
              f"(newest train repo: {result.last_train or '-'}; ties broken by name)")
    to_test = sum(1 for r in rows if r.get("split") != "test" and result.splits[r["name"]] == "test")
    to_train = sum(1 for r in rows if r.get("split") != "train" and result.splits[r["name"]] == "train")
    print(f"moved: {to_test} to test, {to_train} to train")

    # One stamp for the whole run, so the backups of one run share a name and sort together.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(update_file(repos_path, result.splits, "name", stamp, args.dry_run))
    for path in DERIVED:
        print(update_file(path, result.splits, "repo", stamp, args.dry_run))
    if args.dry_run:
        print("dry run: nothing written")


if __name__ == "__main__":
    main()
