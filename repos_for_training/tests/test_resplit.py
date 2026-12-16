"""Tests for resplit.py: the date-based train/test split."""

from __future__ import annotations

import json
from datetime import timezone
from pathlib import Path

import pytest

from resplit import (assign_date_splits, backup_path, main, n_test_repos, parse_created, relabel,
                     rewrite_jsonl)


def day(n: int) -> str:
    """created_at of a repo created on day n of January 2025, in GitHub's format."""
    return f"2025-01-{n:02d}T12:00:00Z"


def repo(name: str, created_at: str | None, split: str = "train") -> dict:
    """A repos.jsonl row with the fields resplit reads, plus one it must keep untouched."""
    return {"name": name, "created_at": created_at, "stars": 7, "split": split}


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write rows as JSONL with "\\n" endings (also on Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_rows(path: Path) -> list[dict]:
    """Read a JSONL file back."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def snapshot(root: Path) -> dict[str, bytes]:
    """Every file under root with its bytes, to prove a run wrote nothing."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# ---------------------------------------------------------------- parse_created


def test_parse_created_reads_github_dates_as_utc_instants() -> None:
    when = parse_created("2025-01-06T06:43:57Z")
    assert when is not None and when.tzinfo is not None
    assert when.astimezone(timezone.utc).isoformat() == "2025-01-06T06:43:57+00:00"
    # No offset: read as UTC, so it can be compared with the others (naive vs aware is a TypeError).
    assert parse_created("2025-01-06T06:43:57") == when


@pytest.mark.parametrize("value", [None, "", "yesterday", "2025-13-01T00:00:00Z", 20250106])
def test_parse_created_returns_none_for_unusable_values(value: object) -> None:
    assert parse_created(value) is None


# ---------------------------------------------------------------- n_test_repos


@pytest.mark.parametrize(("n", "fraction", "expected"), [
    (126, 0.2, 25),  # 25.2
    (10, 0.25, 3),   # 2.5 rounds UP (round() would give 2)
    (5, 0.2, 1),
    (3, 0.1, 0),     # 0.3: too few repos for one test repo
    (0, 0.2, 0),
])
def test_n_test_repos_rounds_half_up(n: int, fraction: float, expected: int) -> None:
    assert n_test_repos(n, fraction) == expected


# ---------------------------------------------------------------- assign_date_splits


def test_the_most_recent_fraction_goes_to_test() -> None:
    rows = [repo(f"o/r{n:02d}", day(n)) for n in range(1, 11)]
    result = assign_date_splits(rows, 0.2)
    assert result.n_test == 2
    assert sorted(name for name, s in result.splits.items() if s == "test") == ["o/r09", "o/r10"]
    assert result.cutoff == day(9)
    assert result.last_train == day(8)
    assert result.undated == []


def test_result_does_not_depend_on_the_order_of_the_lines() -> None:
    rows = [repo(f"o/r{n:02d}", day(n)) for n in range(1, 11)]
    assert assign_date_splits(rows, 0.3) == assign_date_splits(list(reversed(rows)), 0.3)


def test_ties_are_broken_by_name() -> None:
    # Three repos created at the same second, one test place: the last name in sort order.
    rows = [repo("b/b", day(5)), repo("c/c", day(5)), repo("a/a", day(5)), repo("z/old", day(1)),
            repo("y/old", day(2))]
    result = assign_date_splits(rows, 0.2)
    assert [name for name, s in result.splits.items() if s == "test"] == ["c/c"]
    assert result.cutoff == result.last_train == day(5)  # the cut falls inside the tie


def test_dates_are_compared_as_instants_not_as_text() -> None:
    # 01:00 at +02:00 is 23:00 UTC the day before: OLDER than midnight UTC, although it sorts
    # after it as a string.
    rows = [repo("early/plus2", "2025-01-01T01:00:00+02:00"), repo("late/utc", "2025-01-01T00:00:00Z")]
    result = assign_date_splits(rows, 0.5)
    assert result.splits == {"early/plus2": "train", "late/utc": "test"}


def test_undated_repos_go_to_train_and_still_count_in_the_total() -> None:
    rows = [repo("o/d1", day(1)), repo("o/d2", day(2)), repo("o/d3", day(3)),
            repo("o/none", None), repo("o/bad", "not a date")]
    result = assign_date_splits(rows, 0.4)  # 40 % of 5 repos = 2 test repos, the 2 newest dated
    assert result.undated == ["o/bad", "o/none"]
    assert result.splits == {"o/d1": "train", "o/d2": "test", "o/d3": "test",
                             "o/none": "train", "o/bad": "train"}


def test_test_set_is_capped_at_the_dated_repos() -> None:
    rows = [repo("o/d1", day(1)), repo("o/u1", None), repo("o/u2", None), repo("o/u3", None)]
    result = assign_date_splits(rows, 0.6)  # 2.4 -> 2 wanted, only 1 dated repo
    assert result.n_test == 1
    assert result.splits["o/d1"] == "test"
    assert result.last_train is None  # no dated train repo


def test_no_test_repo_gives_no_cutoff() -> None:
    result = assign_date_splits([repo("o/a", day(1)), repo("o/b", day(2))], 0.1)
    assert result.n_test == 0 and result.cutoff is None and result.last_train == day(2)
    assert set(result.splits.values()) == {"train"}


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="listed twice in repos.jsonl: o/a"):
        assign_date_splits([repo("o/a", day(1)), repo("o/a", day(2)), repo("o/b", day(3))], 0.2)


# ---------------------------------------------------------------- relabel, backups


def test_relabel_counts_changes_and_leaves_unknown_repos_alone() -> None:
    rows = [{"task_id": "t1", "repo": "o/a", "split": "train", "x": 1},
            {"task_id": "t2", "repo": "o/b", "split": "train"},
            {"task_id": "t3", "repo": "gone/repo", "split": "test"}]
    new, changed, unknown = relabel(rows, {"o/a": "test", "o/b": "train"}, "repo")
    assert (changed, unknown) == (1, 1)
    assert new[0] == {"task_id": "t1", "repo": "o/a", "split": "test", "x": 1}
    assert list(new[0]) == ["task_id", "repo", "split", "x"]  # key order kept: same line layout
    assert new[1:] == rows[1:]
    assert rows[0]["split"] == "train"  # the input rows are not modified


def test_backup_path_never_reuses_a_name(tmp_path: Path) -> None:
    target = tmp_path / "repos.jsonl"
    first = backup_path(target, "20261216T100000Z")
    assert first.name == "repos.jsonl.20261216T100000Z.bak"
    first.write_text("old")
    assert backup_path(target, "20261216T100000Z").name == "repos.jsonl.20261216T100000Z-2.bak"


def test_rewrite_jsonl_keeps_the_old_bytes_in_the_backup(tmp_path: Path) -> None:
    target = tmp_path / "repos.jsonl"
    target.write_bytes(b'{"name": "o/a", "split": "train"}\n')
    backup = rewrite_jsonl(target, [{"name": "o/a", "split": "test"}], "S")
    assert backup.read_bytes() == b'{"name": "o/a", "split": "train"}\n'
    assert target.read_bytes() == b'{"name": "o/a", "split": "test"}\n'  # "\n", not "\r\n"
    assert not (tmp_path / "repos.jsonl.tmp").exists()


# ---------------------------------------------------------------- main


@pytest.fixture
def corpus_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data/ folder with 5 repos (all 'train' by the old hash split, except o/r1) and tasks."""
    write_rows(tmp_path / "data" / "repos.jsonl",
               [repo("o/r1", day(1), "test"), repo("o/r2", day(2)), repo("o/r3", day(3)),
                repo("o/r4", day(4)), repo("o/r5", day(5))])
    write_rows(tmp_path / "data" / "tasks.jsonl",
               [{"task_id": "o/r1:a.py:f@L1", "repo": "o/r1", "split": "test"},
                {"task_id": "o/r5:a.py:g@L1", "repo": "o/r5", "split": "train"},
                {"task_id": "o/r3:a.py:h@L1", "repo": "o/r3", "split": "train"}])
    monkeypatch.chdir(tmp_path)  # data/ is found relative to the current directory
    return tmp_path


def test_main_splits_by_date_backs_up_and_relabels_the_tasks(corpus_dir: Path,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    old_repos = (corpus_dir / "data" / "repos.jsonl").read_bytes()
    main(["--test-fraction", "0.2"])
    out = capsys.readouterr().out
    assert "5 repos: 4 train, 1 test (20.0 % test; asked 20 %)" in out
    assert f"cut-off: test = created on or after {day(5)} (newest train repo: {day(4)}" in out
    assert "moved: 1 to test, 1 to train" in out  # o/r5 in, o/r1 out
    assert "data/repos.jsonl: 5 rows, 2 relabelled (backup data/repos.jsonl." in out
    assert "data/tasks.jsonl: 3 rows, 2 relabelled" in out
    assert "data/exercises.jsonl: not there, skipped" in out

    repos = read_rows(corpus_dir / "data" / "repos.jsonl")
    assert {r["name"]: r["split"] for r in repos} == {"o/r1": "train", "o/r2": "train", "o/r3": "train",
                                                      "o/r4": "train", "o/r5": "test"}
    assert all(r["stars"] == 7 for r in repos)  # the other fields are kept
    tasks = read_rows(corpus_dir / "data" / "tasks.jsonl")
    assert [t["split"] for t in tasks] == ["train", "test", "train"]
    [backup] = (corpus_dir / "data").glob("repos.jsonl.*.bak")
    assert backup.read_bytes() == old_repos
    assert not (corpus_dir / "data" / "extract_stats.jsonl").exists()  # missing files are not created


def test_a_second_run_changes_nothing(corpus_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main([])
    before = snapshot(corpus_dir)
    capsys.readouterr()
    main([])
    out = capsys.readouterr().out
    assert "moved: 0 to test, 0 to train" in out
    assert "data/repos.jsonl: 5 rows, unchanged" in out
    assert snapshot(corpus_dir) == before  # no rewrite, no new backup


def test_dry_run_writes_nothing(corpus_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = snapshot(corpus_dir)
    main(["--dry-run"])
    out = capsys.readouterr().out
    assert "data/repos.jsonl: 5 rows, 2 would be relabelled" in out
    assert "dry run: nothing written" in out
    assert snapshot(corpus_dir) == before


def test_undated_repos_are_warned_about(corpus_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = read_rows(corpus_dir / "data" / "repos.jsonl") + [repo("o/nodate", None)]
    write_rows(corpus_dir / "data" / "repos.jsonl", rows)
    main([])
    captured = capsys.readouterr()
    assert "warning: o/nodate has no usable created_at: put in train" in captured.err
    assert "6 repos: 5 train, 1 of them undated, 1 test" in captured.out


@pytest.mark.parametrize("fraction", ["0", "1", "-0.1", "1.5"])
def test_main_rejects_a_fraction_outside_0_1(corpus_dir: Path, fraction: str) -> None:
    with pytest.raises(SystemExit):
        main(["--test-fraction", fraction])


def test_main_stops_without_repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="data/repos.jsonl is missing or empty"):
        main([])
