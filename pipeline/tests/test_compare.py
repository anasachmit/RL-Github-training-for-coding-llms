"""Tests for compare_strategies.py, on the toy minicalc repo of test_extract.py.

The toy-repo helpers and the toy_project fixture are imported from test_extract.py (pytest finds
a fixture imported into a test module just like one defined there).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import compare_strategies as cs
import extract
from test_extract import needs_pytest_plugins, toy_project  # noqa: F401  (toy_project is a fixture)


def test_pct() -> None:
    assert cs.pct(1, 4) == 25.0
    assert cs.pct(2, 3) == 66.7
    assert cs.pct(0, 5) == 0.0
    assert cs.pct(0, 0) is None  # no data is not 0 %


def test_length_stats() -> None:
    assert cs.length_stats([]) == dict.fromkeys(
        ["lines_min", "lines_p25", "lines_median", "lines_p75", "lines_max", "lines_mean"])
    assert list(cs.length_stats([5]).values()) == [5, 5, 5, 5, 5, 5.0]
    assert list(cs.length_stats([4, 1, 3, 2]).values()) == [1, 1.75, 2.5, 3.25, 4, 2.5]


def fake_row(repo: str, n_length_ok: int, n_covered: int, examined: int, kept: int,
             lengths: list[int], chars: list[int]) -> dict:
    """A per-(repo, strategy) row with only what pooled_rows reads."""
    return {"repo": repo, "split": "train", "strategy": "s", "n_files": 1, "n_holes": n_length_ok,
            "n_length_ok": n_length_ok, "n_covered": n_covered, "n_verify_examined": examined,
            "n_verify_kept": kept, "n_verify_capped": 0, "lengths": lengths, "chars": chars, "seconds": 1.0}


def test_pooled_rows_sum_counts_rather_than_average_percentages() -> None:
    rows = [fake_row("a/small", 2, 1, 1, 1, [3, 5], [10, 20]),  # 50 % covered
            fake_row("b/big", 6, 6, 2, 0, [4, 10, 4, 4, 4, 4], [30, 40, 30, 30, 30, 30])]  # 100 % covered
    (row,) = cs.pooled_rows(rows)
    assert row["repo"] == "ALL"
    assert (row["n_length_ok"], row["n_covered"], row["pct_covered"]) == (8, 7, 87.5)  # not (50 + 100) / 2
    assert (row["n_verify_examined"], row["n_verify_kept"], row["pct_verified"]) == (3, 1, 33.3)
    assert (row["lines_min"], row["lines_median"], row["lines_max"]) == (3, 4.0, 10)  # over all 8 holes
    assert row["chars_median"] == 30.0


def test_write_report(tmp_path: Path) -> None:
    rows = [fake_row("b/big", 2, 1, 1, 1, [3, 5], [10, 20]), fake_row("a/small", 2, 2, 0, 0, [4], [30])]
    for r in rows:
        r.update(cs.length_stats(r["lengths"]), pct_covered=None, pct_verified=None, chars_median=None)
    cs.write_report(rows, tmp_path / "report.csv")
    with (tmp_path / "report.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        lines = list(reader)
    assert reader.fieldnames == cs.COLUMNS  # the raw "lengths"/"chars" are not columns
    assert [(r["repo"], r["strategy"]) for r in lines] == [("a/small", "s"), ("b/big", "s"), ("ALL", "s")]


@needs_pytest_plugins
def test_compare_one_on_minicalc(toy_project: Path) -> None:  # noqa: F811  (fixture argument)
    record = extract.load_record("toy/minicalc")
    paths = extract.repo_paths(record.name)
    cmap = cs.ensure_coverage(record, paths, suite_timeout=300)

    row = cs.compare_one(record, paths, cmap, "function_body", extract.Limits(), verify_sample=5,
                         max_covering=None, timeout=120)
    assert {k: row[k] for k in ["n_files", "n_holes", "n_length_ok", "n_covered", "pct_covered",
                                "n_verify_examined", "n_verify_kept", "n_verify_capped", "pct_verified"]} == {
        "n_files": 2, "n_holes": 2, "n_length_ok": 2, "n_covered": 2, "pct_covered": 100.0,
        "n_verify_examined": 2, "n_verify_kept": 1, "n_verify_capped": 0, "pct_verified": 50.0,
    }  # mean KEPT, log_call REJECTED
    assert (row["lines_min"], row["lines_median"], row["lines_max"], row["chars_median"]) == (3, 3, 3, 75.0)
    assert (row["lengths"], row["chars"]) == ([3, 3], [83, 67])

    capped = cs.compare_one(record, paths, cmap, "function_body", extract.Limits(), verify_sample=5,
                            max_covering=1, timeout=120)
    assert (capped["n_verify_capped"], capped["n_verify_examined"], capped["pct_verified"]) == (1, 1, 0.0)

    block = cs.compare_one(record, paths, cmap, "block", extract.Limits(), verify_sample=0,
                           max_covering=None, timeout=120)
    # The only block, `if not xs:` (2 lines), is shorter than 3 lines: nothing left to measure.
    assert (block["n_holes"], block["n_length_ok"], block["pct_covered"], block["lines_median"]) == (1, 0, None, None)


@needs_pytest_plugins
def test_main_writes_the_report_and_caches_rows(toy_project: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                                capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--strategies", "function_body", "block", "--verify-sample", "5", "--timeout", "120"]
    cs.main(args)
    with (toy_project / "data" / "strategy_report.csv").open(encoding="utf-8", newline="") as f:
        lines = list(csv.DictReader(f))
    assert [(r["repo"], r["strategy"]) for r in lines] == [
        ("toy/minicalc", "block"), ("toy/minicalc", "function_body"), ("ALL", "block"), ("ALL", "function_body")]
    assert lines[1]["pct_verified"] == "50.0"
    assert "%verif" in capsys.readouterr().out

    def forbidden(*a: object, **k: object) -> None:
        raise AssertionError("verify_repo must not run: every row is cached")

    monkeypatch.setattr(extract, "verify_repo", forbidden)
    cs.main(args)  # second run: everything comes from data/debug/strategy_rows.jsonl
    with (toy_project / "data" / "strategy_report.csv").open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == lines
