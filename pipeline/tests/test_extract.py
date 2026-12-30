"""Tests for extract.py. They never touch data/ or work/: everything happens in tmp_path, and the
only code they run under pytest is the toy minicalc repo written below."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import extract
import holes
from corpus import RepoRecord, read_jsonl
from extract import (
    CoverageMap,
    CoveredHole,
    FileHole,
    Limits,
    RepoPaths,
    RunOptions,
    Task,
    append_jsonl_rows,
    cmd_check,
    cmd_covering,
    cmd_holes,
    cmd_run,
    cmd_verify,
    coverage_command,
    covering_tests,
    evaluate_answer,
    file_skip_reason,
    find_covered,
    find_holes,
    git_changes,
    length_skip,
    list_python_files,
    load_coverage_map,
    load_parts,
    load_record,
    make_task,
    min_median_max,
    pytest_command,
    repo_paths,
    run,
    run_coverage,
    run_repo,
    strip_context,
    stub_source,
    task_id,
    verify_hole,
    verify_order,
    verify_repo,
)
from holes import Hole, decode_source, split

# ---------------------------------------------------------------- the toy repo of the spec

STATS = '''def mean(xs):
    """Return the arithmetic mean of a non-empty list."""
    if not xs:
        raise ValueError("empty list")
    return sum(xs) / len(xs)
def log_call(name, level="info"):
    """Log a call and return the message."""
    msg = f"[{level}] called {name}"
    print(msg)
    return msg
'''

TEST_STATS = '''import pytest
from minicalc.stats import log_call, mean


def test_mean():
    assert mean([1, 2, 3]) == 2


def test_mean_empty():
    with pytest.raises(ValueError):
        mean([])


def test_log():
    log_call("x")
'''

MEAN = "tests/test_stats.py::test_mean"
MEAN_EMPTY = "tests/test_stats.py::test_mean_empty"
LOG = "tests/test_stats.py::test_log"


def make_minicalc(root: Path, name: str = "minicalc_repo") -> Path:
    """Write the toy repo (minicalc/stats.py + tests/test_stats.py) in root/name; return its folder."""
    repo = root / name
    (repo / "minicalc").mkdir(parents=True)
    (repo / "tests").mkdir()
    # newline="\n": write_text would otherwise turn every "\n" into "\r\n" on Windows, and the
    # targets read back would differ from the strings these tests expect.
    (repo / "minicalc" / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    (repo / "minicalc" / "stats.py").write_text(STATS, encoding="utf-8", newline="\n")
    (repo / "tests" / "test_stats.py").write_text(TEST_STATS, encoding="utf-8", newline="\n")
    return repo


def toy_paths(tmp_path: Path) -> RepoPaths:
    """RepoPaths for the toy repo, using the Python running these tests as the 'repo env'."""
    return RepoPaths(rid="toy", repo=make_minicalc(tmp_path), python=Path(sys.executable),
                     tests=tmp_path / "toy.json", coverage=tmp_path / "cov" / "toy.coverage",
                     coveragerc=tmp_path / "cov" / "toy.coveragerc")


# ---------------------------------------------------------------- paths, records, commands


def test_repo_paths_are_relative_to_the_current_directory() -> None:
    p = repo_paths("he-yufeng/CoreCoder")
    assert p.rid == "he-yufeng__CoreCoder"
    assert p.repo == Path("work/repos/he-yufeng__CoreCoder")
    assert p.tests == Path("data/tests/he-yufeng__CoreCoder.json")
    assert p.coverage == Path("work/cov/he-yufeng__CoreCoder.coverage")
    expected = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    assert p.python == Path("work/envs/he-yufeng__CoreCoder", *expected)


def test_load_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = {"name": "a/b", "url": "https://x/a/b.git", "commit_sha": "abc", "created_at": None,
           "license": "MIT", "stars": 1, "python": "3.12"}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "repos.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # data/ is found relative to the current directory
    assert load_record("a/b").commit_sha == "abc"
    with pytest.raises(LookupError, match="x/y is not in"):
        load_record("x/y")


def test_coverage_command(tmp_path: Path) -> None:
    paths = toy_paths(tmp_path)
    cmd = coverage_command(paths)
    assert cmd[:3] == [str(Path(sys.executable).absolute()), "-m", "pytest"]
    for flag in ["-q", "--timeout=30", "--cov=.", "--cov-context=test", "--cov-report="]:
        assert flag in cmd
    assert cmd[cmd.index("-o") + 1] == "addopts="
    assert f"--cov-config={paths.coveragerc.resolve()}" in cmd  # absolute: the command runs in the repo


def test_run_removes_secrets_and_adds_extra_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_API_KEY", "s3cret")
    show = "import os; print(os.environ.get('MY_API_KEY'), os.environ.get('COVERAGE_FILE'), " \
           "os.environ.get('PYTHONDONTWRITEBYTECODE'))"
    r = run([sys.executable, "-c", show], extra_env={"COVERAGE_FILE": "x.coverage"})
    assert r.stdout.split() == ["None", "x.coverage", "1"]


def test_git_changes(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert git_changes(tmp_path) == []
    (tmp_path / "new.txt").write_text("x", encoding="utf-8")
    assert git_changes(tmp_path) == ["?? new.txt"]


# ---------------------------------------------------------------- strip_context, load_coverage_map


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        ("tests/test_a.py::test_x|run", "tests/test_a.py::test_x"),
        ("tests/test_a.py::test_x|setup", "tests/test_a.py::test_x"),
        ("tests/test_a.py::test_x|teardown", "tests/test_a.py::test_x"),
        ("tests/test_a.py::test_x[a|b]|run", "tests/test_a.py::test_x[a|b]"),  # "|" in a parameter
        ("", None),  # executed outside any test, e.g. module import during collection
        ("something else", "something else"),
    ],
)
def test_strip_context(context: str, expected: str | None) -> None:
    assert strip_context(context) == expected


def test_load_coverage_map_from_handmade_data(tmp_path: Path) -> None:
    coverage = pytest.importorskip("coverage")
    repo = tmp_path / "repo"
    module = str(repo / "pkg" / "m.py")
    data = coverage.CoverageData(basename=str(tmp_path / "c.coverage"))
    for context, lines in [
        ("tests/t.py::test_one|run", [1, 2]),
        ("tests/t.py::test_two[a|b]|setup", [2, 3]),
        ("", [1, 5]),  # import time: no test
        ("tests/t.py::test_flaky|run", [7]),  # a test that is not in S
    ]:
        data.set_context(context)
        data.add_lines({module: lines})
    data.add_lines({str(tmp_path / "elsewhere" / "x.py"): [1]})  # outside the repo: ignored
    data.write()

    stable = frozenset({"tests/t.py::test_one", "tests/t.py::test_two[a|b]"})
    cmap = load_coverage_map(tmp_path / "c.coverage", repo, stable)
    assert cmap.tests_by_line == {"pkg/m.py": {
        1: frozenset({"tests/t.py::test_one"}),
        2: frozenset(stable),
        3: frozenset({"tests/t.py::test_two[a|b]"}),
    }}  # line 5 (import only) and line 7 (test not in S) have no stable test
    assert cmap.n_files == 1
    assert cmap.n_lines == 5  # lines 1, 2, 3, 5, 7 were executed
    assert cmap.n_lines_in_s == 3
    assert cmap.contexts == stable | {"tests/t.py::test_flaky"}


# ---------------------------------------------------------------- end to end on the toy repo


def test_run_coverage_on_minicalc(tmp_path: Path) -> None:
    # Runs pytest under pytest-cov on the 10-line toy repo, with this Python as the "repo env".
    pytest.importorskip("pytest_cov", reason="pip install pytest-cov (dev requirement)")
    pytest.importorskip("pytest_timeout", reason="pip install pytest-timeout (dev requirement)")
    paths = toy_paths(tmp_path)
    exit_code, seconds = run_coverage(paths, timeout=120)
    assert exit_code == 0  # the 3 toy tests pass
    assert seconds > 0

    cmap = load_coverage_map(paths.coverage, paths.repo, frozenset({MEAN, MEAN_EMPTY, LOG}))
    assert cmap.tests_by_line["minicalc/stats.py"] == {
        3: frozenset({MEAN, MEAN_EMPTY}),  # if not xs:  (both tests of mean run it)
        4: frozenset({MEAN_EMPTY}),  # raise ValueError("empty list")
        5: frozenset({MEAN}),  # return sum(xs) / len(xs)
        8: frozenset({LOG}),  # msg = f"[{level}] called {name}"
        9: frozenset({LOG}),  # print(msg)
        10: frozenset({LOG}),  # return msg
    }  # lines 1 and 6 (the def lines) run at import time, outside any test: not in the map
    assert cmap.contexts == {MEAN, MEAN_EMPTY, LOG}
    assert isinstance(cmap, CoverageMap)


# ---------------------------------------------------------------- B2: holes


def git_track(repo: Path) -> None:
    """Turn a folder into a git checkout with every file committed, like corpus.py's clones.

    The commit makes `git status --porcelain` empty (after a mere `git add`, every file shows as
    "A "), which verify requires. The identity is given on the command line because the test
    machine may have none configured (WSL often has no user.name).
    """
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "commit", "-q", "-m", "toy repo"], check=True, capture_output=True)


def toy_checkout(tmp_path: Path) -> RepoPaths:
    """toy_paths, with the toy repo tracked by git as corpus.py's clones are."""
    paths = toy_paths(tmp_path)
    git_track(paths.repo)
    return paths


MEAN_TARGET = '    if not xs:\n        raise ValueError("empty list")\n    return sum(xs) / len(xs)\n'


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ("pkg/mod.py", None),
        ("setup.py", "file: setup.py"),
        ("conftest.py", "file: conftest.py"),
        ("pkg/conftest.py", "file: conftest.py"),
        ("tests/test_a.py", "file: test file"),
        ("tests/helpers.py", "file: test file"),  # anything in a tests/ folder
        ("pkg/test/util.py", "file: test file"),
        ("pkg/test_mod.py", "file: test file"),
        ("pkg/mod_test.py", "file: test file"),
        ("pkg/testing.py", None),  # a module named testing is library code
    ],
)
def test_file_skip_reason(tmp_path: Path, rel: str, expected: str | None) -> None:
    assert file_skip_reason(tmp_path, rel) == expected


def test_file_skip_reason_symlink(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("private", encoding="utf-8")
    (tmp_path / "repo").mkdir()
    try:
        os.symlink(secret, tmp_path / "repo" / "link.py")
    except OSError:
        pytest.skip("creating symlinks is not allowed here (Windows without developer mode)")
    assert file_skip_reason(tmp_path / "repo", "link.py") == "file: symlink"


@pytest.mark.parametrize(
    ("n_lines", "n_chars", "expected"),
    [
        (2, 10, "length: too short"),
        (3, 10, None),
        (40, 2000, None),
        (41, 10, "length: too long (lines)"),
        (10, 2001, "length: too long (chars)"),
    ],
)
def test_length_skip(n_lines: int, n_chars: int, expected: str | None) -> None:
    assert length_skip(n_lines, n_chars, Limits()) == expected


def test_list_python_files_tracked_only(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg" / "sub").mkdir(parents=True)
    unusual = chr(0xE9) + ".py"  # a non-ASCII name: git would quote it without -z
    for rel in ["pkg/a.py", "pkg/sub/b.py", "pkg/my file.py", unusual, "README.md"]:
        (repo / rel).write_text("x = 1\n", encoding="utf-8")
    git_track(repo)
    (repo / "pkg" / "untracked.py").write_text("x = 1\n", encoding="utf-8")  # added after git add
    assert list_python_files(repo) == ["pkg/a.py", "pkg/my file.py", "pkg/sub/b.py", unusual]


def test_find_holes_on_minicalc(tmp_path: Path) -> None:
    paths = toy_checkout(tmp_path)
    result = find_holes(paths, "function_body", Limits())
    assert (result.n_py_files, result.n_files, result.n_holes) == (3, 2, 2)  # __init__.py has no hole
    assert result.kept == [
        FileHole("minicalc/stats.py", Hole(3, 5, "    ", "function_body", "mean"), MEAN_TARGET),
        FileHole("minicalc/stats.py", Hole(8, 10, "    ", "function_body", "log_call"),
                 '    msg = f"[{level}] called {name}"\n    print(msg)\n    return msg\n'),
    ]
    assert result.skips == {"file: test file": 1}
    assert result.records[-1] == {"file": "tests/test_stats.py", "skip": "file: test file", "detail": None}
    assert result.records[0]["n_lines"] == 3 and result.records[0]["skip"] is None


def test_find_holes_length_filter_and_strategy_skips(tmp_path: Path) -> None:
    paths = toy_checkout(tmp_path)
    assert find_holes(paths, "function_body", Limits(min_lines=4)).skips == {
        "file: test file": 1, "length: too short": 2}
    assert find_holes(paths, "function_body", Limits(max_chars=50)).skips == {
        "file: test file": 1, "length: too long (chars)": 2}  # targets of 83 and 67 characters
    tails = find_holes(paths, "tail", Limits())
    assert tails.n_holes == 0
    assert tails.skips == {"file: test file": 1, "strategy: body too short": 2}


def test_find_holes_reports_invariant_violations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A buggy strategy (no scan_* function, so holes.scan falls back on STRATEGIES): its hole on
    # line 1 cuts the `def mean` statement in two.
    monkeypatch.setitem(holes.STRATEGIES, "bad",
                        lambda s: [Hole(1, 1, "", "bad", "mean")] if "def mean" in s else [])
    result = find_holes(toy_checkout(tmp_path), "bad", Limits(min_lines=1))
    assert result.kept == []
    assert result.skips["invariant: stub_parse"] == 1
    bad = next(r for r in result.records if r.get("skip", "").startswith("invariant"))
    assert "boundary" in bad["detail"]  # every violation is kept in the detail


def test_cmd_holes_writes_the_debug_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    git_track(repo)
    row = {"name": "toy/minicalc", "url": "x", "commit_sha": "abcdef0123", "created_at": None,
           "license": "MIT", "stars": 1, "python": "3.12"}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "repos.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cmd_holes(argparse.Namespace(repo="toy/minicalc", strategy="function_body",
                                 min_lines=3, max_lines=40, max_chars=2000))
    lines = (tmp_path / "data" / "debug" / "toy__minicalc_holes.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [(r["file"], r.get("qualname"), r["skip"]) for r in rows] == [
        ("minicalc/stats.py", "mean", None),
        ("minicalc/stats.py", "log_call", None),
        ("tests/test_stats.py", None, "file: test file"),
    ]
    assert rows[0]["target"] == MEAN_TARGET
    out = capsys.readouterr().out
    assert "2 holes kept" in out
    assert "invariant violations:  0" in out


# ---------------------------------------------------------------- B3: covering


def fh_at(start: int, end: int, file: str = "pkg/m.py") -> FileHole:
    """A FileHole for the pure tests (only the file and the lines matter to covering_tests)."""
    return FileHole(file, Hole(start, end, "    ", "function_body", "f"), "")


HANDMADE_MAP = CoverageMap(
    tests_by_line={"pkg/m.py": {3: frozenset({"t::a"}), 4: frozenset({"t::a", "t::b"}), 9: frozenset({"t::c"})}},
    n_files=1, n_lines=3, contexts=frozenset({"t::a", "t::b", "t::c"}),
)


def test_covering_tests_is_the_union_over_the_hole_lines() -> None:
    assert covering_tests(HANDMADE_MAP, fh_at(3, 5)) == {"t::a", "t::b"}  # lines 3, 4 (5: nothing)
    assert covering_tests(HANDMADE_MAP, fh_at(5, 8)) == frozenset()  # no stable test on 5-8
    assert covering_tests(HANDMADE_MAP, fh_at(1, 20)) == {"t::a", "t::b", "t::c"}
    assert covering_tests(HANDMADE_MAP, fh_at(3, 5, file="pkg/other.py")) == frozenset()


def test_find_covered_splits_and_sorts() -> None:
    covered, uncovered = find_covered(HANDMADE_MAP, [fh_at(3, 5), fh_at(5, 8), fh_at(9, 9)])
    assert covered == [CoveredHole(fh_at(3, 5), ("t::a", "t::b")), CoveredHole(fh_at(9, 9), ("t::c",))]
    assert uncovered == [fh_at(5, 8)]


def test_min_median_max() -> None:
    assert min_median_max([5, 0, 2]) == (0, 2, 5)
    assert min_median_max([1, 2, 3, 4]) == (1, 2.5, 4)  # even length: mean of the middle two
    assert min_median_max([]) is None


def toy_layout(tmp_path: Path) -> RepoPaths:
    """A data/ + work/ layout like corpus.py leaves, for repo "toy/minicalc", with B1 already run.

    The toy repo is tracked by git, S holds its 3 tests, and the coverage file is produced by a
    real run_coverage (with the Python running these tests as the repo env).
    """
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    git_track(repo)
    row = {"name": "toy/minicalc", "url": "x", "commit_sha": "abcdef0123", "created_at": None,
           "license": "MIT", "stars": 1, "python": "3.12"}
    (tmp_path / "data" / "tests").mkdir(parents=True)
    (tmp_path / "data" / "repos.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (tmp_path / "data" / "tests" / "toy__minicalc.json").write_text(json.dumps([MEAN, MEAN_EMPTY, LOG]),
                                                                    encoding="utf-8")
    paths = RepoPaths(rid="toy__minicalc", repo=repo, python=Path(sys.executable),
                      tests=tmp_path / "data" / "tests" / "toy__minicalc.json",
                      coverage=tmp_path / "work" / "cov" / "toy__minicalc.coverage",
                      coveragerc=tmp_path / "work" / "cov" / "toy__minicalc.coveragerc")
    run_coverage(paths, timeout=120)
    return paths


def hole_args(**overrides: object) -> argparse.Namespace:
    """The arguments of the holes/covering subcommands for the toy repo, defaults otherwise."""
    values = {"repo": "toy/minicalc", "strategy": "function_body", "min_lines": 3, "max_lines": 40,
              "max_chars": 2000}
    return argparse.Namespace(**{**values, **overrides})


def test_find_covered_on_minicalc(tmp_path: Path) -> None:
    pytest.importorskip("pytest_cov", reason="pip install pytest-cov (dev requirement)")
    paths = toy_layout(tmp_path)
    cmap = load_coverage_map(paths.coverage, paths.repo, frozenset({MEAN, MEAN_EMPTY, LOG}))
    covered, uncovered = find_covered(cmap, find_holes(paths, "function_body", Limits()).kept)
    assert [(c.fh.hole.qualname, c.tests) for c in covered] == [
        ("mean", (MEAN, MEAN_EMPTY)),  # lines 3-5: if / raise / return
        ("log_call", (LOG,)),  # lines 8-10
    ]
    assert uncovered == []


def test_cmd_covering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("pytest_cov", reason="pip install pytest-cov (dev requirement)")
    toy_layout(tmp_path)
    monkeypatch.chdir(tmp_path)
    cmd_covering(hole_args())
    rows = [json.loads(line) for line in
            (tmp_path / "data" / "debug" / "toy__minicalc_covering.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["qualname"], r["n_tests"], r["tests"], r["skip"]) for r in rows] == [
        ("mean", 2, [MEAN, MEAN_EMPTY], None),
        ("log_call", 1, [LOG], None),
    ]
    out = capsys.readouterr().out
    assert "min 1, median 1.5, max 2" in out
    assert "holes with |T_f| = 0:  0" in out
    assert "-> 2 covered holes" in out


def test_cmd_covering_needs_b1_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    row = {"name": "toy/minicalc", "url": "x", "commit_sha": "abc", "created_at": None,
           "license": "MIT", "stars": 1, "python": "3.12"}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "repos.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="run `extract.py coverage --repo toy/minicalc` first"):
        cmd_covering(hole_args())


# ---------------------------------------------------------------- B4: verify

needs_pytest_plugins = pytest.mark.skipif(
    importlib.util.find_spec("pytest_cov") is None or importlib.util.find_spec("pytest_timeout") is None,
    reason="pip install pytest-cov pytest-timeout (dev requirements)")


def covered_toy(tmp_path: Path) -> tuple[RepoPaths, list[CoveredHole]]:
    """The toy layout after B1-B3: its paths and its covered holes [mean, log_call]."""
    paths = toy_layout(tmp_path)
    cmap = load_coverage_map(paths.coverage, paths.repo, frozenset({MEAN, MEAN_EMPTY, LOG}))
    covered, _ = find_covered(cmap, find_holes(paths, "function_body", Limits()).kept)
    return paths, covered


def test_task_id() -> None:
    fh = FileHole("minicalc/stats.py", Hole(3, 5, "    ", "function_body", "mean"), "")
    assert task_id("toy__minicalc", fh) == "toy__minicalc:minicalc/stats.py:mean@L3"


def test_verify_order_is_by_sha256_of_task_id() -> None:
    covered = [CoveredHole(fh_at(i, i + 2), ("t::a",)) for i in (1, 10, 20, 30)]
    order = verify_order("r", covered)
    keys = [hashlib.sha256(task_id("r", c.fh).encode("utf-8")).hexdigest() for c in order]
    assert keys == sorted(keys)
    assert verify_order("r", covered[::-1]) == order  # the input order does not matter


def test_pytest_command(tmp_path: Path) -> None:
    cmd = pytest_command(toy_paths(tmp_path), ("t::a", "t::b"))
    assert cmd[1:4] == ["-m", "pytest", "-x"]
    assert cmd[cmd.index("-o") + 1] == "addopts="
    assert "--timeout=30" in cmd
    assert cmd[-2:] == ["t::a", "t::b"]


def test_stub_source() -> None:
    assert stub_source(STATS, Hole(3, 5, "    ", "function_body", "mean")) == STATS.replace(MEAN_TARGET, "    pass\n")


@needs_pytest_plugins
def test_verify_hole_keeps_mean_and_rejects_log_call(tmp_path: Path) -> None:
    # The worked example of the spec, run for real.
    paths, (mean_hole, log_hole) = covered_toy(tmp_path)
    stats = paths.repo / "minicalc" / "stats.py"
    original = stats.read_bytes()

    mean_verdict = verify_hole(paths, "toy__minicalc", mean_hole, timeout=120)
    assert (mean_verdict.orig_exit, mean_verdict.stub_exit, mean_verdict.reason) == (0, 1, None)
    assert mean_verdict.kept and mean_verdict.tests_runtime_s > 0  # stub: mean returns None, test_mean fails

    log_verdict = verify_hole(paths, "toy__minicalc", log_hole, timeout=120)
    assert (log_verdict.orig_exit, log_verdict.stub_exit) == (0, 0)  # test_log asserts nothing
    assert log_verdict.reason == "verify: tests don't check the result"

    assert stats.read_bytes() == original
    assert git_changes(paths.repo) == []


@needs_pytest_plugins
def test_verify_hole_invalid_test_ids(tmp_path: Path) -> None:
    paths, covered = covered_toy(tmp_path)
    bad = CoveredHole(covered[0].fh, ("tests/test_stats.py::test_does_not_exist",))
    verdict = verify_hole(paths, "toy__minicalc", bad, timeout=120)
    assert verdict.reason == "verify: invalid test ids"
    assert verdict.orig_exit in (4, 5)  # 4 "not found" in current pytest, 5 "no tests collected"


@needs_pytest_plugins
def test_verify_hole_file_changed_since_b2(tmp_path: Path) -> None:
    paths, covered = covered_toy(tmp_path)
    stale = CoveredHole(FileHole(covered[0].fh.file, covered[0].fh.hole, "    return 0\n"), covered[0].tests)
    verdict = verify_hole(paths, "toy__minicalc", stale, timeout=120)
    assert (verdict.reason, verdict.orig_exit) == ("verify: file changed since B2", None)  # nothing run


def test_verify_hole_original_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = toy_checkout(tmp_path)
    fh = find_holes(paths, "function_body", Limits()).kept[0]
    monkeypatch.setattr(extract, "run_tests", lambda paths, tests, timeout: (1, 0.5))
    verdict = verify_hole(paths, "toy__minicalc", CoveredHole(fh, (MEAN,)), timeout=120)
    assert (verdict.reason, verdict.orig_exit, verdict.stub_exit) == ("verify: original fails", 1, None)


def test_verify_hole_restores_the_file_even_if_the_run_is_interrupted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = toy_checkout(tmp_path)
    stats = paths.repo / "minicalc" / "stats.py"
    original = stats.read_bytes()
    fh = find_holes(paths, "function_body", Limits()).kept[0]
    seen = []

    def fake_run_tests(paths: RepoPaths, tests: tuple[str, ...], timeout: int) -> tuple[int, float]:
        seen.append(stats.read_bytes())  # the file as the tests would see it
        if len(seen) == 2:
            raise KeyboardInterrupt  # Ctrl+C during the stub run
        return 0, 0.1

    monkeypatch.setattr(extract, "run_tests", fake_run_tests)
    with pytest.raises(KeyboardInterrupt):
        verify_hole(paths, "toy__minicalc", CoveredHole(fh, (MEAN,)), timeout=120)
    assert seen[0] == original  # run a) on the real code
    assert b"    pass\n" in seen[1]  # run b) on the stub
    assert stats.read_bytes() == original  # restored by the finally block


def test_verify_hole_keeps_encoding_and_crlf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A latin-1 file with Windows line endings: the stub must be written in latin-1 (its cookie
    # stays true) and the original restored byte for byte.
    repo = tmp_path / "repo"
    repo.mkdir()
    original = b"# -*- coding: latin-1 -*-\r\ndef f():\r\n    x = '\xe9'\r\n    return x\r\n"
    (repo / "m.py").write_bytes(original)
    text = decode_source(original)[0]
    hole = Hole(3, 4, "    ", "function_body", "f")
    paths = RepoPaths(rid="r", repo=repo, python=Path(sys.executable), tests=tmp_path / "t.json",
                      coverage=tmp_path / "c", coveragerc=tmp_path / "rc")
    seen = []

    def fake_run_tests(paths: RepoPaths, tests: tuple[str, ...], timeout: int) -> tuple[int, float]:
        seen.append((repo / "m.py").read_bytes())
        return (0 if len(seen) == 1 else 1), 0.1  # passes on the real code, fails on the stub

    monkeypatch.setattr(extract, "run_tests", fake_run_tests)
    verdict = verify_hole(paths, "r", CoveredHole(FileHole("m.py", hole, split(text, hole)[1]), ("t::a",)), 60)
    assert verdict.kept
    assert seen[1] == b"# -*- coding: latin-1 -*-\r\ndef f():\r\n    pass\n"
    assert (repo / "m.py").read_bytes() == original


@needs_pytest_plugins
def test_verify_repo_caps(tmp_path: Path) -> None:
    paths, covered = covered_toy(tmp_path)
    capped = verify_repo(paths, "toy__minicalc", covered, limit=None, max_per_repo=50, max_covering=1, timeout=120)
    assert {v.ch.fh.hole.qualname: (v.reason, v.orig_exit) for v in capped} == {
        "mean": ("verify: too many covering tests", None),  # 2 covering tests > 1: not run at all
        "log_call": ("verify: tests don't check the result", 0),
    }
    assert len(verify_repo(paths, "toy__minicalc", covered, limit=1, max_per_repo=50, max_covering=None,
                           timeout=120)) == 1
    stopped = verify_repo(paths, "toy__minicalc", covered, limit=None, max_per_repo=1, max_covering=None, timeout=120)
    assert sum(v.kept for v in stopped) == 1 and stopped[-1].kept  # stops right after the first kept hole


def test_verify_repo_requires_a_clean_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = toy_checkout(tmp_path)
    covered = [CoveredHole(fh, (MEAN,)) for fh in find_holes(paths, "function_body", Limits()).kept]
    stray = paths.repo / "stray.txt"
    stray.write_text("left over", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not clean before verify"):
        verify_repo(paths, "r", covered, limit=None, max_per_repo=50, max_covering=None, timeout=60)
    stray.unlink()

    def messy_run_tests(paths: RepoPaths, tests: tuple[str, ...], timeout: int) -> tuple[int, float]:
        (paths.repo / "written_by_a_test.txt").write_text("x", encoding="utf-8")  # a test with side effects
        return 0, 0.1

    monkeypatch.setattr(extract, "run_tests", messy_run_tests)
    with pytest.raises(RuntimeError, match="NOT clean after verify"):
        verify_repo(paths, "r", covered, limit=None, max_per_repo=50, max_covering=None, timeout=60)


@needs_pytest_plugins
def test_cmd_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    toy_layout(tmp_path)
    monkeypatch.chdir(tmp_path)
    # The toy repo has no work/envs/ venv: run its tests with the Python running these tests.
    real_repo_paths = extract.repo_paths
    monkeypatch.setattr(extract, "repo_paths",
                        lambda name: dataclasses.replace(real_repo_paths(name), python=Path(sys.executable)))
    cmd_verify(hole_args(limit=None, max_per_repo=50, max_covering=None, timeout=120))
    rows = [json.loads(line) for line in
            (tmp_path / "data" / "debug" / "toy__minicalc_verify.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["qualname"]: (r["kept"], r["reason"]) for r in rows} == {
        "mean": (True, None),
        "log_call": (False, "verify: tests don't check the result"),
    }
    out = capsys.readouterr().out
    assert "KEPT" in out and "REJECT (tests don't check the result)" in out
    assert "1 kept / 2 examined" in out


# ---------------------------------------------------------------- B5: run, check

TOY_RECORD = RepoRecord(name="toy/minicalc", url="x", commit_sha="abcdef0123", created_at=None,
                        license="MIT", stars=1, python="3.12", split="test")

MEAN_TASK = Task(task_id="toy__minicalc:minicalc/stats.py:mean@L3", repo="toy/minicalc", split="train",
                 strategy="function_body", file_path="minicalc/stats.py", qualname="mean", body_start=3,
                 body_end=5, indent="    ", target=MEAN_TARGET, covering_tests=[MEAN, MEAN_EMPTY],
                 tests_runtime_s=0.5, n_target_lines=3)


@pytest.fixture
def toy_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The toy layout after B1, as the current directory, ready for run/check.

    The toy repo has no work/envs/ venv, so its tests run with the Python running these tests,
    and install_coverage is disabled: it would otherwise install packages into THIS environment.
    check_tools is disabled too: the toy pipeline never calls uv (only install_coverage does), so
    the tests must not require uv on the machine running them. Its own test restores it.
    """
    toy_layout(tmp_path)
    monkeypatch.chdir(tmp_path)
    real_repo_paths = extract.repo_paths
    monkeypatch.setattr(extract, "repo_paths",
                        lambda name: dataclasses.replace(real_repo_paths(name), python=Path(sys.executable)))
    monkeypatch.setattr(extract, "install_coverage", lambda paths, version: None)
    monkeypatch.setattr(extract, "check_tools", lambda: None)
    return tmp_path


REAL_CHECK_TOOLS = extract.check_tools  # captured at import, before any fixture replaces it


def run_args(**overrides: object) -> argparse.Namespace:
    """The arguments of the `run` subcommand, with defaults suited to the toy repo."""
    values = {"repo": None, "strategy": "function_body", "min_lines": 3, "max_lines": 40, "max_chars": 2000,
              "limit": None, "max_per_repo": 50, "max_covering": None, "timeout": 120, "suite_timeout": 300,
              "reuse_coverage": True}
    return argparse.Namespace(**{**values, **overrides})


def test_task_round_trip() -> None:
    assert Task.from_dict(json.loads(json.dumps(MEAN_TASK.to_dict()))) == MEAN_TASK


@needs_pytest_plugins
def test_make_task(tmp_path: Path) -> None:
    paths, covered = covered_toy(tmp_path)
    verdict = verify_hole(paths, "toy__minicalc", covered[0], timeout=120)
    task = make_task(TOY_RECORD, "function_body", verdict)
    assert task.task_id == "toy__minicalc:minicalc/stats.py:mean@L3"
    assert (task.repo, task.split, task.strategy) == ("toy/minicalc", "test", "function_body")  # split from the repo
    assert (task.file_path, task.qualname, task.body_start, task.body_end, task.n_target_lines) == \
           ("minicalc/stats.py", "mean", 3, 5, 3)
    assert task.target == MEAN_TARGET
    assert task.covering_tests == [MEAN, MEAN_EMPTY]
    assert task.tests_runtime_s > 0


@needs_pytest_plugins
def test_load_parts_and_evaluate_answer(toy_project: Path) -> None:
    prefix, target, suffix = load_parts(MEAN_TASK)
    assert target == MEAN_TARGET
    assert prefix + target + suffix == STATS
    stats = toy_project / "work" / "repos" / "toy__minicalc" / "minicalc" / "stats.py"
    original = stats.read_bytes()
    # The reward: 0 = every covering test passes with this answer.
    assert evaluate_answer(MEAN_TASK, MEAN_TARGET, 120)[0] == 0
    assert evaluate_answer(MEAN_TASK, "    pass\n", 120)[0] == 1
    assert evaluate_answer(MEAN_TASK, "    return 0\n", 120)[0] == 1  # wrong: mean([1, 2, 3]) == 0
    other_correct = "    if len(xs) == 0:\n        raise ValueError('no data')\n    return sum(xs) / len(xs)\n"
    assert evaluate_answer(MEAN_TASK, other_correct, 120)[0] == 0  # another correct answer also passes
    assert stats.read_bytes() == original


def test_load_parts_detects_a_moved_checkout(toy_project: Path) -> None:
    stats = toy_project / "work" / "repos" / "toy__minicalc" / "minicalc" / "stats.py"
    stats.write_text(STATS.replace("empty list", "nothing to average"), encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError, match="does not match the task"):
        load_parts(MEAN_TASK)


@needs_pytest_plugins
def test_run_repo_funnel(toy_project: Path) -> None:
    tasks, stats = run_repo(TOY_RECORD, RunOptions(reuse_coverage=True))
    assert [t.qualname for t in tasks] == ["mean"]
    assert {k: stats[k] for k in ["n_py_files", "n_files", "n_holes", "n_length_ok", "n_covered",
                                  "n_verified", "n_kept"]} == {
        "n_py_files": 3, "n_files": 2, "n_holes": 2, "n_length_ok": 2, "n_covered": 2,
        "n_verified": 2, "n_kept": 1,
    }
    assert stats["rejections"] == {"file: test file": 1, "verify: tests don't check the result": 1}
    assert (stats["split"], stats["error"]) == ("test", None)


@needs_pytest_plugins
def test_run_repo_measures_coverage_unless_reused(toy_project: Path) -> None:
    cov = toy_project / "work" / "cov" / "toy__minicalc.coverage"
    cov.unlink()
    tasks, _ = run_repo(TOY_RECORD, RunOptions(reuse_coverage=True))  # no file to reuse: B1 runs
    assert cov.exists() and [t.qualname for t in tasks] == ["mean"]


@needs_pytest_plugins
def test_cmd_run_is_resumable(toy_project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tasks_path = toy_project / "data" / "tasks.jsonl"
    stats_path = toy_project / "data" / "extract_stats.jsonl"
    cmd_run(run_args())
    assert [row["qualname"] for row in read_jsonl(tasks_path)] == ["mean"]
    assert [row["n_kept"] for row in read_jsonl(stats_path)] == [1]
    assert "1 tasks (1 train, 0 test)" in capsys.readouterr().out

    cmd_run(run_args())  # done already: nothing redone, no duplicate
    assert "1 repos already done, 0 to do" in capsys.readouterr().out
    assert len(read_jsonl(tasks_path)) == 1 and len(read_jsonl(stats_path)) == 1

    # A task whose repo has no stats line comes from an interrupted run: dropped at the next start.
    append_jsonl_rows(tasks_path, [{**MEAN_TASK.to_dict(), "repo": "other/repo", "task_id": "other"}])
    cmd_run(run_args())
    assert "dropped 1 tasks left by an interrupted run" in capsys.readouterr().out
    assert [row["repo"] for row in read_jsonl(tasks_path)] == ["toy/minicalc"]


def test_cmd_run_records_a_broken_repo(toy_project: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    def broken(record: RepoRecord, opts: RunOptions, report: object) -> None:
        raise RuntimeError("the test suite exceeded 300s under coverage")

    monkeypatch.setattr(extract, "run_repo", broken)
    cmd_run(run_args())
    (row,) = read_jsonl(toy_project / "data" / "extract_stats.jsonl")
    assert row["error"] == "RuntimeError: the test suite exceeded 300s under coverage"
    assert read_jsonl(toy_project / "data" / "tasks.jsonl") == []
    assert "ERROR: RuntimeError" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["coverage", "uv"])
def test_cmd_run_stops_before_any_repo_when_a_tool_is_missing(
        toy_project: Path, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    # Regression: run with the system Python (no coverage) once marked all 126 repos of the corpus
    # as done with the same error. A missing tool must stop the run and write nothing.
    monkeypatch.setattr(extract, "check_tools", REAL_CHECK_TOOLS)  # undo the fixture's no-op
    real_which = extract.shutil.which
    monkeypatch.setattr(extract.shutil, "which",  # git and uv present unless this test removes one
                        lambda tool: None if tool == missing else (real_which(tool) or f"/usr/bin/{tool}"))
    if missing == "coverage":
        def no_coverage() -> str:
            raise RuntimeError("coverage is not installed in this Python")
        monkeypatch.setattr(extract, "coverage_version", no_coverage)
    with pytest.raises(RuntimeError, match=missing):
        cmd_run(run_args())
    assert not (toy_project / "data" / "extract_stats.jsonl").exists()
    assert not (toy_project / "data" / "tasks.jsonl").exists()


@needs_pytest_plugins
def test_cmd_check(toy_project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(LookupError, match="no tasks"):
        cmd_check(argparse.Namespace(task_id=None, timeout=120))
    cmd_run(run_args())
    capsys.readouterr()
    cmd_check(argparse.Namespace(task_id=None, timeout=120))
    out = capsys.readouterr().out
    assert "> " + "    if not xs:" in out  # the target is shown
    assert "rebuilt with the stored target: exit 0" in out
    assert "rebuilt with the `pass` stub:   exit 1" in out
    assert "check OK" in out
    with pytest.raises(LookupError, match="no task 'nope'"):
        cmd_check(argparse.Namespace(task_id="nope", timeout=120))
