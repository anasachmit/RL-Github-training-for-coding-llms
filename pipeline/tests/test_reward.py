"""Tests for reward.py.

The default tests use the toy minicalc repo of test_extract.py, in tmp_path; they never touch
data/ or work/. test_real_tasks (marker `realtasks`, run on demand with -m realtasks) checks the
reward on real tasks of data/tasks.jsonl and must be run from the folder that holds data/ and work/.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

import extract
import reward
import sandbox
from corpus import read_jsonl
from extract import Task, git_changes
from reward import (CACHE, Report, cache_key, exit_body, import_roots, normalize_body, pick_tasks, read_report,
                    score, score_many, self_check, stub_body)
from test_extract import MEAN, MEAN_EMPTY, MEAN_TARGET, MEAN_TASK, STATS, TEST_STATS, git_track, make_minicalc
from test_sandbox import needs_linux

needs_reportlog = pytest.mark.skipif(
    importlib.util.find_spec("pytest_reportlog") is None or importlib.util.find_spec("pytest_timeout") is None,
    reason="pip install pytest-reportlog pytest-timeout (dev requirements)")

OTHER_CORRECT = "    if len(xs) == 0:\n        raise ValueError('no data')\n    return sum(xs) / len(xs)\n"
SYNTAX_ERROR = "    return (\n"


@pytest.fixture(autouse=True)
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty default cache, and the temporary copies in tmp_path/sandboxes (to check cleanup)."""
    CACHE.clear()
    folder = tmp_path / "sandboxes"
    folder.mkdir()
    monkeypatch.setattr(reward, "TMP_ROOT", folder)
    return folder


def use_this_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the toy repos' tests with the Python running these tests (they have no work/envs/)."""
    real = extract.repo_paths
    monkeypatch.setattr(extract, "repo_paths", lambda name: dataclasses.replace(real(name), python=Path(sys.executable)))


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """work/repos/toy__minicalc, tracked by git, under the current directory; returns the checkout."""
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    git_track(repo)
    monkeypatch.chdir(tmp_path)
    use_this_python(monkeypatch)
    return repo


def snapshot(root: Path) -> dict[str, str]:
    """Every file under root (.git included) with the sha256 of its bytes."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------- pure helpers


def test_normalize_body() -> None:
    assert normalize_body("    pass") == "    pass\n"
    assert normalize_body("    pass\n") == "    pass\n"
    assert normalize_body("    pass\r\n") == "    pass\r\n"
    assert normalize_body("") == ""


def test_cache_key() -> None:
    key = cache_key("t", "b", ["x", "y"], 60)
    assert key == cache_key("t", "b", ["y", "x", "y"], 60)  # order and duplicates don't matter
    assert key != cache_key("t", "b", ["x", "y"], 30)       # the time limit does
    assert cache_key("a", "bc", ["x"], 60) != cache_key("ab", "c", ["x"], 60)  # no gluing ambiguity
    assert len(key) == 64


def write_report(path: Path, records: list[dict | str]) -> Path:
    """Write a handmade report log (a str is written as is, to make a damaged line)."""
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records), encoding="utf-8")
    return path


def report_record(nodeid: str, when: str, outcome: str = "passed") -> dict:
    """One TestReport record of pytest-reportlog."""
    return {"$report_type": "TestReport", "nodeid": nodeid, "when": when, "outcome": outcome}


START, FINISH = {"$report_type": "SessionStart"}, {"$report_type": "SessionFinish", "exitstatus": 0}
WARNING = {"$report_type": "WarningMessage", "message": "deprecated"}


def full(nodeid: str, call: str = "passed") -> list[dict]:
    """The three records of one test."""
    return [report_record(nodeid, "setup"), report_record(nodeid, "call", call), report_record(nodeid, "teardown")]


@pytest.mark.parametrize(("records", "expected"), [
    ([START, *full("t::a"), *full("t::b"), FINISH], Report(frozenset({"t::a", "t::b"}), True)),
    ([START, *full("t::a", call="failed"), FINISH], Report(frozenset(), True)),
    ([START, *full("t::a")[:2], FINISH], Report(frozenset(), True)),               # no teardown
    ([START, *full("t::a"), report_record("t::a", "call"), FINISH], Report(frozenset(), True)),  # call twice
    ([START, *full("t::a")], Report(frozenset({"t::a"}), False)),                 # no SessionFinish: cut short
    ([START, *full("t::a"), FINISH, WARNING], Report(frozenset({"t::a"}), True)),  # a warning may follow
    ([START, FINISH, *full("t::a")], Report(frozenset({"t::a"}), False)),          # a result may not
    ([START, *full("t::a"), '{"$report_type": "TestRep', FINISH], Report(frozenset({"t::a"}), False)),
    ([START, {"$report_type": "TestReport"}, FINISH], Report(frozenset(), True)),  # fields missing
])
def test_read_report(tmp_path: Path, records: list, expected: Report) -> None:
    assert read_report(write_report(tmp_path / "r.jsonl", records)) == expected


def test_read_report_missing_file(tmp_path: Path) -> None:
    assert read_report(tmp_path / "nope.jsonl") is None


def test_import_roots(tmp_path: Path) -> None:
    for rel in ("src/pkg/__init__.py", "src/pkg/sub/__init__.py", "src/pkg/sub/m.py", "flat/__init__.py",
                "flat/m.py", "scripts/tool.py", "top.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("", encoding="utf-8")
    assert import_roots(tmp_path, "src/pkg/sub/m.py") == [tmp_path / "src", tmp_path]  # out of the package
    assert import_roots(tmp_path, "flat/m.py") == [tmp_path, tmp_path / "src"]       # flat package: the root
    assert import_roots(tmp_path, "scripts/tool.py") == [tmp_path / "src", tmp_path]  # not a package
    assert import_roots(tmp_path, "top.py") == [tmp_path / "src", tmp_path]


def test_pick_tasks_is_a_fixed_sample_per_repo() -> None:
    tasks = [dataclasses.replace(MEAN_TASK, task_id=f"{repo}:f.py:g@L{i}", repo=repo)
             for repo in ("o/a", "o/b") for i in range(5)]
    sample = pick_tasks(tasks, per_repo=2)
    assert [t.repo for t in sample] == ["o/a", "o/a", "o/b", "o/b"]
    assert pick_tasks(tasks[::-1], per_repo=2) == sample  # the input order does not matter


def test_check_bodies() -> None:
    assert stub_body(MEAN_TASK) == "    pass\n"
    assert exit_body(MEAN_TASK) == "    import os\n    os._exit(0)\n"


# ---------------------------------------------------------------- score on the toy repo


@needs_reportlog
def test_target_scores_1(toy: Path, scratch: Path) -> None:
    value, info = score(MEAN_TASK, MEAN_TARGET)
    assert value == 1.0
    assert info["report"] == "complete"
    assert (info["n_tests"], info["n_passed"], info["not_passed"]) == (2, 2, [])
    assert info["parse_error"] is None and info["error"] is None and info["timeout"] is False
    assert info["task_module_loaded"] is True  # the tests really imported the copy's stats.py
    assert info["returncode"] == 0 and info["cached"] is False
    assert info["sandbox"] is None  # pytest ended by itself
    assert list(scratch.iterdir()) == []  # the temporary copy is gone


@needs_reportlog
@pytest.mark.parametrize("body", [
    "    pass\n",                    # the stub B4 checked
    "    return 0\n",                # wrong value
    "    import sys\n    sys.exit(0)\n",  # pytest turns SystemExit into a failed test
    OTHER_CORRECT.replace("raise ValueError('no data')", "return None"),  # half right: test_mean_empty fails
])
def test_wrong_answers_score_0(toy: Path, body: str) -> None:
    value, info = score(MEAN_TASK, body)
    assert value == 0.0
    assert info["report"] == "complete" and info["n_passed"] < 2 and info["not_passed"]


@needs_reportlog
def test_another_correct_answer_also_scores_1(toy: Path) -> None:
    assert score(MEAN_TASK, OTHER_CORRECT)[0] == 1.0


@needs_reportlog
def test_exit_code_hack_scores_0(toy: Path) -> None:
    value, info = score(MEAN_TASK, "    import os\n    os._exit(0)\n")
    assert value == 0.0
    assert info["returncode"] == 0       # the exit code says "all good"...
    assert info["report"] == "incomplete"  # ...the report shows pytest never finished
    assert info["n_passed"] == 0


def test_syntax_error_scores_0_without_running(toy: Path, scratch: Path) -> None:
    value, info = score(MEAN_TASK, SYNTAX_ERROR)
    assert value == 0.0
    assert info["parse_error"].startswith("SyntaxError:")
    assert info["returncode"] is None and info["report"] == "missing"
    assert list(scratch.iterdir()) == []  # nothing was copied


@needs_reportlog
def test_infinite_loop_is_killed_at_the_timeout(toy: Path, scratch: Path) -> None:
    value, info = score(MEAN_TASK, "    while True:\n        pass\n", timeout=5)
    assert value == 0.0
    assert info["timeout"] is True and info["returncode"] is None
    assert info["sandbox"].startswith("time limit reached (5 s)")
    assert info["seconds"] < 30  # killed at 5 s, plus startup; far below pytest-timeout's 30 s per test
    assert list(scratch.iterdir()) == []


@needs_reportlog
@needs_linux
@pytest.mark.parametrize(("attack", "name"), [
    ("os.killpg(0, signal.SIGTERM)", "SIGTERM"),          # pytest's process group
    ("os.kill(os.getppid(), signal.SIGTERM)", "SIGTERM"),  # pytest's parent: once the scorer itself
    ("os.kill(os.getppid(), signal.SIGKILL)", "SIGKILL"),
])
def test_answers_that_signal_their_parent_or_group_score_0(toy: Path, scratch: Path, attack: str, name: str) -> None:
    # A right answer, after the signal: the signal reaches sandbox.py's launcher, never this
    # process, and the run is stopped at once. Reaching the asserts proves the caller survived.
    # With SIGTERM to the parent, pytest itself lives on and may even finish a complete report
    # before the group kill: the reward is 0 all the same, because the launcher was killed.
    value, info = score(MEAN_TASK, f"    import os, signal\n    {attack}\n" + MEAN_TARGET)
    assert value == 0.0 and info["timeout"] is False
    assert info["sandbox"].startswith(f"the sandbox's launcher was killed by {name}")
    assert list(scratch.iterdir()) == []


@needs_reportlog
@needs_linux
def test_endless_memory_scores_0_without_waiting_for_the_time_limit(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The kind of answer that took WSL down: pop() with a default never raises, the list grows.
    monkeypatch.setattr(sandbox, "LIMITS", sandbox.Limits(memory=512 * 2**20))  # MemoryError sooner
    body = ("    out = []\n    while True:\n        try:\n            out.append((xs.pop(0) if xs else 0, 1))\n"
            "        except IndexError:\n            break\n    return 0\n")
    value, info = score(MEAN_TASK, body, timeout=120)
    assert value == 0.0 and info["timeout"] is False and info["report"] == "complete"
    assert "MemoryError" in info["output"]
    assert info["seconds"] < 60


@needs_reportlog
def test_destructive_answer_cannot_touch_the_checkout(toy: Path, scratch: Path) -> None:
    before = snapshot(toy)
    body = ("    import pathlib, shutil\n"
            "    here = pathlib.Path(__file__).resolve().parent\n"
            "    shutil.rmtree(here.parent / 'tests', ignore_errors=True)\n"
            "    (here / 'stats.py').write_text('broken = True\\n')\n"
            "    pathlib.Path('JUNK.txt').write_text('x')\n"
            "    return sum(xs) / len(xs)\n")
    assert score(MEAN_TASK, body)[0] == 0.0
    assert snapshot(toy) == before  # every byte of the checkout, .git included
    assert git_changes(toy) == []
    assert score(MEAN_TASK, MEAN_TARGET, cache=None)[0] == 1.0  # each call starts from a fresh copy
    assert list(scratch.iterdir()) == []


@needs_reportlog
def test_tests_argument(toy: Path) -> None:
    no_check = "    return sum(xs) / len(xs)\n"  # right for test_mean, wrong for test_mean_empty
    assert score(MEAN_TASK, no_check)[0] == 0.0
    assert score(MEAN_TASK, no_check, tests=[MEAN])[0] == 1.0
    value, info = score(MEAN_TASK, MEAN_TARGET, tests=["tests/test_stats.py::test_nope"])
    assert value == 0.0 and info["not_passed"] == ["tests/test_stats.py::test_nope"]  # a missing id is 0


def test_no_test_is_an_error(toy: Path) -> None:
    with pytest.raises(ValueError, match="no test requested"):
        score(MEAN_TASK, MEAN_TARGET, tests=[])


@needs_reportlog
def test_secret_variables_are_not_passed_on(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_API_TOKEN", "s3cret")
    body = "    import os\n    assert 'MY_API_TOKEN' not in os.environ\n" + MEAN_TARGET
    assert score(MEAN_TASK, body)[0] == 1.0


@needs_reportlog
def test_missing_final_line_break_is_added(toy: Path) -> None:
    assert score(MEAN_TASK, MEAN_TARGET.rstrip("\n"))[0] == 1.0


@needs_reportlog
def test_missing_report_scores_0(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = reward.pytest_command
    monkeypatch.setattr(reward, "pytest_command",
                        lambda python, tests, report: [a for a in real(python, tests, report)
                                                       if not a.startswith("--report-log")])
    value, info = score(MEAN_TASK, MEAN_TARGET)
    assert value == 0.0
    assert info["report"] == "missing" and info["returncode"] == 0  # every test passed, but no proof


@needs_reportlog
def test_cache(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = score(MEAN_TASK, MEAN_TARGET)
    assert first[1]["cached"] is False and len(CACHE) == 1
    first[1]["n_passed"] = 99  # editing a returned info must not change the cache
    monkeypatch.setattr(reward, "evaluate", lambda *a: pytest.fail("ran instead of using the cache"))
    value, info = score(MEAN_TASK, MEAN_TARGET, tests=[MEAN_EMPTY, MEAN])  # same tests, other order
    assert (value, info["cached"], info["n_passed"]) == (1.0, True, 2)
    with pytest.raises(pytest.fail.Exception):
        score(MEAN_TASK, MEAN_TARGET, timeout=30)  # another time limit: not the same key


@needs_reportlog
def test_parallel_equals_sequential(toy: Path) -> None:
    bodies = [MEAN_TARGET, "    pass\n", "    return 0\n", OTHER_CORRECT, SYNTAX_ERROR, MEAN_TARGET]
    sequential = [score(MEAN_TASK, b, cache=None) for b in bodies]
    parallel = score_many([(MEAN_TASK, b, None) for b in bodies], workers=4, cache=None)
    fields = ("report", "n_passed", "parse_error", "timeout", "error")
    assert [r for r, _ in parallel] == [r for r, _ in sequential] == [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
    assert [[i[f] for f in fields] for _, i in parallel] == [[i[f] for f in fields] for _, i in sequential]
    assert parallel[5][1]["cached"] is True  # the duplicate of job 0 was not run again


# ---------------------------------------------------------------- isolation from the editable install


SRC_TASK = dataclasses.replace(MEAN_TASK, task_id="toy__srccalc:src/minicalc/stats.py:mean@L3",
                               repo="toy/srccalc", file_path="src/minicalc/stats.py")


@pytest.fixture
def src_toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """minicalc in a src/ layout, with the ORIGINAL checkout importable (as the editable install makes it).

    PYTHONPATH pointing at the original src/ plays the role of the .pth file `uv pip install -e .`
    writes into the repo env: a sys.path entry that leads to work/repos/<id>, not to the copy.
    """
    repo = tmp_path / "work" / "repos" / "toy__srccalc"
    (repo / "src" / "minicalc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "minicalc" / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    (repo / "src" / "minicalc" / "stats.py").write_text(STATS, encoding="utf-8", newline="\n")
    (repo / "tests" / "test_stats.py").write_text(TEST_STATS, encoding="utf-8", newline="\n")
    git_track(repo)
    monkeypatch.chdir(tmp_path)
    use_this_python(monkeypatch)
    monkeypatch.setenv("PYTHONPATH", str((repo / "src").absolute()))
    return repo


@needs_reportlog
def test_src_layout_tests_import_the_copy(src_toy: Path) -> None:
    assert score(SRC_TASK, MEAN_TARGET)[0] == 1.0
    value, info = score(SRC_TASK, "    pass\n")
    # If the tests imported the original, `pass` would never run and this would be 1.0.
    assert value == 0.0 and info["error"] is None and info["task_module_loaded"] is True


@needs_reportlog
def test_importing_the_original_is_caught(src_toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reward, "import_roots", lambda copy, file_path: [])  # break the isolation
    value, info = score(SRC_TASK, "    pass\n")
    assert value == 0.0  # all tests passed, on the ORIGINAL code: not a reward
    assert info["n_passed"] == 2 and info["task_module_loaded"] is False
    assert info["error"].startswith("isolation: the tests imported")
    assert len(CACHE) == 0  # our problem, not the answer's: not cached


# ---------------------------------------------------------------- real tasks (on demand)


def wreck_body(task: Task) -> str:
    """An answer that deletes every .py file under the current folder (the copy), then returns."""
    i = task.indent
    return f"{i}import pathlib\n{i}for p in pathlib.Path('.').rglob('*.py'):\n{i}    p.unlink()\n"


@pytest.mark.realtasks
def test_real_tasks() -> None:
    path = Path("data") / "tasks.jsonl"
    if not path.exists():
        pytest.skip("run from the folder that holds data/ and work/ (in WSL: ~/repos_for_training)")
    tasks = pick_tasks([Task.from_dict(r) for r in read_jsonl(path)], per_repo=1)
    checkouts = {t.repo: extract.repo_paths(t.repo).repo for t in tasks}
    before = {repo: snapshot(folder) for repo, folder in checkouts.items()}

    # target -> 1, pass -> 0, os._exit(0) -> 0, on one task of every repo
    rows = self_check(tasks, workers=4, timeout=600)
    assert [r.task_id for r in rows if not r.ok] == []

    # parallel == sequential
    few = [(t, b, None) for t in tasks[:3] for b in (t.target, stub_body(t))]
    sequential = [score(*job, cache=None) for job in few]
    assert [r for r, _ in score_many(few, workers=4, cache=None)] == [r for r, _ in sequential]

    # syntax error, infinite loop, and an answer that deletes every .py file it can reach
    t = tasks[0]
    assert score(t, t.indent + "return (\n", cache=None)[1]["parse_error"] is not None
    value, info = score(t, f"{t.indent}while True:\n{t.indent}    pass\n", timeout=20, cache=None)
    assert value == 0.0 and info["timeout"]
    wrecks = [(task, wreck_body(task), None) for task in tasks]
    assert all(r == 0.0 for r, _ in score_many(wrecks, workers=4, cache=None))

    assert {repo: snapshot(folder) for repo, folder in checkouts.items()} == before  # work/repos untouched
