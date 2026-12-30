"""Tests for oracle.py, and the proof that reward.score imports the temporary copy.

The toy tests run the minicalc repo (plus a few small modules written here) in tmp_path, never
data/ or work/. The src-layout tests build a real virtual environment in which the toy package
is installed in editable mode, the way corpus.py build installs every repo (`uv pip install -e .`).
test_real_src_layout_task (marker `realtasks`) does the same check on a real src-layout task.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

import extract
import oracle
import reward
from corpus import read_jsonl
from extract import Task
from holes import iter_functions, parse
from oracle import (REPLAY_SOURCE, calls_path, check, file_split, function_info, load_record, record,
                    relative_sys_path, summary_lines, call_test_files, validity, verdict, write_record)
from test_extract import LOG, MEAN, MEAN_EMPTY, MEAN_TARGET, MEAN_TASK, STATS, git_track, make_minicalc
from test_mutants import fresh  # noqa: F401 - fixture: empty caches, sandboxes in tmp_path
from test_reward import needs_reportlog, use_this_python
from test_sandbox import needs_linux

MISC = '''import time


def apply(f, x):
    """Call f on x."""
    return f(x)


def now_ns():
    """The current time."""
    return time.time_ns()


def countdown(n):
    """Yield n, n-1, ..., 1."""
    while n > 0:
        yield n
        n -= 1


async def add_later(a, b):
    """Add a and b, asynchronously."""
    return a + b


def logged(f):
    """A decorator without functools.wraps: the function hides in its closure."""
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)
    return wrapper


@logged
def triple(x):
    """Three times x."""
    return 3 * x


def describe(first, *rest, sep="-", **extra):
    """Join the values with sep, then the extra keywords."""
    return sep.join(map(str, (first,) + rest)) + str(sorted(extra.items()))


class Refused(Exception):
    """An exception whose __init__ takes no message: pickle cannot rebuild it."""

    def __init__(self):
        super().__init__("refused")


def is_refused(error):
    """Whether an error is a Refused."""
    return isinstance(error, Refused)


NOTES = []


def remember(note):
    """Keep a note in the module's list (its only effect: no result, no change to its argument)."""
    NOTES.append(note)
'''

# A script outside any package, loaded by its path the way some tests do.
SCRIPT = '''def shout(text):
    """Upper-case text with a bang."""
    return text.upper() + "!"
'''

STACK = '''class Stack:
    """A stack of items."""

    def __init__(self):
        self.items = []

    def push(self, item):
        """Put an item on top."""
        self.items.append(item)

    def size(self):
        """How many items."""
        return len(self.items)
'''

TEST_MISC = '''import asyncio
import importlib.util
import pathlib

from minicalc.misc import NOTES, Refused, add_later, apply, countdown, describe, is_refused, now_ns, remember, triple
from minicalc.stack import Stack

SPEC = importlib.util.spec_from_file_location(
    "loose_script", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "loose_script.py")
LOOSE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOOSE)


def test_apply():
    assert apply(lambda v: v + 1, 1) == 2


def test_now():
    assert now_ns() > 0


def test_countdown():
    assert list(countdown(3)) == [3, 2, 1]


def test_add_later():
    assert asyncio.run(add_later(2, 3)) == 5


def test_triple():
    assert triple(2) == 6


def test_describe():
    assert describe(1, 2, sep="+", x=1) == "1+2[('x', 1)]"


def test_push():
    s = Stack()
    s.push(1)
    s.push(2)
    assert s.size() == 2


def test_refused():
    assert is_refused(Refused())


def test_shout():
    assert LOOSE.shout("hi") == "HI!"


def test_remember():
    remember("a")
    assert NOTES == ["a"]
'''

SOURCES = {"minicalc/misc.py": MISC, "minicalc/stack.py": STACK, "minicalc/stats.py": STATS,
           "scripts/loose_script.py": SCRIPT}


def toy_task(file_path: str, qualname: str, test: str) -> Task:
    """The function_body task of a toy function: its body after the docstring."""
    source = SOURCES[file_path]
    node = next(n for n, q in iter_functions(parse(source).body) if q == qualname)
    start, end = node.body[1].lineno, node.end_lineno
    lines = source.splitlines(keepends=True)
    indent = lines[start - 1][:len(lines[start - 1]) - len(lines[start - 1].lstrip())]
    return dataclasses.replace(MEAN_TASK, task_id=f"toy__minicalc:{file_path}:{qualname}@L{start}",
                               file_path=file_path, qualname=qualname, body_start=start, body_end=end,
                               indent=indent, target="".join(lines[start - 1:end]), n_target_lines=end - start + 1,
                               covering_tests=[test])


LOG_TASK = toy_task("minicalc/stats.py", "log_call", LOG)
PUSH_TASK = toy_task("minicalc/stack.py", "Stack.push", "tests/test_misc.py::test_push")
APPLY_TASK = toy_task("minicalc/misc.py", "apply", "tests/test_misc.py::test_apply")
NOW_TASK = toy_task("minicalc/misc.py", "now_ns", "tests/test_misc.py::test_now")
COUNTDOWN_TASK = toy_task("minicalc/misc.py", "countdown", "tests/test_misc.py::test_countdown")
ADD_TASK = toy_task("minicalc/misc.py", "add_later", "tests/test_misc.py::test_add_later")
TRIPLE_TASK = toy_task("minicalc/misc.py", "triple", "tests/test_misc.py::test_triple")
DESCRIBE_TASK = toy_task("minicalc/misc.py", "describe", "tests/test_misc.py::test_describe")
REFUSED_TASK = toy_task("minicalc/misc.py", "is_refused", "tests/test_misc.py::test_refused")
SHOUT_TASK = toy_task("scripts/loose_script.py", "shout", "tests/test_misc.py::test_shout")
REMEMBER_TASK = toy_task("minicalc/misc.py", "remember", "tests/test_misc.py::test_remember")


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The toy repo with misc.py, stack.py and their tests, as the current folder."""
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    (repo / "scripts").mkdir()
    for rel, text in (("minicalc/misc.py", MISC), ("minicalc/stack.py", STACK), ("tests/test_misc.py", TEST_MISC),
                      ("scripts/loose_script.py", SCRIPT)):
        (repo / rel).write_text(text, encoding="utf-8", newline="\n")
    git_track(repo)
    monkeypatch.chdir(tmp_path)
    use_this_python(monkeypatch)
    return tmp_path


def namespace(source: str) -> dict:
    """The functions of a script's source, without running its main."""
    scope: dict = {"__name__": "not_main"}
    exec(compile(source, "<oracle script>", "exec"), scope)
    return scope


# ---------------------------------------------------------------- pure helpers


def test_calls_path() -> None:
    path = calls_path("o__r:pkg/m.py:f@L3", Path("data/calls"))
    assert path.parent == Path("data/calls") and path.suffix == ".pkl" and len(path.stem) == 16
    assert calls_path("o__r:pkg/m.py:f@L3", Path("data/calls")) == path
    assert calls_path("o__r:pkg/m.py:f@L4", Path("data/calls")) != path


def test_function_info(toy: Path) -> None:
    assert function_info(MEAN_TASK) == (1, False)
    assert function_info(TRIPLE_TASK) == (33, False)    # decorated: the decorator's line, as co_firstlineno
    assert function_info(COUNTDOWN_TASK) == (14, True)  # it yields
    assert function_info(PUSH_TASK) == (7, False)
    with pytest.raises(LookupError):
        function_info(dataclasses.replace(MEAN_TASK, qualname="nope"))


def test_a_nested_yield_does_not_make_a_generator() -> None:
    node = ast.parse("def f():\n    def g():\n        yield 1\n    return list(g())\n").body[0]
    assert not any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in oracle.own_nodes(node))


def test_relative_sys_path(tmp_path: Path) -> None:
    copy = tmp_path / "repo"
    (copy / "src").mkdir(parents=True)
    entries = [str(copy / "src"), "", str(copy), str(tmp_path / "elsewhere"), str(copy / "tests"), str(copy / "src")]
    assert relative_sys_path(entries, copy) == ["src", ".", "tests"]
    assert relative_sys_path(None, copy) == []


@pytest.mark.parametrize(("rows", "n", "timed_out", "died", "expected"), [
    ([{"status": "agree"}, {"status": "agree"}], 2, False, None, (True, 2, None)),
    ([{"status": "agree"}, {"status": "mismatch", "detail": "x"}], 2, False, None, (False, 2, "call 2/2: x")),
    ([{"status": "unloadable", "detail": "?"}, {"status": "agree"}], 2, False, None, (True, 1, None)),
    ([{"status": "unloadable", "detail": "?"}], 1, False, None, (None, 0, None)),
    ([{"status": "agree"}], 2, False, None, (False, 1, "call 2/2: the replay process died (os._exit, a crash)")),
    ([], 1, False, "the command was killed by SIGSEGV",  # sandbox.Outcome.reason, when there is one
     (False, 0, "call 1/1: the replay process died (the command was killed by SIGSEGV)")),
    ([{"status": "agree"}], 1, False, "the sandbox's launcher was killed by SIGTERM",  # every call done
     (False, 1, "the replay process died after its last call (the sandbox's launcher was killed by SIGTERM)")),
    ([], 1, True, None, (False, 0, "call 1/1: the replay hit its time limit")),
    ([{"status": "load_error", "detail": "ImportError: x"}], 3, False, None,
     (False, 0, "cannot load the function: ImportError: x")),
])
def test_verdict(rows: list[dict], n: int, timed_out: bool, died: str | None, expected: tuple) -> None:
    assert verdict(rows, n, timed_out, died) == expected


class Plain:
    """An object without __eq__: equal state, but == compares identities."""

    def __init__(self, v: int) -> None:
        self.v = v


class Angry:
    """An object whose == raises."""

    def __eq__(self, other: object) -> bool:
        raise TypeError("no comparing")


def test_same_compares_values_then_pickles_then_reprs() -> None:
    same = namespace(REPLAY_SOURCE)["same"]
    assert same(2, 2.0) and same([1, {"a": 2}], [1, {"a": 2}])
    assert same(math.nan, math.nan)                 # not ==, but the same pickled value
    assert same(Plain(1), Plain(1)) and not same(Plain(1), Plain(2))
    assert not same(None, "x") and not same(1, 2)
    assert not same(Angry(), 1)
    assert same(lambda: 1, lambda: 1)               # unpicklable: equal reprs once addresses are masked


def test_find_function_looks_through_decorators() -> None:
    scope = namespace(REPLAY_SOURCE)
    find = scope["find_function"]
    source = ("import functools\n"
              "def deco(f):\n"
              "    def wrapper(*a):\n"
              "        return f(*a)\n"
              "    return wrapper\n"
              "class K:\n"
              "    @staticmethod\n"
              "    def s(x):\n"
              "        return x\n"
              "    @property\n"
              "    def p(self):\n"
              "        return 1\n"
              "    @functools.lru_cache\n"
              "    def c(self):\n"
              "        return 2\n"
              "@deco\n"
              "def hidden(x):\n"
              "    return x\n")
    mod: dict = {}
    exec(compile(source, "<toy>", "exec"), mod)
    assert find(vars(mod["K"])["s"], "K.s", 7).__code__.co_firstlineno == 7
    assert find(vars(mod["K"])["p"], "K.p", 10).__code__.co_name == "p"
    assert find(vars(mod["K"])["c"], "K.c", 13).__code__.co_name == "c"
    assert find(mod["hidden"], "hidden", 16).__code__.co_name == "hidden"  # in the wrapper's closure
    assert find(mod["hidden"], "hidden", 99) is None


def test_validity() -> None:
    assert validity(None) == (False, "not recorded")
    assert validity({"calls": [], "oracle_valid": False, "pass_check": None}) == (False, "no stable calls")
    assert validity({"calls": [{}], "oracle_valid": True, "pass_check": {"agree": False}}) == (True, None)
    assert validity({"calls": [{}], "oracle_valid": False, "pass_check": {"agree": True}}) == (False, "pass agrees")
    assert validity({"calls": [{}], "oracle_valid": False, "pass_check": {"agree": None}}) == \
        (False, "pass check gave no verdict")


def test_summary_lines() -> None:
    stats = dict(oracle.empty_stats())
    recs = [{"task_id": "a", "reason": None, "stats": {**stats, "n_seen": 9, "n_duplicate": 5, "n_kept": 4},
             "calls": [{}] * 4, "oracle_valid": True, "pass_check": {"agree": False}},
            {"task_id": "b", "reason": "generator function: no", "stats": stats, "calls": [], "oracle_valid": False,
             "pass_check": None}]
    lines = summary_lines(recs)
    assert lines[0] == "  1/2 tasks have at least one stable call (50 %)"
    assert lines[1] == "  calls kept per such task: median 4, min 4, max 4"
    assert "calls seen 9: duplicate 5, unpicklable 0, large 0, unloadable 0, unstable 0, kept 4" in lines[2]
    assert lines[3] == "  no call: 1 x generator function"
    assert lines[4] == "  oracle valid (it disagrees with `pass`): 1/2 tasks; 1 no stable calls"
    assert len(lines) == 5  # no test-file line: these records do not know their calls' tests


def test_test_files_and_file_split() -> None:
    assert call_test_files({"tests": ["tests/a.py::t", "tests/b.py::C::t", "tests/a.py::u", None]}) == [
        "tests/a.py", "tests/b.py"]  # None: a call made outside any test
    assert call_test_files({"tests": []}) == call_test_files({}) == []  # unknown (a version-2 record)
    rec = {"format": 3, "calls": [{"tests": ["tests/a.py::t"]}, {"tests": ["tests/a.py::u", "tests/b.py::v"]},
                                  {"tests": ["tests/b.py::w"]}, {"tests": ["tests/b.py::v"]}]}
    assert file_split(rec) == {"known": True, "files": ["tests/a.py", "tests/b.py"],
                               "own": {"tests/a.py": 1, "tests/b.py": 2}}
    assert file_split({"format": 2, "calls": [{}]})["known"] is False


# ---------------------------------------------------------------- record and check on the toy repo


@needs_reportlog
def test_the_target_agrees_on_every_recorded_call(toy: Path, fresh: Path) -> None:
    rec = record(MEAN_TASK)
    assert (rec["module"], rec["firstlineno"], rec["reason"]) == ("minicalc.stats", 1, None)
    assert [kind for kind, _ in (c["outcome"] for c in rec["calls"])] == ["return", "raise"]
    assert rec["calls"][1]["outcome"][1] == "builtins.ValueError"
    assert rec["format"] == 3 and [c["tests"] for c in rec["calls"]] == [[MEAN], [MEAN_EMPTY]]
    assert rec["stats"]["n_kept"] == 2 and rec["stats"]["n_unstable"] == 0
    assert rec["oracle_valid"] is True and validity(rec) == (True, None)
    assert rec["pass_check"] == {"agree": False, "n_calls": 1,
                                 "mismatch": "call 1/2: returned 2.0 in the original, None here"}
    assert calls_path(MEAN_TASK.task_id).exists() and load_record(MEAN_TASK.task_id) == rec
    assert check(MEAN_TASK, MEAN_TARGET) == {"agree": True, "n_calls": 2, "mismatch": None, "reason": None}
    assert not any(fresh.iterdir())  # every temporary copy was removed


@needs_reportlog
def test_a_mutant_that_changes_a_returned_value_disagrees(toy: Path) -> None:
    record(MEAN_TASK)
    wrong = MEAN_TARGET.replace("sum(xs) / len(xs)", "sum(xs) * len(xs)")
    assert check(MEAN_TASK, wrong) == {
        "agree": False, "n_calls": 1, "mismatch": "call 1/2: returned 2.0 in the original, 18 here", "reason": None}
    no_raise = MEAN_TARGET.replace('        raise ValueError("empty list")\n', "        pass\n")
    result = check(MEAN_TASK, no_raise)
    assert result["agree"] is False
    assert result["mismatch"] == "call 2/2: raised builtins.ValueError in the original, raised builtins.ZeroDivisionError here"


@needs_reportlog
def test_log_call_pass_stub_gets_the_reward_but_disagrees(toy: Path) -> None:
    stub = "    pass\n"
    assert reward.score(LOG_TASK, stub)[0] == 1.0  # test_log never reads the result
    record(LOG_TASK)
    assert check(LOG_TASK, LOG_TASK.target)["agree"] is True
    assert check(LOG_TASK, stub) == {"agree": False, "n_calls": 1, "reason": None,
                                     "mismatch": "call 1/1: returned '[info] called x' in the original, None here"}


@needs_reportlog
def test_the_arguments_state_after_the_call_is_compared(toy: Path) -> None:
    inserted = "        self.items.insert(0, item)\n"
    assert reward.score(PUSH_TASK, inserted)[0] == 1.0  # the test only checks the size
    rec = record(PUSH_TASK)
    assert rec["stats"]["n_kept"] == 2  # push(1) on [], push(2) on [1]
    assert check(PUSH_TASK, PUSH_TASK.target)["agree"] is True
    result = check(PUSH_TASK, inserted)
    assert result["agree"] is False and result["mismatch"].startswith("call 2/2: left its arguments as")


@needs_reportlog
def test_calls_with_unpicklable_arguments_are_skipped_and_counted(toy: Path) -> None:
    rec = record(APPLY_TASK)
    assert rec["stats"]["n_unpicklable"] == 1 and rec["calls"] == []
    assert rec["reason"] == "no picklable call recorded"
    assert (rec["oracle_valid"], rec["pass_check"], validity(rec)) == (False, None, (False, "no stable calls"))
    assert check(APPLY_TASK, APPLY_TASK.target) == {"agree": None, "n_calls": 0, "mismatch": None,
                                                    "reason": "no picklable call recorded"}


@needs_reportlog
def test_an_oracle_that_cannot_tell_pass_from_the_original_is_not_valid(toy: Path) -> None:
    rec = record(REMEMBER_TASK)  # remember's only effect is on a module global: invisible to the oracle
    assert rec["stats"]["n_kept"] == 1 and rec["pass_check"]["agree"] is True
    assert rec["oracle_valid"] is False and validity(rec) == (False, "pass agrees")
    assert check(REMEMBER_TASK, "    pass\n")["agree"] is True  # what an invalid oracle would say


@needs_reportlog
def test_unstable_calls_are_dropped(toy: Path) -> None:
    rec = record(NOW_TASK)  # the clock moved between the test and the replay
    assert rec["stats"]["n_unstable"] == 1 and rec["calls"] == []
    assert rec["reason"].startswith("every recorded call was unstable")


@needs_reportlog
def test_arguments_that_do_not_unpickle_are_counted_apart(toy: Path) -> None:
    rec = record(REFUSED_TASK)  # pickle.dumps works, pickle.loads calls Refused("refused"): TypeError
    assert (rec["stats"]["n_unloadable"], rec["stats"]["n_unstable"], rec["calls"]) == (1, 0, [])
    assert rec["reason"].startswith("no recorded call could be unpickled in a fresh process (e.g. TypeError")


@needs_reportlog
def test_a_module_the_tests_load_by_its_path(toy: Path) -> None:
    rec = record(SHOUT_TASK)  # "loose_script" is in no folder of sys.path: the replay loads the file
    assert rec["module"] == "loose_script" and rec["stats"]["n_kept"] == 1, rec["reason"]
    assert check(SHOUT_TASK, SHOUT_TASK.target)["agree"] is True
    assert check(SHOUT_TASK, "    return text.lower()\n")["agree"] is False


@needs_reportlog
def test_generators_are_not_recorded(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(oracle, "run_recorder", lambda *a: pytest.fail("ran the tests"))
    rec = record(COUNTDOWN_TASK)
    assert rec["calls"] == [] and rec["reason"].startswith("generator function")


@needs_reportlog
def test_async_functions_decorators_and_keyword_arguments(toy: Path) -> None:
    for task, wrong in ((ADD_TASK, "    return a - b\n"), (TRIPLE_TASK, "    return 2 * x\n"),
                        (DESCRIBE_TASK, "    return sep.join(map(str, rest))\n")):
        rec = record(task)
        assert rec["stats"]["n_kept"] == 1, (task.qualname, rec["reason"])
        assert check(task, task.target)["agree"] is True, task.qualname
        assert check(task, wrong)["agree"] is False, task.qualname


@needs_reportlog
def test_check_without_a_record_and_with_a_body_that_does_not_parse(toy: Path) -> None:
    assert check(MEAN_TASK, MEAN_TARGET)["reason"] == "not recorded (run oracle.py first)"
    record(MEAN_TASK)
    result = check(MEAN_TASK, "    return (\n")
    assert result["agree"] is False and result["mismatch"].startswith("the file does not parse: SyntaxError")


@needs_reportlog
def test_a_body_that_never_returns_or_kills_the_replay_disagrees(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record(MEAN_TASK)
    monkeypatch.setattr(oracle, "CALL_LIMIT_MIN", 1.0)   # per call (Linux: SIGALRM)
    monkeypatch.setattr(oracle, "REPLAY_OVERHEAD", 8.0)  # the whole replay (Windows has no SIGALRM)
    looping = check(MEAN_TASK, "    while True:\n        pass\n")
    assert looping["agree"] is False and looping["mismatch"].startswith("call 1/2: ")
    exiting = check(MEAN_TASK, "    import os\n    os._exit(0)\n")
    assert exiting == {"agree": False, "n_calls": 0, "reason": None,
                       "mismatch": "call 1/2: the replay process died (os._exit, a crash)"}


@needs_reportlog
@needs_linux
@pytest.mark.parametrize(("attack", "name"), [("os.killpg(0, signal.SIGTERM)", "SIGTERM"),
                                              ("os.kill(os.getppid(), signal.SIGTERM)", "SIGTERM"),
                                              ("os.kill(os.getppid(), signal.SIGKILL)", "SIGKILL")])
def test_a_body_that_signals_its_parent_or_group_only_ends_its_replay(toy: Path, attack: str, name: str) -> None:
    # The replay runs under sandbox.py's launcher: the signal reaches the launcher, never pytest.
    record(MEAN_TASK)
    result = check(MEAN_TASK, f"    import os, signal\n    {attack}\n" + MEAN_TARGET)
    assert result["agree"] is False
    # Killed in call 1, or (a parent killed with SIGTERM) after its calls, before the group kill.
    assert f"the replay process died (the sandbox's launcher was killed by {name}" in result["mismatch"] or \
        f"the replay process died after its last call (the sandbox's launcher was killed by {name}" in result["mismatch"]


TEST_MORE = '''from minicalc.stats import mean


def test_mean_again():
    assert mean([1, 2, 3]) == 2  # the same input as test_stats.py::test_mean
    assert mean([4, 6]) == 5
'''
MORE = "tests/test_more.py::test_mean_again"


@needs_reportlog
def test_each_call_knows_the_tests_that_made_it(toy: Path) -> None:
    (toy / "work" / "repos" / "toy__minicalc" / "tests" / "test_more.py").write_text(TEST_MORE, encoding="utf-8")
    task = dataclasses.replace(MEAN_TASK, covering_tests=[MEAN, MEAN_EMPTY, MORE])
    rec = record(task)
    assert [c["tests"] for c in rec["calls"]] == [[MEAN, MORE], [MEAN_EMPTY], [MORE]]  # [1, 2, 3], [], [4, 6]
    assert rec["stats"]["n_duplicate"] == 1 and rec["stats"]["n_kept"] == 3
    assert file_split(rec) == {"known": True, "files": ["tests/test_more.py", "tests/test_stats.py"],
                               "own": {"tests/test_stats.py": 1, "tests/test_more.py": 1}}
    assert summary_lines([rec])[-1] == (
        "  test files (oracle-valid tasks whose calls know their tests: 1/1): 1 with calls from >= 2 test "
        "files, 1 with >= 2 files that each make a call no other file makes (splittable into reward / "
        "held-out calls by file)")


@needs_reportlog
def test_version_2_records_are_still_checked_then_recorded_again(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = record(MEAN_TASK)
    old["format"] = 2
    for call in old["calls"]:
        del call["tests"]  # what the pilot's data/calls holds
    write_record(old)
    assert load_record(MEAN_TASK.task_id) == old
    assert check(MEAN_TASK, MEAN_TARGET)["agree"] is True
    (toy / "data" / "exercises.jsonl").write_text(json.dumps({**MEAN_TASK.to_dict(), "probes": {},
                                                              "quality": {"k_cov": 6}}) + "\n", encoding="utf-8")
    oracle.main(["--workers", "1"])
    assert "1 usable tasks, 1 to record now" in capsys.readouterr().out
    assert load_record(MEAN_TASK.task_id)["format"] == 3


@needs_reportlog
def test_main_records_the_usable_exercises_once(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [{**MEAN_TASK.to_dict(), "probes": {}, "quality": {"k_cov": 6}},
            {**LOG_TASK.to_dict(), "probes": {}, "quality": {"k_cov": None}}]  # unusable: skipped
    (toy / "data").mkdir(exist_ok=True)
    (toy / "data" / "exercises.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    oracle.main(["--workers", "2"])
    out = capsys.readouterr().out
    assert "1 usable tasks, 1 to record now" in out and "kept 2  valid" in out
    assert "  oracle valid (it disagrees with `pass`): 1/1 tasks" in out
    assert "  1/1 tasks have at least one stable call (100 %)" in out
    oracle.main([])
    assert "1 usable tasks, 0 to record now" in capsys.readouterr().out


# ---------------------------------------------------------------- src layout, editable install


CORE = '''def double(x):
    """Return twice x."""
    return x * 2
'''
TEST_CORE = '''from srcpkg.core import double


def test_double():
    assert double(2) == 4
'''
DOUBLE_TASK = dataclasses.replace(MEAN_TASK, task_id="toy__srcpkg:src/srcpkg/core.py:double@L3", repo="toy/srcpkg",
                                  file_path="src/srcpkg/core.py", qualname="double", body_start=3, body_end=3,
                                  target="    return x * 2\n", covering_tests=["tests/test_core.py::test_double"],
                                  n_target_lines=1)
# The answer writes the path of the file it runs from, then does the work.
PROOF_BODY = '    import os\n    open(os.environ["PROOF_FILE"], "a").write(__file__ + "\\n")\n    return x * 2\n'

FINDER = '''"""Like setuptools' editable finder: maps the package to the ORIGINAL checkout."""
import sys
from importlib.machinery import PathFinder

MAPPING = {"srcpkg": %r}  # package -> the folder that holds it


class EditableFinder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname in MAPPING:
            return PathFinder.find_spec(fullname, [MAPPING[fullname]])
        return None


def install():
    if EditableFinder not in sys.meta_path:
        sys.meta_path.append(EditableFinder)
'''


@pytest.fixture(scope="module")
def venv_site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A real virtual environment that sees the test runner's packages: (its python, its site-packages)."""
    env = tmp_path_factory.mktemp("venv") / "env"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env)], check=True)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = Path(subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                               capture_output=True, text=True, check=True).stdout.strip())
    # pytest, pytest-reportlog and pytest-timeout come from the runner's environment.
    runner = sorted({sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]})
    (site / "runner_packages.pth").write_text("\n".join(runner) + "\n", encoding="utf-8")
    return python, site


@pytest.fixture(params=["pth", "finder"])
def src_toy(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
            venv_site: tuple[Path, Path]) -> Path:
    """work/repos/toy__srcpkg (a src layout) installed in editable mode in the venv: its checkout."""
    python, site = venv_site
    repo = tmp_path / "work" / "repos" / "toy__srcpkg"
    (repo / "src" / "srcpkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "srcpkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "srcpkg" / "core.py").write_text(CORE, encoding="utf-8", newline="\n")
    (repo / "tests" / "test_core.py").write_text(TEST_CORE, encoding="utf-8", newline="\n")
    git_track(repo)
    # The two kinds of editable install: a .pth line with the src folder (hatchling, setuptools'
    # lenient mode, what uv writes for most projects), or a meta-path finder (setuptools' strict mode).
    if request.param == "pth":
        files = {"__editable__.srcpkg-0.1.pth": str(repo.resolve() / "src") + "\n"}
    else:
        files = {"__editable___srcpkg_0_1_finder.py": FINDER % str(repo.resolve() / "src"),
                 "__editable__.srcpkg-0.1.pth": "import __editable___srcpkg_0_1_finder; "
                                                 "__editable___srcpkg_0_1_finder.install()\n"}
    for name, text in files.items():
        (site / name).write_text(text, encoding="utf-8")
    request.addfinalizer(lambda: [(site / name).unlink() for name in files])
    monkeypatch.chdir(tmp_path)
    real = extract.repo_paths
    monkeypatch.setattr(extract, "repo_paths", lambda name: dataclasses.replace(real(name), python=python))
    return repo


@needs_reportlog
def test_the_editable_install_really_points_to_the_original(src_toy: Path, venv_site: tuple[Path, Path]) -> None:
    python, _ = venv_site
    where = subprocess.run([str(python), "-c", "import srcpkg.core; print(srcpkg.core.__file__)"],
                           capture_output=True, text=True, check=True, cwd=str(src_toy.parent.parent.parent)).stdout
    assert Path(where.strip()).resolve() == (src_toy / "src" / "srcpkg" / "core.py").resolve()


@needs_reportlog
def test_reward_imports_the_copy_not_work_repos(src_toy: Path, fresh: Path, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    proof = tmp_path / "proof.txt"
    monkeypatch.setenv("PROOF_FILE", str(proof))
    value, info = reward.score(DOUBLE_TASK, PROOF_BODY)
    assert value == 1.0 and info["task_module_loaded"] is True and info["error"] is None
    ran = [Path(line) for line in proof.read_text(encoding="utf-8").splitlines()]
    assert ran and all(path.resolve().is_relative_to(fresh.resolve()) for path in ran)  # a sandbox copy
    assert not any(path.resolve().is_relative_to(src_toy.resolve()) for path in ran)    # never work/repos
    assert reward.score(DOUBLE_TASK, "    pass\n")[0] == 0.0  # the copy's `pass` is what the test saw
    assert git_changes_of(src_toy) == []


@needs_reportlog
def test_without_the_copy_first_on_the_path_the_guard_catches_it(src_toy: Path, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    # Break the isolation on purpose: the editable install then serves the ORIGINAL file.
    monkeypatch.setattr(reward, "import_roots", lambda copy, file_path: [])
    proof = tmp_path / "proof.txt"
    monkeypatch.setenv("PROOF_FILE", str(proof))
    value, info = reward.score(DOUBLE_TASK, PROOF_BODY, cache=None)
    assert not proof.exists()  # the answer never ran: the tests used work/repos' file
    assert value == 0.0 and info["error"].startswith("isolation: the tests imported 2 file(s) of the original")
    assert "srcpkg" in info["error"]  # srcpkg/__init__.py and srcpkg/core.py, from work/repos


@needs_reportlog
def test_the_oracle_records_and_replays_the_copy(src_toy: Path) -> None:
    rec = record(DOUBLE_TASK)
    assert rec["module"] == "srcpkg.core" and rec["stats"]["n_kept"] == 1 and "src" in rec["sys_path"]
    assert check(DOUBLE_TASK, DOUBLE_TASK.target)["agree"] is True
    assert check(DOUBLE_TASK, "    pass\n")["agree"] is False
    # The oracle only knows the inputs the tests used: for x = 2, x + 2 is x * 2.
    assert check(DOUBLE_TASK, "    return x + 2\n")["agree"] is True


def git_changes_of(repo: Path) -> list[str]:
    """`git status --porcelain` of a checkout, as a list of lines."""
    return extract.git_changes(repo)


# ---------------------------------------------------------------- real tasks (on demand)


@pytest.mark.realtasks
def test_real_src_layout_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path("data") / "tasks.jsonl"
    if not path.exists():
        pytest.skip("run from the folder that holds data/ and work/ (in WSL: ~/repos_for_training)")
    tasks = [Task.from_dict(r) for r in read_jsonl(path)]
    task = next((t for t in tasks if t.file_path.startswith("src/") and t.strategy == "function_body"), None)
    if task is None:
        pytest.skip("no src-layout task")
    proof = tmp_path / "proof.txt"
    monkeypatch.setenv("PROOF_FILE", str(proof))
    original = extract.repo_paths(task.repo).repo.resolve()
    before = extract.git_changes(original)
    line = f'{task.indent}import os as _os; open(_os.environ["PROOF_FILE"], "a").write(__file__ + "\\n")\n'
    value, info = reward.score(task, line + task.target, cache=None)
    ran = [Path(p).resolve() for p in proof.read_text(encoding="utf-8").splitlines()] if proof.exists() else []
    print(task.task_id, value, info["task_module_loaded"], ran[:1])
    assert value == 1.0 and info["task_module_loaded"] and info["error"] is None
    assert ran and not any(p.is_relative_to(original) for p in ran)
    assert reward.score(task, task.indent + "pass\n", cache=None)[0] == 0.0
    assert extract.git_changes(original) == before
