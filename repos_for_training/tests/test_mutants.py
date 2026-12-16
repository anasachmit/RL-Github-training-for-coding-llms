"""Tests for mutants.py.

The pure tests build mutants from handmade sources. The quality tests run the toy minicalc repo
(with the weak `clamp` task of test_probes.py) in tmp_path, never data/ or work/.
test_real_mutants (marker `realtasks`) builds the mutants of every real task, without running them.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path

import pytest

import mutants as mutants_module
import reward
from corpus import read_jsonl
from extract import Task
from holes import Hole, split
from mutants import OPERATORS, find_token, mutants, mutants_for, new_constant, quality, round_robin, ARITH_TOKEN
from test_extract import LOG, MEAN, MEAN_EMPTY, MEAN_TASK, git_track, make_minicalc
from test_probes import BOUNDS, CLAMP_TASK, TEST_BOUNDS
from test_reward import needs_reportlog, use_this_python

CLAMP_TEST = "tests/test_bounds.py::test_clamp_inside"


@pytest.fixture(autouse=True)
def fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Empty caches (rewards, original-code checks) and the temporary copies in tmp_path/sandboxes."""
    reward.CACHE.clear()
    mutants_module._ORIGINAL_FULL.clear()
    folder = tmp_path / "sandboxes"
    folder.mkdir()
    monkeypatch.setattr(reward, "TMP_ROOT", folder)
    return folder


def muts(source: str, start: int, end: int, max_n: int = 100) -> list[tuple[str, str]]:
    """mutants_for on a handmade source and hole (lines start..end)."""
    prefix, target, suffix = split(source, Hole(start, end, "    ", "block", "f"))
    return mutants_for(prefix, target, suffix, start, end, max_n)


def of(found: list[tuple[str, str]], operator: str) -> list[str]:
    """The bodies of one operator, sorted."""
    return sorted(body for op, body in found if op == operator)


# ---------------------------------------------------------------- operators


def test_arith_swap_constant_and_return_none() -> None:
    found = muts("def f(a, b):\n    return a + b * 2\n", 2, 2)
    assert of(found, "arith_swap") == ["    return a + b / 2\n", "    return a - b * 2\n"]
    assert of(found, "constant") == ["    return a + b * 3\n"]
    assert of(found, "return_none") == ["    return None\n"]
    assert of(found, "delete_stmt") == []  # the only statement: `pass` is B4's stub, already known


def test_augmented_assignment() -> None:
    found = muts("def f(x):\n    x += 1\n    return x\n", 2, 3)
    assert of(found, "arith_swap") == ["    x -= 1\n    return x\n"]
    assert of(found, "constant") == ["    x += 0\n    return x\n"]  # 1 -> 0
    assert of(found, "delete_stmt") == ["    pass\n    return x\n", "    x += 1\n    pass\n"]


@pytest.mark.parametrize(("expression", "flipped"), [
    ("a < b", "a >= b"), ("a<=b", "a>b"), ("a == b", "a != b"), ("a in b", "a not in b"),
    ("a not  in b", "a in b"), ("a is not b", "a is b"), ("a is b", "a is not b"),
])
def test_compare_flip(expression: str, flipped: str) -> None:
    assert of(muts(f"def f(a, b):\n    return {expression}\n", 2, 2), "compare_flip") == [f"    return {flipped}\n"]


def test_chained_comparison_gives_one_mutant_per_operator() -> None:
    found = muts("def f(a, b, c):\n    return a < b <= c\n", 2, 2)
    assert of(found, "compare_flip") == ["    return a < b > c\n", "    return a >= b <= c\n"]


def test_bool_swap() -> None:
    found = muts("def f(a, b, c):\n    return a and b or c\n", 2, 2)
    assert of(found, "bool_swap") == ["    return a and b and c\n", "    return a or b or c\n"]


@pytest.mark.parametrize(("line", "expected"), [
    ("    if not x:\n        return 1\n", "    if x:\n        return 1\n"),
    ("    return not(x)\n", "    return (x)\n"),
    ("    return x and not   x\n", "    return x and x\n"),
])
def test_remove_not(line: str, expected: str) -> None:
    source = "def f(x):\n" + line
    assert of(muts(source, 2, 1 + line.count("\n")), "remove_not") == [expected]


@pytest.mark.parametrize(("literal", "expected"), [
    ("0", "1"), ("1", "0"), ("41", "42"), ("0x10", "17"), ("2.5", "3.5"), ("0.0", "1.0"), ("1.0", "0.0"),
    ("True", "False"), ("False", "True"), ('""', '"x"'), ("'abc'", '""'), ("'a' 'b'", '""'), ('b""', 'b"x"'),
    ("None", None), ("...", None),
])
def test_constant(literal: str, expected: str | None) -> None:
    found = of(muts(f"def f():\n    x = {literal}\n    return x\n", 2, 3), "constant")
    assert found == ([] if expected is None else [f"    x = {expected}\n    return x\n"])


def test_new_constant() -> None:
    assert new_constant(True) == "False" and new_constant(-3) == "-2" and new_constant(1e308 * 10) is None


def test_docstrings_annotations_and_fstrings_are_not_mutated() -> None:
    source = 'def f(x):\n    "doc string"\n    y: "int" = 5\n    z = f"{x}-{3}"\n    return y\n'
    found = muts(source, 2, 5)
    assert of(found, "constant") == ['    "doc string"\n    y: "int" = 6\n    z = f"{x}-{3}"\n    return y\n']
    # The docstring is not deleted either (deleting it changes nothing): 3 statements can be.
    assert len(of(found, "delete_stmt")) == 3


def test_only_code_inside_the_hole_is_mutated() -> None:
    source = "def f(x):\n    y = 1\n    if x:\n        y = 2\n    return y\n"
    found = muts(source, 3, 4)  # the `if` block only
    assert found == [("constant", "    if x:\n        y = 3\n"), ("delete_stmt", "    if x:\n        pass\n")]


def test_delete_stmt_keeps_line_endings_and_skips_shared_lines_and_elif() -> None:
    source = ("def f(x):\r\n    if x == 1:\r\n        a = 1; b = 2\r\n    elif x == 2:\r\n"
              "        a = 3\r\n    return a\r\n")
    assert of(muts(source, 2, 6), "delete_stmt") == sorted([
        "    pass\r\n    return a\r\n",  # the whole if/elif
        "    if x == 1:\r\n        a = 1; b = 2\r\n    elif x == 2:\r\n        pass\r\n    return a\r\n",
        "    if x == 1:\r\n        a = 1; b = 2\r\n    elif x == 2:\r\n        a = 3\r\n    pass\r\n",
    ])  # not `a = 1` / `b = 2` (they share a line), not the elif alone (it is part of the if)


def test_delete_stmt_takes_a_decorated_function_from_its_decorator() -> None:
    source = "def f():\n    @staticmethod\n    def g():\n        return 1\n    return g\n"
    assert "    pass\n    return g\n" in of(muts(source, 2, 5), "delete_stmt")


def test_operators_are_found_across_parentheses_comments_and_unicode() -> None:
    assert of(muts("def f(a, b):\n    return (a) + (b)\n", 2, 2), "arith_swap") == ["    return (a) - (b)\n"]
    source = "def f(a, b):\n    return (a  # c + d\n            + b)\n"
    assert of(muts(source, 2, 3), "arith_swap") == ["    return (a  # c + d\n            - b)\n"]
    text = 'x = "\u00e9\u00e9" + t'  # 2 characters but 4 bytes before the operator
    assert find_token(text, 8, 11, ARITH_TOKEN) == (9, 10, "+")
    source = 'def f(t):\n    s = "\u00e9\u00e9" + t\n    return s\n'
    assert '    s = "\u00e9\u00e9" - t\n    return s\n' in of(muts(source, 2, 3), "arith_swap")


def test_round_robin_spreads_the_sample_over_the_operators() -> None:
    groups = {"constant": ["c1", "c2", "c3"], "arith_swap": ["a1"]}
    assert round_robin(groups, 3) == [("arith_swap", "a1"), ("constant", "c1"), ("constant", "c2")]
    assert round_robin(groups, 3, valid=lambda body: body != "c1") == [
        ("arith_swap", "a1"), ("constant", "c2"), ("constant", "c3")]  # the next VALID one


def test_sample_is_fixed_and_diverse() -> None:
    source = "def f(x):\n    a = [1, 2, 3, 4, 5]\n    return x < 10\n"
    every = muts(source, 2, 3)
    assert Counter(op for op, _ in every) == {"constant": 6, "compare_flip": 1, "return_none": 1, "delete_stmt": 2}
    assert [op for op, _ in muts(source, 2, 3, max_n=3)] == ["compare_flip", "constant", "return_none"]
    assert muts(source, 2, 3, max_n=5) == muts(source, 2, 3, max_n=5)


def test_every_mutant_compiles_differs_and_is_unique() -> None:
    source = BOUNDS
    prefix, target, suffix = split(source, Hole(3, 7, "    ", "function_body", "clamp"))
    found = mutants_for(prefix, target, suffix, 3, 7)
    bodies = [body for _, body in found]
    assert len(bodies) == len(set(bodies)) == 10 and target not in bodies
    assert all(op in OPERATORS for op, _ in found)
    assert all(mutants_module.compiles(prefix + body + suffix, "<t>") for body in bodies)


def test_a_mutant_that_does_not_compile_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    # The operators are local edits of a valid file and should never break it; compile() is the
    # safety net. Here it is made to reject every `return None`.
    monkeypatch.setattr(mutants_module, "compiles", lambda text, filename: "return None" not in text)
    found = muts("def f(a, b):\n    return a + b * 2\n", 2, 2)
    assert of(found, "return_none") == [] and len(of(found, "arith_swap")) == 2


# ---------------------------------------------------------------- quality on the toy repo


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The toy repo with clamp, its record and its stable suite (4 tests), as the current folder."""
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    (repo / "minicalc" / "bounds.py").write_text(BOUNDS, encoding="utf-8", newline="\n")
    (repo / "tests" / "test_bounds.py").write_text(TEST_BOUNDS, encoding="utf-8", newline="\n")
    git_track(repo)
    (tmp_path / "data" / "tests").mkdir(parents=True)
    row = {"name": "toy/minicalc", "url": "x", "commit_sha": "abc", "created_at": None, "license": "MIT",
           "stars": 1, "python": "3.12", "test_runtime_s": 1.0}
    (tmp_path / "data" / "repos.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_suite(tmp_path, [MEAN, MEAN_EMPTY, LOG, CLAMP_TEST])
    monkeypatch.chdir(tmp_path)
    use_this_python(monkeypatch)
    return tmp_path


def write_suite(root: Path, tests: list[str]) -> None:
    """Write the toy repo's stable suite, data/tests/toy__minicalc.json."""
    (root / "data" / "tests" / "toy__minicalc.json").write_text(json.dumps(tests), encoding="utf-8")


def test_mutants_reads_the_task_file(toy: Path) -> None:
    assert Counter(op for op, _ in mutants(MEAN_TASK)) == {
        "arith_swap": 1, "remove_not": 1, "constant": 1, "return_none": 1, "delete_stmt": 3}


@needs_reportlog
def test_quality_of_a_well_tested_task(toy: Path) -> None:
    # The only survivor changes the message of the ValueError: pytest.raises(ValueError) never reads it.
    assert quality(MEAN_TASK, workers=4, full_suite=True) == {
        "n": 7, "k_cov": 6, "k_full": 6, "Q_raw": 0.8571, "Q_rel": 1.0, "survivors": ["constant"], "error": None}


@needs_reportlog
def test_fast_mode_is_the_default_and_runs_no_full_suite(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = reward.score_many
    monkeypatch.setattr(reward, "score_many", lambda jobs, **kw: calls.append(jobs) or real(jobs, **kw))
    assert quality(MEAN_TASK, workers=4) == {"n": 7, "k_cov": 6, "Q_raw": 0.8571, "survivors": ["constant"],
                                             "error": None}
    assert [len(jobs) for jobs in calls] == [7]                      # the mutants on T_f, nothing else
    assert all(tests is None for _, _, tests in calls[0])            # None = the covering tests


@needs_reportlog
def test_quality_of_a_weak_task(toy: Path) -> None:
    q = quality(CLAMP_TASK, workers=4, full_suite=True)
    # The test only uses a value inside [low, high]: the two clamping branches are never checked.
    assert (q["n"], q["k_cov"], q["k_full"], q["Q_raw"], q["Q_rel"]) == (10, 4, 4, 0.4, 1.0)
    assert Counter(q["survivors"]) == {"delete_stmt": 4, "return_none": 2}


@needs_reportlog
def test_the_full_suite_kills_what_the_covering_tests_miss(toy: Path) -> None:
    only_mean = dataclasses.replace(MEAN_TASK, covering_tests=[MEAN])  # test_mean_empty left out
    q = quality(only_mean, workers=4, full_suite=True)
    assert (q["n"], q["k_cov"], q["k_full"], q["Q_raw"], q["Q_rel"]) == (7, 4, 6, 0.5714, 0.6667)
    assert sorted(q["survivors"]) == ["constant", "delete_stmt", "delete_stmt"]  # the empty-list checks


@needs_reportlog
def test_only_the_survivors_run_on_the_full_suite(toy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = reward.score_many
    monkeypatch.setattr(reward, "score_many", lambda jobs, **kw: calls.append(jobs) or real(jobs, **kw))
    quality(MEAN_TASK, workers=4, full_suite=True)
    assert [len(jobs) for jobs in calls] == [7, 1]  # 7 mutants on T_f, then the 1 survivor on the suite


@needs_reportlog
def test_quality_when_the_original_code_fails(toy: Path) -> None:
    broken = dataclasses.replace(MEAN_TASK, covering_tests=["tests/test_stats.py::test_gone"])
    q = quality(broken)
    assert q == {"n": 7, "k_cov": None, "Q_raw": None, "survivors": [],
                 "error": "the original code fails its covering tests in the sandbox"}
    write_suite(toy, [MEAN, MEAN_EMPTY, LOG, CLAMP_TEST, "tests/test_stats.py::test_gone"])
    assert quality(MEAN_TASK)["error"] is None  # the default never runs the (broken) full suite
    q = quality(MEAN_TASK, full_suite=True)
    assert (q["k_cov"], q["Q_raw"], q["k_full"], q["Q_rel"]) == (6, 0.8571, None, None)  # Q_raw still valid
    assert q["error"].startswith("the original code fails the full stable suite")


@needs_reportlog
def test_main_prints_quality_and_survivors(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (toy / "data" / "tasks.jsonl").write_text(
        "".join(json.dumps(t.to_dict()) + "\n" for t in (MEAN_TASK, CLAMP_TASK)), encoding="utf-8")
    mutants_module.main(["--per-repo", "2", "--workers", "4"])
    out = capsys.readouterr().out
    assert "n 7  k_cov 6  Q_raw 0.8571  survivors {'constant': 1}" in out and "Q_rel" not in out
    assert "survives constant: 'raise ValueError(\"empty list\")' -> 'raise ValueError(\"\")'" in out
    table = {line.split()[0]: line.split()[1:] for line in out.splitlines()
             if line.split()[:1] and line.split()[0] in OPERATORS}
    assert table["delete_stmt"] == ["8", "4"] and table["constant"] == ["1", "1"]
    assert "Q_raw: median 0.63, min 0.40, max 0.86 over 2 tasks" in out
    mutants_module.main(["--per-repo", "2", "--workers", "4", "--full-suite"])
    out = capsys.readouterr().out
    assert "n 7  k_cov 6  k_full 6  Q_raw 0.8571  Q_rel 1.0  survivors {'constant': 1}" in out
    assert "Q_rel: median 1.00, min 1.00, max 1.00 over 2 tasks" in out


# ---------------------------------------------------------------- real tasks (on demand)


@pytest.mark.realtasks
def test_real_mutants() -> None:
    path = Path("data") / "tasks.jsonl"
    if not path.exists():
        pytest.skip("run from the folder that holds data/ and work/ (in WSL: ~/repos_for_training)")
    counts = Counter()
    for i, task in enumerate(Task.from_dict(r) for r in read_jsonl(path)):
        found = mutants(task)
        bodies = [body for _, body in found]
        assert len(found) <= 20 and len(set(bodies)) == len(bodies) and task.target not in bodies, task.task_id
        assert all(op in OPERATORS for op, _ in found), task.task_id
        if i < 20:
            assert mutants(task) == found, task.task_id  # deterministic
        counts.update(op for op, _ in found)
    print(dict(counts))
