"""Tests for probes.py.

The pure tests build probes from handmade sources. The probe_report tests run the toy minicalc
repo of test_extract.py (plus a deliberately weak `clamp` task) in tmp_path, never data/ or work/.
test_real_probes (marker `realtasks`) builds the probes of every real task, without running them.
"""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import pytest

import reward
from corpus import read_jsonl
from extract import Task
from holes import Hole, split
from probes import (PROBE_NAMES, annotation_default, compiles, enclosing_function, expr_default, first_argument,
                    is_method, main, own_returns, probe_report, probes, probes_for, run_probes, typed_default)
from test_extract import MEAN_TASK, git_track, make_minicalc
from test_reward import needs_reportlog, use_this_python


@pytest.fixture(autouse=True)
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty default reward cache, and the temporary copies in tmp_path/sandboxes."""
    reward.CACHE.clear()
    folder = tmp_path / "sandboxes"
    folder.mkdir()
    monkeypatch.setattr(reward, "TMP_ROOT", folder)
    return folder


def function_node(source: str, name: str) -> ast.AST:
    """The (async) function called name in source."""
    return next(n for n in ast.walk(ast.parse(source))
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def returns_node(annotation: str) -> ast.expr:
    """The parsed annotation of `def f() -> <annotation>`."""
    return function_node(f"def f() -> {annotation}:\n    pass\n", "f").returns


def probes_of(source: str, start: int, end: int, indent: str) -> dict[str, str]:
    """probes_for on a handmade source and hole (lines start..end)."""
    prefix, target, suffix = split(source, Hole(start, end, indent, "block", "f"))
    return probes_for(prefix, target, suffix, start, end, indent)


# ---------------------------------------------------------------- types


@pytest.mark.parametrize(("annotation", "expected"), [
    ("int", "0"), ("float", "0.0"), ("bool", "False"), ("str", '""'), ("bytes", 'b""'),
    ("list[int]", "[]"), ("typing.List[int]", "[]"), ("Sequence[str]", "[]"), ("Dict[str, int]", "{}"),
    ("set", "set()"), ("frozenset[int]", "frozenset()"), ("tuple[int, int]", "()"), ("Iterator[int]", "iter(())"),
    ("Optional[str]", '""'), ("str | None", '""'), ("None | list", "[]"), ("Union[None, int]", "0"),
    ("Annotated[int, 'meta']", "0"), ("'dict[str, int]'", "{}"),  # a string annotation is parsed
    ("None", None), ("Any", None), ("MyClass", None), ("Optional[MyClass]", None), ("'not valid ('", None),
])
def test_annotation_default(annotation: str, expected: str | None) -> None:
    assert annotation_default(returns_node(annotation)) == expected


def test_annotation_default_without_annotation() -> None:
    assert annotation_default(None) is None


@pytest.mark.parametrize(("expression", "expected"), [
    ("1", "0"), ("True", "False"), ("1.5", "0.0"), ("'x'", '""'), ("b'x'", 'b""'), ("f'{x}'", '""'),
    ("[x]", "[]"), ("[i for i in x]", "[]"), ("{1: 2}", "{}"), ("{k: v for k, v in x}", "{}"), ("{1}", "set()"),
    ("(a, b)", "()"), ("a < b", "False"), ("not a", "False"), ("len(x)", "0"), ("str(x)", '""'),
    ("sorted(x)", "[]"), ("isinstance(x, int)", "False"), ("', '.join(x)", '""'), ("'{}'.format(x)", '""'),
    ("a + b", None), ("x", None), ("None", None), ("obj.method()", None), ("helper(x)", None),
])
def test_expr_default(expression: str, expected: str | None) -> None:
    assert expr_default(ast.parse(expression, mode="eval").body) == expected


def test_typed_default_prefers_the_annotation_then_the_returns() -> None:
    source = '''def annotated(x) -> int:
    return "text"
def from_returns(x):
    if x:
        return None
    return [x]
def only_nested(x):
    def inner():
        return 1
    return x
'''
    assert typed_default(function_node(source, "annotated")) == "0"       # the annotation wins
    assert typed_default(function_node(source, "from_returns")) == "[]"   # `return None` skipped
    assert typed_default(function_node(source, "only_nested")) is None    # inner's return is not ours
    assert [r.lineno for r in own_returns(function_node(source, "only_nested"))] == [10]


# ---------------------------------------------------------------- arguments


ARGS_SOURCE = '''def plain(a, b):
    pass
def no_args():
    pass
def keyword_only(*, key):
    pass
def star_only(*args, **kwargs):
    pass
class C:
    def method(self, x):
        pass
    def only_self(self):
        pass
    @classmethod
    def build(cls, spec):
        pass
    @staticmethod
    def helper(value):
        pass
    def outer(self, y):
        def inner(z):
            pass
'''


@pytest.mark.parametrize(("name", "expected"), [
    ("plain", "a"), ("no_args", None), ("keyword_only", "key"), ("star_only", None),
    ("method", "x"), ("only_self", None), ("build", "spec"), ("helper", "value"), ("inner", "z"),
])
def test_first_argument(name: str, expected: str | None) -> None:
    tree = ast.parse(ARGS_SOURCE)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    # enclosing_function gives the parent: the class for a method, the outer function for inner.
    found, parent = enclosing_function(tree, node.lineno + 1, node.end_lineno)
    assert found is node
    assert first_argument(node, is_method(node, parent)) == expected


def test_enclosing_function_is_the_innermost() -> None:
    tree = ast.parse(ARGS_SOURCE)
    assert enclosing_function(tree, 22, 22)[0].name == "inner"
    assert enclosing_function(tree, 21, 22)[0].name == "outer"
    assert enclosing_function(tree, 9, 9) == (None, None)  # the class line: in no function


# ---------------------------------------------------------------- probes_for


def test_probes_of_a_function_body() -> None:
    source = 'def area(width: float, height: float) -> float:\n    """Area."""\n    w = abs(width)\n    return w * height\n'
    assert probes_of(source, 3, 4, "    ") == {
        "return_none": "    return None\n",
        "typed_default": "    return 0.0\n",
        "first_arg": "    return width\n",
        "raise_nie": "    raise NotImplementedError\n",
        "return_true": "    return True\n",
        "return_false": "    return False\n",
    }
    assert list(probes_of(source, 3, 4, "    ")) == list(PROBE_NAMES)  # always in this order


def test_probes_of_a_method_block_use_the_holes_indent() -> None:
    source = ("class Stack:\n"
              "    def pop(self):\n"
              "        if not self.items:\n"
              "            raise IndexError('empty')\n"
              "        return self.items.pop()\n")
    found = probes_of(source, 3, 4, "        ")  # the `if` block
    assert found["return_none"] == "        return None\n"
    assert "first_arg" not in found and "typed_default" not in found  # only self; type unknown


def test_probes_that_do_not_compile_are_dropped() -> None:
    agen = "async def ticks():\n    yield 1\n    x = 2\n    y = 3\n"  # `return <value>` not allowed here
    assert probes_of(agen, 3, 4, "    ") == {"raise_nie": "    raise NotImplementedError\n"}
    in_class = ("def factory():\n"
                "    class Local:\n"
                "        if True:\n"
                "            x = 1\n"
                "    return Local\n")  # a block in a class body: `return` is outside any function there
    assert list(probes_of(in_class, 3, 4, "        ")) == ["raise_nie"]


def test_probes_keep_tabs_and_crlf() -> None:
    source = "def f(a):\r\n\tb = a\r\n\treturn b\r\n"
    found = probes_of(source, 2, 3, "\t")
    assert found["first_arg"] == "\treturn a\n"
    prefix, _, suffix = split(source, Hole(2, 3, "\t", "block", "f"))
    assert all(compiles(prefix + body + suffix, "<t>") for body in found.values())


# ---------------------------------------------------------------- probe_report on the toy repo

BOUNDS = '''def clamp(x: int, low: int, high: int) -> int:
    """Clamp x into [low, high]."""
    if x < low:
        return low
    if x > high:
        return high
    return x
'''

TEST_BOUNDS = '''from minicalc.bounds import clamp


def test_clamp_inside():
    assert clamp(5, 0, 10) == 5
'''

CLAMP_TARGET = "    if x < low:\n        return low\n    if x > high:\n        return high\n    return x\n"
CLAMP_TASK = dataclasses.replace(MEAN_TASK, task_id="toy__minicalc:minicalc/bounds.py:clamp@L3",
                                 file_path="minicalc/bounds.py", qualname="clamp", body_start=3, body_end=7,
                                 target=CLAMP_TARGET, covering_tests=["tests/test_bounds.py::test_clamp_inside"],
                                 n_target_lines=5)


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The toy repo with a weak task added: clamp, whose only test never leaves [low, high]."""
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    (repo / "minicalc" / "bounds.py").write_text(BOUNDS, encoding="utf-8", newline="\n")
    (repo / "tests" / "test_bounds.py").write_text(TEST_BOUNDS, encoding="utf-8", newline="\n")
    git_track(repo)
    monkeypatch.chdir(tmp_path)
    use_this_python(monkeypatch)
    return repo


def test_probes_reads_the_task_file(toy: Path) -> None:
    assert probes(MEAN_TASK) == {
        "return_none": "    return None\n",
        "first_arg": "    return xs\n",  # no typed_default: no annotation, `sum(xs) / len(xs)` is not obvious
        "raise_nie": "    raise NotImplementedError\n",
        "return_true": "    return True\n",
        "return_false": "    return False\n",
    }
    assert probes(CLAMP_TASK)["typed_default"] == "    return 0\n"  # from `-> int`


@needs_reportlog
def test_probe_report_of_a_well_tested_task(toy: Path) -> None:
    assert probe_report(MEAN_TASK, workers=4) == {name: 0.0 for name in probes(MEAN_TASK)}


@needs_reportlog
def test_probe_report_finds_the_shortcut_of_a_weak_task(toy: Path) -> None:
    assert reward.score(CLAMP_TASK, CLAMP_TARGET)[0] == 1.0                # a valid task...
    assert reward.score(CLAMP_TASK, CLAMP_TASK.indent + "pass\n")[0] == 0.0  # ...that B4 would keep
    assert probe_report(CLAMP_TASK, workers=4) == {
        "return_none": 0.0, "typed_default": 0.0, "first_arg": 1.0,  # `return x` passes: 5 is inside [0, 10]
        "raise_nie": 0.0, "return_true": 0.0, "return_false": 0.0,
    }


@needs_reportlog
def test_run_probes_gives_the_details(toy: Path) -> None:
    details = run_probes(CLAMP_TASK, workers=4)
    assert details["first_arg"][1]["n_passed"] == 1
    assert details["raise_nie"][1]["report"] == "complete"
    assert reward.score(CLAMP_TASK, "    return x\n")[1]["cached"] is True  # probes share the reward cache


@needs_reportlog
def test_main_prints_the_rewards_and_the_summary(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (toy.parent.parent.parent / "data").mkdir()
    (toy.parent.parent.parent / "data" / "tasks.jsonl").write_text(
        "".join(json.dumps(t.to_dict()) + "\n" for t in (MEAN_TASK, CLAMP_TASK)), encoding="utf-8")
    main(["--per-repo", "2", "--workers", "4"])
    out = capsys.readouterr().out
    assert "2 tasks, 11 probes" in out  # mean: 5 probes (no typed_default), clamp: 6
    assert "PASSES: first_arg: return x" in out
    table = {line.split()[0]: line.split()[1:] for line in out.splitlines() if line.split()[:1] and
             line.split()[0] in PROBE_NAMES}
    assert table["typed_default"] == ["1", "0"]  # applies to clamp only
    assert table["first_arg"] == ["2", "1"]      # applies to both, passes on clamp
    assert table["return_none"] == ["2", "0"]
    assert "tasks where at least one probe passes: 1/2 (50.0 %)" in out


# ---------------------------------------------------------------- real tasks (on demand)


@pytest.mark.realtasks
def test_real_probes() -> None:
    path = Path("data") / "tasks.jsonl"
    if not path.exists():
        pytest.skip("run from the folder that holds data/ and work/ (in WSL: ~/repos_for_training)")
    for task in (Task.from_dict(r) for r in read_jsonl(path)):
        found = probes(task)
        assert "raise_nie" in found, task.task_id  # always applies
        for body in found.values():
            assert body.startswith(task.indent) and body.endswith("\n") and body.count("\n") == 1, task.task_id
