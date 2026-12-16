"""Q2: cheap wrong answers ("probes"), to measure how easily a task's tests are fooled.

A task is worth training on only if its tests tell a real answer from a lazy one. B4 checked one
lazy answer, `pass`. probes(task) makes up to six more, each a single line doing no real work:

  return_none     return None
  typed_default   return the "zero" of the return type: 0, "", [], {}, ... taken from the return
                  annotation, else from the function's own return statements (absent if unknown)
  first_arg       return the function's first argument, self/cls skipped (absent if none)
  raise_nie       raise NotImplementedError
  return_true     return True
  return_false    return False

Every probe is checked to compile in its file and dropped if it does not (`return 1` is not
allowed in an async generator, nor in a class body). probe_report(task) scores each one with
reward.score: a probe that earns 1.0 means the tests cannot tell that shortcut from the real
code. Q4 records the reports for every task.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 probes.py                        # one task per repo: probes, rewards, summary
  python3 probes.py --per-repo 3 --workers 8
"""

from __future__ import annotations

import argparse
import ast
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import extract
import reward
from corpus import read_jsonl
from extract import DATA, Task
from holes import parse

PROBE_NAMES = ("return_none", "typed_default", "first_arg", "raise_nie", "return_true", "return_false")

# Source text of the "zero" value of a type, by the type's last name (`typing.List` -> "List").
TYPE_DEFAULTS = {
    "int": "0", "float": "0.0", "complex": "0j", "bool": "False", "str": '""', "bytes": 'b""',
    "bytearray": "bytearray()",
    "list": "[]", "List": "[]", "Sequence": "[]", "MutableSequence": "[]", "Iterable": "[]", "Collection": "[]",
    "Iterator": "iter(())",
    "dict": "{}", "Dict": "{}", "Mapping": "{}", "MutableMapping": "{}",
    "set": "set()", "Set": "set()", "AbstractSet": "set()", "MutableSet": "set()",
    "frozenset": "frozenset()", "FrozenSet": "frozenset()",
    "tuple": "()", "Tuple": "()",
}

# The same for `return <builtin>(...)`: the builtin's result type is known.
CALL_DEFAULTS = {
    "str": '""', "repr": '""', "format": '""', "bytes": 'b""',
    "int": "0", "len": "0", "sum": "0", "round": "0", "float": "0.0",
    "bool": "False", "isinstance": "False", "issubclass": "False", "callable": "False", "hasattr": "False",
    "any": "False", "all": "False",
    "list": "[]", "sorted": "[]", "dict": "{}", "set": "set()", "frozenset": "frozenset()", "tuple": "()",
}

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


# ---------------------------------------------------------------- reading the enclosing function


def enclosing_function(tree: ast.Module, start: int, end: int) -> tuple[ast.AST | None, ast.AST | None]:
    """The innermost function containing lines start..end, and the node that contains it.

    Args:
        tree (ast.Module): the parsed file.
        start (int): first line of the hole, 1-based.
        end (int): last line of the hole.

    Returns:
        tuple[ast.AST | None, ast.AST | None]: (function, parent), e.g. (the method, its class);
        (None, None) if no function contains the hole.
    """
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    around = [node for node in ast.walk(tree)
              if isinstance(node, _FUNCTIONS) and node.lineno < start and node.end_lineno >= end]
    if not around:
        return None, None
    inner = max(around, key=lambda node: node.lineno)  # nested functions start later
    return inner, parents.get(inner)


def type_name(node: ast.expr) -> str | None:
    """The last name of a type expression: `int` -> "int", `typing.List` -> "List", else None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def annotation_default(node: ast.expr | None) -> str | None:
    """The "zero" value of a return annotation, as source text, or None if unknown.

    Args:
        node (ast.expr | None): the annotation (FunctionDef.returns).

    Returns:
        str | None: e.g. "0" for `int`, "[]" for `list[str]`, '""' for `Optional[str]` or
        `str | None`; None for `None`, `Any`, a class of the repo, or no annotation.

    Example:
        >>> annotation_default(ast.parse("x: Optional[dict[str, int]]").body[0].annotation)
        '{}'
    """
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):  # a string annotation, "list[int]"
            try:
                return annotation_default(ast.parse(node.value, mode="eval").body)
            except SyntaxError:
                return None
        return None  # `-> None`: return_none already covers it
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):  # `X | None`, `X | Y`
        return annotation_default(node.left) or annotation_default(node.right)
    if isinstance(node, ast.Subscript):
        name = type_name(node.value)
        args = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if name in ("Optional", "Annotated"):  # Optional[X] -> X; Annotated[X, meta] -> X
            return annotation_default(args[0])
        if name == "Union":  # the first member with a known zero (None is covered by return_none)
            return next((d for d in map(annotation_default, args) if d is not None), None)
        return TYPE_DEFAULTS.get(name)  # list[int], Dict[str, int], ...
    return TYPE_DEFAULTS.get(type_name(node))


def expr_default(node: ast.expr) -> str | None:
    """The "zero" value of the type a returned expression obviously has, or None.

    Args:
        node (ast.expr): the value of a return statement.

    Returns:
        str | None: e.g. "0" for `1` or `len(x)`, '""' for an f-string or `", ".join(x)`, "False"
        for `a < b`; None when the type is not obvious (`a + b`, a name, a method call).
    """
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool):  # before int: True is an int too
            return "False"
        for kind, default in ((int, "0"), (float, "0.0"), (complex, "0j"), (str, '""'), (bytes, 'b""')):
            if isinstance(value, kind):
                return default
        return None  # None, ...
    if isinstance(node, ast.JoinedStr):
        return '""'
    simple = {ast.List: "[]", ast.ListComp: "[]", ast.Dict: "{}", ast.DictComp: "{}", ast.Set: "set()",
              ast.SetComp: "set()", ast.Tuple: "()", ast.Compare: "False"}
    if type(node) in simple:
        return simple[type(node)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "False"
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return CALL_DEFAULTS.get(func.id)
        if (isinstance(func, ast.Attribute) and func.attr in ("join", "format")
                and isinstance(func.value, ast.Constant) and isinstance(func.value.value, str)):
            return '""'
    return None


def own_returns(function: ast.AST) -> list[ast.Return]:
    """The return statements of a function itself, not of the functions or classes inside it.

    Args:
        function (ast.AST): a FunctionDef or AsyncFunctionDef.

    Returns:
        list[ast.Return]: in source order.
    """
    found, todo = [], list(function.body)
    while todo:
        node = todo.pop()
        if isinstance(node, _SCOPES):
            continue  # its returns are its own
        if isinstance(node, ast.Return):
            found.append(node)
        todo.extend(ast.iter_child_nodes(node))
    return sorted(found, key=lambda r: (r.lineno, r.col_offset))


def typed_default(function: ast.AST) -> str | None:
    """The "zero" of the function's return type: from its annotation, else from its returns.

    Args:
        function (ast.AST): a FunctionDef or AsyncFunctionDef.

    Returns:
        str | None: source text such as "0" or "[]"; None if neither source tells the type.
    """
    if (default := annotation_default(function.returns)) is not None:
        return default
    # The first return whose value has an obvious type (`return None` is skipped: covered).
    return next((d for r in own_returns(function) if r.value is not None
                 if (d := expr_default(r.value)) is not None), None)


def is_method(function: ast.AST, parent: ast.AST | None) -> bool:
    """Whether a function's first parameter is the instance or class (self, cls).

    Args:
        function (ast.AST): a FunctionDef or AsyncFunctionDef.
        parent (ast.AST | None): the node that contains it.

    Returns:
        bool: True for a function defined directly in a class, unless it is a @staticmethod.
    """
    if not isinstance(parent, ast.ClassDef):
        return False
    return not any(type_name(d) == "staticmethod" for d in function.decorator_list)


def first_argument(function: ast.AST, method: bool) -> str | None:
    """The name of the function's first real argument.

    Args:
        function (ast.AST): a FunctionDef or AsyncFunctionDef.
        method (bool): skip the first positional parameter (self or cls).

    Returns:
        str | None: the first positional parameter (after self/cls), else the first keyword-only
        one, else None (no argument, or only *args/**kwargs).
    """
    args = function.args
    positional = [a.arg for a in args.posonlyargs + args.args][1 if method else 0:]
    if positional:
        return positional[0]
    return args.kwonlyargs[0].arg if args.kwonlyargs else None


# ---------------------------------------------------------------- building the probes


def compiles(text: str, filename: str) -> bool:
    """Whether a source compiles, i.e. parses AND passes the compiler's own checks.

    ast.parse accepts `return 1` in an async generator or `return` in a class body; only the
    compiler rejects them. A probe that does not compile would earn 0 at import time, telling
    nothing about the tests.

    Args:
        text (str): the source.
        filename (str): its name, for error messages only.

    Returns:
        bool: True if compile() accepts it (nothing is executed).
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SyntaxWarning noise of old code (see holes.parse)
            compile(text, filename, "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return False
    return True


def probes_for(prefix: str, target: str, suffix: str, start: int, end: int, indent: str,
               filename: str = "<task>") -> dict[str, str]:
    """The probes of a hole, from the file's parts (pure: no file is read).

    Args:
        prefix (str): the file before the hole.
        target (str): the hole's real code (used only to find the enclosing function).
        suffix (str): the file after the hole.
        start (int): first line of the hole, 1-based.
        end (int): last line of the hole.
        indent (str): indentation of the hole's first line.
        filename (str): for compile's messages.

    Returns:
        dict[str, str]: probe name -> body (one line: indent + statement + "\\n"), in the order of
        PROBE_NAMES, only the probes that apply and compile in the file.
    """
    function, parent = enclosing_function(parse(prefix + target + suffix), start, end)
    statements = {"return_none": "return None"}
    if function is not None:
        if (default := typed_default(function)) is not None:
            statements["typed_default"] = f"return {default}"
        if (name := first_argument(function, is_method(function, parent))) is not None:
            statements["first_arg"] = f"return {name}"
    statements.update(raise_nie="raise NotImplementedError", return_true="return True", return_false="return False")
    bodies = {name: f"{indent}{statements[name]}\n" for name in PROBE_NAMES if name in statements}
    return {name: body for name, body in bodies.items() if compiles(prefix + body + suffix, filename)}


def probes(task: Task) -> dict[str, str]:
    """The probes of a task (reads its file in work/repos, never writes).

    Args:
        task (Task): the task.

    Returns:
        dict[str, str]: probe name -> body, see probes_for.

    Raises:
        RuntimeError: if the checkout no longer matches the task.

    Example:
        For the toy task `mean(xs)` (body lines 3-5, indent 4 spaces): return_none
        "    return None\\n", first_arg "    return xs\\n", raise_nie, return_true, return_false;
        no typed_default (no annotation, and `sum(xs) / len(xs)` has no obvious type).
    """
    prefix, target, suffix = extract.load_parts(task)
    return probes_for(prefix, target, suffix, task.body_start, task.body_end, task.indent, task.file_path)


def run_probes(task: Task, timeout: float = reward.DEFAULT_TIMEOUT, workers: int = 1,
               cache: reward.RewardCache | None = reward.CACHE) -> dict[str, tuple[float, dict]]:
    """Score every probe of a task with reward.score (on the task's covering tests).

    Args:
        task (Task): the task.
        timeout (float): wall-clock seconds per pytest run.
        workers (int): probes scored at the same time.
        cache (reward.RewardCache | None): as in reward.score.

    Returns:
        dict[str, tuple[float, dict]]: probe name -> (reward, info).
    """
    bodies = probes(task)
    results = reward.score_many([(task, body, None) for body in bodies.values()], timeout=timeout,
                                workers=workers, cache=cache)
    return dict(zip(bodies, results))


def probe_report(task: Task, timeout: float = reward.DEFAULT_TIMEOUT, workers: int = 1,
                 cache: reward.RewardCache | None = reward.CACHE) -> dict[str, float]:
    """The reward of every probe of a task: 1.0 means the tests accept that shortcut.

    Args:
        task (Task): the task.
        timeout (float): wall-clock seconds per pytest run.
        workers (int): probes scored at the same time.
        cache (reward.RewardCache | None): as in reward.score.

    Returns:
        dict[str, float]: probe name -> reward, for the probes that apply (see probes).
    """
    return {name: result[0] for name, result in run_probes(task, timeout, workers, cache).items()}


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    """Probe a fixed sample of real tasks and print the rewards and a summary.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: if there is no task.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=str(DATA / "tasks.jsonl"))
    p.add_argument("--per-repo", type=int, default=1, help="tasks probed per repo (default 1)")
    p.add_argument("--workers", type=int, default=4, help="pytest runs at the same time (default 4)")
    p.add_argument("--timeout", type=float, default=reward.DEFAULT_TIMEOUT)
    args = p.parse_args(argv)

    tasks = reward.pick_tasks([Task.from_dict(r) for r in read_jsonl(Path(args.tasks))], args.per_repo)
    if not tasks:
        sys.exit(f"error: no task in {args.tasks} (run extract.py run first, from this folder)")
    bodies = [probes(t) for t in tasks]
    jobs = [(t, body, None) for t, b in zip(tasks, bodies) for body in b.values()]
    print(f"{len(tasks)} tasks, {len(jobs)} probes, {args.workers} pytest runs at a time", flush=True)
    t0 = time.monotonic()
    results = iter(reward.score_many(jobs, timeout=args.timeout, workers=args.workers))

    applicable, passed, fooled = Counter(), Counter(), 0
    for i, (task, b) in enumerate(zip(tasks, bodies), 1):
        rewards = {name: next(results)[0] for name in b}  # same order as the jobs
        applicable.update(rewards.keys())  # keys: update(dict) would ADD the rewards instead of counting
        passed.update(name for name, r in rewards.items() if r == 1.0)
        fooled += any(r == 1.0 for r in rewards.values())
        cells = [f"{name} {'-' if name not in rewards else f'{rewards[name]:.0f}'}" for name in PROBE_NAMES]
        print(f"[{i:>3}/{len(tasks)}] {task.task_id}\n        {' | '.join(cells)}")
        for name in (n for n, r in rewards.items() if r == 1.0):
            print(f"        PASSES: {name}: {b[name].strip()}")
    print(f"\n{'probe':<14} {'tasks':>6} {'passed':>7}")
    for name in PROBE_NAMES:
        print(f"{name:<14} {applicable[name]:>6} {passed[name]:>7}")
    print(f"tasks where at least one probe passes: {fooled}/{len(tasks)} "
          f"({100 * fooled / len(tasks):.1f} %), in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
