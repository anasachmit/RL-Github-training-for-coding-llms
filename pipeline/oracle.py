"""Pilot step 2: differential testing on recorded calls, a second opinion on the reward.

The reward (reward.py) asks "do the covering tests pass?". Tests do not check everything: if
no test reads what `log_call` returns, `pass` earns the reward. This module asks another
question: does the answer BEHAVE like the original code on the inputs the tests really gave it?

  record(task)      -> dict   run the covering tests on the ORIGINAL code, in a temporary copy,
                              with a recorder on the function around the hole (task.qualname);
                              keep up to MAX_CALLS distinct calls: the arguments pickled at
                              entry, then the return value (or the exception type), the
                              arguments' state after the call, and the ids of the tests that
                              made this input (to split calls by test file later: file_split). Calls that cannot be pickled are
                              skipped and counted. Each kept call is then replayed on the original
                              code in a FRESH copy; a call whose replay differs (it depends on the
                              clock, on randomness, on files the tests made...) is dropped as
                              unstable. -> data/calls/<sha256(task_id)[:16]>.pkl
  check(task, body) -> dict   {"agree": bool | None, "n_calls": int, "mismatch": str | None,
                               "reason": str | None}: replay the kept calls on the function with
                              `body` in the hole (temporary copy, subprocess, time limits);
                              agree is None when nothing usable was recorded (reason says why).
  validity(rec)     -> (bool, str | None)   is the oracle worth asking for this task? Recording
                              also replays B4's `pass` stub: the oracle is valid only if it
                              disagrees with `pass` (record["oracle_valid"]). Where `pass` agrees
                              (a function whose only effect is a file, say) or no call was kept,
                              its "agree" means nothing.

A reward of 1 with agree False is a likely false positive of the tests: the answer passes them
but does not do what the original does. score_completions.py measures how often it happens.

How it works, and why:
  - The recorder is a pytest plugin (written next to the copy, loaded with -p) using
    sys.monitoring (Python 3.12+): it only pays for the function it watches (every other code
    location is switched off after its first event), sees calls in every thread, and does not
    clash with coverage's sys.settrace. It matches the function by file, qualname and first line,
    so it sees every call, whatever name the caller imported it under.
  - The recorded arguments are unpickled ONLY in the replay subprocess, inside the copy, never in
    this process: unpickling runs code of the repo. The recorder hands its results back as JSON.
  - Replays run with PYTHONHASHSEED=0 like the recording, so set orders match.
  - The recording and every replay start through sandbox.run, as reward.py's pytest does: a
    launcher in its own session, memory/process/file-size limits, the group killed at the end.
    A replay that loops, eats memory, kills its parent or its process group only ends itself
    (its calls then count as not finished: "the replay process died").

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 oracle.py --workers 8              # record every exercise of data/exercises.jsonl
  python3 oracle.py --limit 20 --calls-dir data/smoke/calls
  python3 oracle.py --summary-only           # what data/calls holds for those exercises

WARNING: like reward.py, this runs repo code (and, in check, model-written code). Run it in
WSL/Docker/a VM, never on a machine with secrets in reach.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import pickle
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import fields
from pathlib import Path

import extract
import mutants
import reward
import sandbox
from corpus import read_jsonl
from extract import DATA, Task
from holes import iter_functions, parse

CALLS = DATA / "calls"
FORMAT = 3               # layout version of the .pkl files written now (3: each call has "tests")
READABLE = (2, 3)        # versions check() can use; an older one, or one below FORMAT, is recorded again
MAX_CALLS = 50           # distinct calls kept per task
MAX_ATTEMPTS = 1000      # calls whose arguments the recorder pickles before it stops trying
MAX_PICKLE = 1_000_000   # bytes: arguments or results bigger than this are skipped (and counted)
CALL_LIMIT_MIN = 5.0     # seconds: the smallest time limit of one replayed call (POSIX only)
CALL_LIMIT_FACTOR = 20   # a call's limit = max(CALL_LIMIT_MIN, CALL_LIMIT_FACTOR * its recorded time)
REPLAY_OVERHEAD = 60.0   # seconds added to the calls' limits for a whole replay (start, imports)
RECORDER_MODULE = "_oracle_recorder"
REPLAY_SCRIPT = "_oracle_replay.py"

# The recorder plugin, loaded with -p by the test process: stdlib only (the test process has the
# repo env, not ours). Results go back as JSON (pickled values base64-encoded): this process
# must never unpickle what the repo's code produced.
RECORDER_SOURCE = r'''"""Written by oracle.py: records the calls of one function while the tests run."""
import base64
import json
import os
import pickle
import sys
import threading
import time

FILE = os.path.normcase(os.path.realpath(os.environ["ORACLE_FILE"]))
QUALNAME = os.environ["ORACLE_QUALNAME"]
FIRSTLINENO = int(os.environ["ORACLE_FIRSTLINENO"])
MAX_CALLS = int(os.environ["ORACLE_MAX_CALLS"])
MAX_ATTEMPTS = int(os.environ["ORACLE_MAX_ATTEMPTS"])
MAX_PICKLE = int(os.environ["ORACLE_MAX_PICKLE"])
CO_VARARGS, CO_VARKEYWORDS = 0x04, 0x08

stats = {"n_seen": 0, "n_unpicklable": 0, "n_large": 0, "n_duplicate": 0, "n_errors": 0}
calls = []         # finished calls, in the order they ended
seen = {}          # pickled arguments already taken (one call per distinct input) -> the tests that made them
current = {"test": None}  # the id of the test running now (None: collection, session start/end)
pending = {}       # id(frame) -> (pickled arguments, start time, the argument objects)
targets = set()    # code objects known to be the watched function
meta = {"module": None, "sys_path": None, "attempts": 0}
local = threading.local()  # local.busy: we are pickling; calls made by pickling are not recorded
mon = getattr(sys, "monitoring", None)
TOOL = None


def is_target(code):
    """Whether a code object is the watched function (same file, qualname and first line)."""
    if code in targets:
        return True
    if code.co_firstlineno != FIRSTLINENO or getattr(code, "co_qualname", code.co_name) != QUALNAME:
        return False
    if os.path.normcase(os.path.realpath(code.co_filename)) != FILE:
        return False
    targets.add(code)
    return True


def arguments(frame, code):
    """The call's (args, kwargs), rebuilt from the frame's parameters at entry."""
    names, values = code.co_varnames, frame.f_locals
    n, k = code.co_argcount, code.co_kwonlyargcount
    args = [values[name] for name in names[:n]]
    kwargs = {name: values[name] for name in names[n:n + k]}
    i = n + k
    if code.co_flags & CO_VARARGS:
        args.extend(values[names[i]])
        i += 1
    if code.co_flags & CO_VARKEYWORDS:
        kwargs.update(values[names[i]])
    return tuple(args), kwargs


def snapshot(value, count=True):
    """Pickle a value now (a deep copy of its current state); None if impossible or too big."""
    local.busy = True
    try:
        data = pickle.dumps(value, protocol=4)
    except Exception:
        if count:
            stats["n_unpicklable"] += 1
        return None
    finally:
        local.busy = False
    if len(data) > MAX_PICKLE:
        if count:
            stats["n_large"] += 1
        return None
    return data


def pytest_runtest_logstart(nodeid, location):
    """A test begins (its setup, call and teardown follow): the calls from now on are its own."""
    current["test"] = nodeid


def pytest_runtest_logfinish(nodeid, location):
    """A test ended: calls until the next one (session teardown) belong to no test."""
    current["test"] = None


def on_start(code, offset):
    """PY_START: a call of some function begins."""
    if not is_target(code):
        return mon.DISABLE  # never again for this code location: unwatched code costs nothing
    if getattr(local, "busy", False):
        return None
    try:
        stats["n_seen"] += 1
        if meta["attempts"] >= MAX_ATTEMPTS:
            return None
        meta["attempts"] += 1
        frame = sys._getframe(1)  # the frame of the call that triggered the event
        if meta["module"] is None:
            meta["module"] = frame.f_globals.get("__name__")
            meta["sys_path"] = list(sys.path)
        args = arguments(frame, code)
        data = snapshot(args)
        if data is None:
            return None
        if data in seen:  # an input already taken: note which test made it too
            stats["n_duplicate"] += 1
            if current["test"] not in seen[data]:
                seen[data].append(current["test"])
            return None
        if len(calls) + len(pending) >= MAX_CALLS:
            return None  # a new input past the cap: not kept (duplicates above are still noted)
        seen[data] = [current["test"]]
        pending[id(frame)] = (data, time.perf_counter(), args)
    except Exception:  # the recorder must never break a test
        stats["n_errors"] += 1
    return None


def finish(code, kind, value):
    """A watched call ended: store its outcome and the arguments' state after it."""
    entry = pending.pop(id(sys._getframe(2)), None)  # 2: finish <- callback <- the call's frame
    if entry is None:
        return
    data, start, args = entry
    seconds = time.perf_counter() - start
    try:
        if kind == "return":
            result = snapshot(value)
            if result is None:
                return
            outcome = ["return", base64.b64encode(result).decode("ascii")]
        else:
            outcome = ["raise", type(value).__module__ + "." + type(value).__qualname__]
        effects = snapshot(args, count=False)  # None: compare the outcome only
        calls.append({"args": base64.b64encode(data).decode("ascii"), "outcome": outcome,
                      "effects": None if effects is None else base64.b64encode(effects).decode("ascii"),
                      "seconds": seconds})
    except Exception:
        stats["n_errors"] += 1


def on_return(code, offset, value):
    """PY_RETURN: a function returns a value."""
    if code not in targets:
        return mon.DISABLE
    finish(code, "return", value)
    return None


def on_unwind(code, offset, exception):
    """PY_UNWIND: an exception leaves a function (not a local event: cannot be disabled)."""
    if code in targets:
        finish(code, "raise", exception)


if mon is not None:
    TOOL = next((i for i in (4, 3, 2, 5, 0) if mon.get_tool(i) is None), None)  # 1 is coverage's
    if TOOL is not None:
        mon.use_tool_id(TOOL, "oracle-recorder")
        mon.register_callback(TOOL, mon.events.PY_START, on_start)
        mon.register_callback(TOOL, mon.events.PY_RETURN, on_return)
        mon.register_callback(TOOL, mon.events.PY_UNWIND, on_unwind)
        mon.set_events(TOOL, mon.events.PY_START | mon.events.PY_RETURN | mon.events.PY_UNWIND)


def pytest_sessionfinish(session, exitstatus):
    """Stop recording and write what was recorded."""
    error = None
    if mon is None:
        error = "the repo env runs Python " + sys.version.split()[0] + ": sys.monitoring needs 3.12+"
    elif TOOL is None:
        error = "no free sys.monitoring tool id"
    else:
        mon.set_events(TOOL, 0)
    loaded = False
    for module in list(sys.modules.values()):
        try:
            name = getattr(module, "__file__", None)
        except Exception:
            continue
        if isinstance(name, str) and os.path.normcase(os.path.realpath(name)) == FILE:
            loaded = True
    kept = calls[:MAX_CALLS]
    for call in kept:  # every test that made this input, in the order they ran (None: outside a test)
        call["tests"] = seen.get(base64.b64decode(call["args"]), [])
    payload = {"calls": kept, "stats": stats, "module": meta["module"],
               "sys_path": meta["sys_path"], "module_loaded": loaded, "error": error}
    with open(os.environ["ORACLE_OUT"], "w", encoding="utf-8") as out:
        json.dump(payload, out)
'''

# The replay script, run by the repo env's Python inside a copy: stdlib only. It unpickles the
# recorded calls (this needs the repo's classes, which only the copy has), calls the function,
# compares, and writes one JSON line per call as soon as it is done (a crash keeps the others).
REPLAY_SOURCE = r'''"""Written by oracle.py: replays recorded calls of one function and compares the outcomes."""
import asyncio
import importlib
import importlib.util
import inspect
import json
import os
import pickle
import re
import signal
import sys

ADDRESS = re.compile(r" at 0x[0-9A-Fa-f]+")


class CallTimeout(BaseException):
    """Raised by the alarm when one call runs too long (BaseException: `except Exception` misses it)."""


class Alarm:
    """A per-call time limit with SIGALRM; does nothing where there is no setitimer (Windows)."""

    def __init__(self, seconds):
        self.seconds = seconds

    def __enter__(self):
        if hasattr(signal, "setitimer"):
            signal.signal(signal.SIGALRM, self.fire)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, *exc):
        if hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, 0)
        return False

    @staticmethod
    def fire(signum, frame):
        raise CallTimeout()


def qualified(cls):
    """'module.Qualname' of a class, e.g. 'builtins.ValueError'."""
    return cls.__module__ + "." + cls.__qualname__


def same(got, want):
    """Whether two values match: ==, else identical pickles, else equal reprs (addresses masked).

    == alone is not enough: objects without __eq__ compare by identity (two equal records would
    differ), a float NaN is not equal to itself, and numpy arrays return arrays. Identical pickles
    mean identical state.
    """
    try:
        verdict = got == want
        if (isinstance(verdict, bool) or type(verdict).__name__ == "bool_") and verdict:
            return True
    except Exception:
        pass
    try:
        return pickle.dumps(got, protocol=4) == pickle.dumps(want, protocol=4)
    except Exception:
        try:
            return ADDRESS.sub("", repr(got)) == ADDRESS.sub("", repr(want))
        except Exception:
            return False


def short(value, n=160):
    """A repr cut to n characters, for messages."""
    try:
        text = ADDRESS.sub("", repr(value))
    except Exception:
        text = "<unprintable " + type(value).__name__ + ">"
    return text if len(text) <= n else text[:n - 3] + "..."


def find_function(start, qualname, firstlineno, limit=200):
    """The plain function with that qualname and first line, reachable from `start`.

    Looks through what decorators leave: staticmethod/classmethod (__func__), properties
    (fget/fset/fdel), functools.wraps (__wrapped__), partial and cached_property (func), and the
    cells of closures (a decorator without functools.wraps keeps the function there).
    """
    todo, seen = [start], set()
    while todo and len(seen) < limit:
        item = todo.pop(0)
        if id(item) in seen:
            continue
        seen.add(id(item))
        code = getattr(item, "__code__", None)
        if (code is not None and code.co_firstlineno == firstlineno
                and getattr(code, "co_qualname", code.co_name) == qualname):
            return item
        for attr in ("__func__", "fget", "fset", "fdel", "__wrapped__", "func"):
            try:
                inner = getattr(item, attr, None)
            except Exception:
                inner = None
            if inner is not None:
                todo.append(inner)
        for cell in getattr(item, "__closure__", None) or ():
            try:
                todo.append(cell.cell_contents)
            except ValueError:  # an empty cell
                pass
    return None


def load_module(name, path):
    """Import the task's module as the tests did: by name, else straight from its file.

    Tests sometimes load a script with importlib.util.spec_from_file_location("name", path): the
    name then exists in no folder of sys.path, and only the file can be loaded.
    """
    try:
        return importlib.import_module(name)
    except ImportError:
        file_spec = importlib.util.spec_from_file_location(name, path)
        if file_spec is None:
            raise
        module = importlib.util.module_from_spec(file_spec)
        sys.modules[name] = module  # pickled classes of this module are looked up under its name
        file_spec.loader.exec_module(module)
        return module


def resolve(spec):
    """Import the task's module from the copy and return the plain function to call."""
    module = load_module(spec["module"], spec["path"])
    where = os.path.normcase(os.path.realpath(getattr(module, "__file__", None) or "?"))
    if where != spec["file"]:
        raise ImportError(spec["module"] + " was imported from " + where + ", not from the copy")
    obj, found = module, None
    try:
        for part in spec["qualname"].split("."):
            namespace = getattr(obj, "__dict__", {})
            # The class's own __dict__ keeps staticmethod/classmethod/property objects unbound.
            obj = namespace[part] if part in namespace else getattr(obj, part)
        found = find_function(obj, spec["qualname"], spec["firstlineno"])
    except (AttributeError, KeyError):
        pass
    if found is None:
        # The name may point to something else now (a later definition with the same name):
        # look at every global of the module and every attribute of its classes.
        for value in list(vars(module).values()):
            found = find_function(value, spec["qualname"], spec["firstlineno"])
            if found is None and isinstance(value, type):
                for attr in list(vars(value).values()):
                    found = find_function(attr, spec["qualname"], spec["firstlineno"])
                    if found is not None:
                        break
            if found is not None:
                break
    if found is None:
        raise LookupError("no function " + spec["qualname"] + " at line " + str(spec["firstlineno"]))
    return found


def replay(function, call):
    """Call the function with one recorded call's arguments and compare with what was recorded."""
    try:
        args, kwargs = pickle.loads(call["args"])
        kind, recorded = call["outcome"]
        want = pickle.loads(recorded) if kind == "return" else recorded
        effects = pickle.loads(call["effects"]) if call["effects"] is not None else None
    except BaseException as e:  # e.g. the class of an argument cannot be imported here
        return {"status": "unloadable", "detail": type(e).__name__ + ": " + str(e)[:200]}
    try:
        with Alarm(call["limit"]):
            result = function(*args, **kwargs)
            if inspect.iscoroutine(result):  # an async def: its result is what the coroutine returns
                result = asyncio.run(result)
        got = ("return", result)
    except CallTimeout:
        return {"status": "mismatch", "detail": "no result within %.0f s" % call["limit"]}
    except BaseException as e:  # SystemExit and KeyboardInterrupt raised by the code count too
        got = ("raise", qualified(type(e)))
    try:
        if kind == "raise" and got != ("raise", want):
            detail = "raised " + want + " in the original, " + (
                "raised " + got[1] if got[0] == "raise" else "returned " + short(got[1])) + " here"
        elif kind == "return" and got[0] == "raise":
            detail = "returned " + short(want) + " in the original, raised " + got[1] + " here"
        elif kind == "return" and not same(got[1], want):
            detail = "returned " + short(want) + " in the original, " + short(got[1]) + " here"
        elif effects is not None and not same((args, kwargs), effects):
            detail = ("left its arguments as " + short(effects) + " in the original, as "
                      + short((args, kwargs)) + " here")
        else:
            return {"status": "agree"}
    except CallTimeout:  # the alarm fired just after the call: the result is still valid
        return {"status": "agree"}
    return {"status": "mismatch", "detail": detail}


def main(spec_path, out_path):
    """Replay every call of the spec file; one JSON line per call in out_path."""
    with open(spec_path, "rb") as f:
        spec = pickle.load(f)
    sys.path[:0] = spec["sys_path"]  # the test process's folders of the copy, in its order
    with open(out_path, "w", encoding="utf-8") as out:
        try:
            function = resolve(spec)
        except BaseException as e:
            out.write(json.dumps({"status": "load_error", "detail": type(e).__name__ + ": " + str(e)[:300]}) + "\n")
            return
        for call in spec["calls"]:
            out.write(json.dumps(replay(function, call)) + "\n")
            out.flush()  # if a later call kills the process, this result is kept


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''


# ---------------------------------------------------------------- the task's function


def calls_path(task_id: str, folder: Path = CALLS) -> Path:
    """Where the recorded calls of a task go: <folder>/<first 16 hex digits of sha256(task_id)>.pkl.

    Args:
        task_id (str): the task's id (it contains "/" and ":", hence the hash).
        folder (Path): the calls folder.

    Returns:
        Path: the file.
    """
    return folder / f"{hashlib.sha256(task_id.encode('utf-8')).hexdigest()[:16]}.pkl"


def own_nodes(function: ast.AST) -> list[ast.AST]:
    """The nodes of a function's own code, not of the functions, lambdas or classes inside it.

    Args:
        function (ast.AST): a FunctionDef or AsyncFunctionDef.

    Returns:
        list[ast.AST]: in no particular order.
    """
    found, todo = [], list(function.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue  # its yields are its own
        found.append(node)
        todo.extend(ast.iter_child_nodes(node))
    return found


def function_info(task: Task) -> tuple[int, bool]:
    """Where the task's function starts, as its code object says, and whether it is a generator.

    Args:
        task (Task): the task.

    Returns:
        tuple[int, bool]: (first line: the first decorator's line if decorated, as in
        code.co_firstlineno; True if the function itself yields).

    Raises:
        LookupError: if no function task.qualname contains the hole.
        RuntimeError: if the checkout no longer matches the task.
    """
    prefix, target, suffix = extract.load_parts(task)
    for node, qualname in iter_functions(parse(prefix + target + suffix).body):
        if qualname == task.qualname and node.lineno < task.body_start <= node.end_lineno:
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            return first, any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in own_nodes(node))
    raise LookupError(f"{task.task_id}: no function {task.qualname} around line {task.body_start}")


# ---------------------------------------------------------------- copies and subprocesses


def make_copy(task: Task, body: str) -> tuple[Path, Path, Path]:
    """A temporary copy of the task's checkout with `body` in the hole, and a folder for our files.

    Args:
        task (Task): the task.
        body (str): what goes in the hole (normalized).

    Returns:
        tuple[Path, Path, Path]: (sandbox folder, copy, plugin folder); the caller removes the
        sandbox folder with reward.remove_tree.

    Raises:
        ValueError: if the candidate file does not parse (nothing is created then).
    """
    text, encoding = reward.candidate_source(task, body)
    if (error := reward.parse_error(text, encoding)) is not None:
        raise ValueError(error)
    folder = Path(tempfile.mkdtemp(prefix="oracle-", dir=reward.TMP_ROOT))
    copy = folder / "repo"
    shutil.copytree(extract.repo_paths(task.repo).repo, copy, ignore=reward.COPY_IGNORE, symlinks=True)
    (copy / task.file_path).write_bytes(text.encode(encoding))
    plugin = folder / "plugin"
    plugin.mkdir()
    return folder, copy, plugin


def oracle_env(task: Task, copy: Path, plugin: Path, extra: dict[str, str]) -> dict[str, str]:
    """The environment of our subprocesses: reward.py's sandbox env, with a fixed hash seed.

    Args:
        task (Task): the task.
        copy (Path): the copied checkout.
        plugin (Path): the folder of our plugin and script.
        extra (dict[str, str]): more variables.

    Returns:
        dict[str, str]: the environment.
    """
    # PYTHONHASHSEED: the recording and every replay iterate sets of strings in the same order.
    return reward.sandbox_env([*reward.import_roots(copy, task.file_path), plugin],
                              {"PYTHONHASHSEED": "0", **extra})


def relative_sys_path(entries: list[str] | None, copy: Path) -> list[str]:
    """The entries of the test process's sys.path that are inside the copy, relative to it.

    They are re-rooted in each replay's own copy, so the replay imports the module (and the
    classes of the recorded arguments) under the same names as the tests did.

    Args:
        entries (list[str] | None): sys.path as the recorder saw it ("" = the current folder, the copy).
        copy (Path): the copy the tests ran in.

    Returns:
        list[str]: posix paths relative to the copy ("." for the copy itself), in order, no duplicates.
    """
    root = os.path.normcase(os.path.realpath(copy))
    found = []
    for entry in entries or []:
        real = os.path.normcase(os.path.realpath(os.path.join(copy, entry)))  # "" and "." -> the copy
        if real == root:
            found.append(".")
        elif real.startswith(root + os.sep):
            found.append(Path(os.path.relpath(real, root)).as_posix())
    return list(dict.fromkeys(found))


def record_timeout(task: Task) -> float:
    """The wall-clock limit of the recording run: the rule of a mutant run (mutants.py)."""
    return max(mutants.MIN_TIMEOUT, mutants.TIMEOUT_FACTOR * task.tests_runtime_s)


def call_limit(seconds: float) -> float:
    """The time limit of one replayed call that took `seconds` when recorded."""
    return max(CALL_LIMIT_MIN, CALL_LIMIT_FACTOR * seconds)


def run_recorder(task: Task, firstlineno: int, timeout: float) -> tuple[dict | None, str | None]:
    """Run the covering tests on the original code with the recorder; return what it wrote.

    Args:
        task (Task): the task.
        firstlineno (int): the function's first line (function_info).
        timeout (float): wall-clock seconds.

    Returns:
        tuple[dict | None, str | None]: (the recorder's payload, its "sys_path" already made
        relative to the copy (relative_sys_path), or None; why there is none or why it cannot be
        trusted, else None).
    """
    folder, copy, plugin = make_copy(task, task.target)
    try:
        (plugin / f"{RECORDER_MODULE}.py").write_text(RECORDER_SOURCE, encoding="utf-8")
        (plugin / f"{reward.GUARD_MODULE}.py").write_text(reward.GUARD_SOURCE, encoding="utf-8")
        out, loaded = folder / "recorded.json", folder / "loaded.json"
        env = oracle_env(task, copy, plugin, {
            "ORACLE_FILE": str(copy / task.file_path), "ORACLE_QUALNAME": task.qualname,
            "ORACLE_FIRSTLINENO": str(firstlineno), "ORACLE_MAX_CALLS": str(MAX_CALLS),
            "ORACLE_MAX_ATTEMPTS": str(MAX_ATTEMPTS), "ORACLE_MAX_PICKLE": str(MAX_PICKLE),
            "ORACLE_OUT": str(out), "REWARD_GUARD_OUT": str(loaded)})
        python = extract.repo_paths(task.repo).python.absolute()
        cmd = [str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
               "-o", "addopts=", f"--timeout={reward.PER_TEST_TIMEOUT}",
               # Test temp files inside the sandbox folder: they disappear with it, so a call that needs
               # them fails its stability replay instead of failing every later check.
               f"--basetemp={folder / 'pytest-tmp'}",
               "-p", reward.GUARD_MODULE, "-p", RECORDER_MODULE, *task.covering_tests]
        # sandbox.run (as for the reward): a launcher in its own session, limits, group kill.
        if sandbox.run(cmd, copy, env, timeout, folder / "output.txt").timed_out:
            return None, f"the recording run hit its time limit ({timeout:.0f} s)"
        try:
            payload = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            output = reward.tail(folder / "output.txt", 300)
            return None, f"the test run ended before the recorder wrote its calls: {output!r}"
        files = reward.read_loaded_files(loaded) or []
        leaked = [f for f in files if reward.inside(f, extract.repo_paths(task.repo).repo)]
        if leaked:
            return None, f"isolation: the tests imported the original checkout, e.g. {leaked[0]}"
        if payload.get("error"):
            return None, payload["error"]
        payload["sys_path"] = relative_sys_path(payload["sys_path"], copy)  # while the copy exists
        return payload, None
    finally:
        reward.remove_tree(folder)


def replay(task: Task, body: str, meta: dict, calls: list[dict]) -> tuple[list[dict], bool, str | None]:
    """Replay calls on the function with `body` in the hole, in a fresh copy and a subprocess.

    Args:
        task (Task): the task.
        body (str): the function's hole content (normalized).
        meta (dict): "module", "qualname", "firstlineno", "sys_path" (relative to the copy).
        calls (list[dict]): recorded calls (args, outcome, effects as bytes; seconds).

    Returns:
        tuple[list[dict], bool, str | None]: (one row per call that finished, in order:
        {"status": "agree" | "mismatch" | "unloadable", "detail"}; or a single {"status":
        "load_error"} row; whether the whole replay hit its time limit; how the replay process
        ended if a signal ended it or its launcher, as sandbox.Outcome.reason says, else None).

    Raises:
        ValueError: if the candidate file does not parse.
    """
    folder, copy, plugin = make_copy(task, body)
    try:
        script, spec_file, results = plugin / REPLAY_SCRIPT, folder / "calls.pkl", folder / "results.jsonl"
        script.write_text(REPLAY_SOURCE, encoding="utf-8")
        spec = {"module": meta["module"], "qualname": meta["qualname"], "firstlineno": meta["firstlineno"],
                "path": str(copy / task.file_path),
                "file": os.path.normcase(os.path.realpath(copy / task.file_path)),
                "sys_path": [str(copy / entry) for entry in meta["sys_path"]],
                "calls": [{**call, "limit": call_limit(call["seconds"])} for call in calls]}
        spec_file.write_bytes(pickle.dumps(spec, protocol=4))  # protocol 4: any Python 3.8+ reads it
        timeout = REPLAY_OVERHEAD + sum(call["limit"] for call in spec["calls"])
        python = extract.repo_paths(task.repo).python.absolute()
        # A replay that kills its parent or its group, or eats the memory, only ends itself.
        outcome = sandbox.run([str(python), str(script), str(spec_file), str(results)], copy,
                              oracle_env(task, copy, plugin, {}), timeout, folder / "output.txt")
        rows = []
        if results.exists():
            for line in results.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    break  # a line cut by a crash: the calls after it did not finish either
        return rows, outcome.timed_out, None if outcome.timed_out else outcome.reason
    finally:
        reward.remove_tree(folder)


# ---------------------------------------------------------------- record


def empty_stats() -> dict[str, int]:
    """The counters of a record, all zero."""
    return {"n_seen": 0, "n_unpicklable": 0, "n_large": 0, "n_duplicate": 0, "n_errors": 0,
            "n_unloadable": 0, "n_unstable": 0, "n_kept": 0}


def decode_calls(raw: list[dict]) -> list[dict]:
    """The recorder's calls with their base64 fields turned back into bytes (still pickled)."""
    calls = []
    for call in raw:
        kind, value = call["outcome"]
        calls.append({"args": base64.b64decode(call["args"]),
                      "outcome": (kind, base64.b64decode(value) if kind == "return" else value),
                      "effects": None if call["effects"] is None else base64.b64decode(call["effects"]),
                      "seconds": float(call["seconds"]), "tests": list(call.get("tests") or [])})
    return calls


def record_calls(task: Task) -> dict:
    """Record a task's calls and keep the stable ones (see the module docstring); writes nothing.

    Args:
        task (Task): the task.

    Returns:
        dict: the record: format, task_id, qualname, file_path, firstlineno, module, sys_path,
        oracle_valid (the replay of `pass` disagrees), pass_check ({"agree", "n_calls",
        "mismatch"} of that replay, None without calls),
        calls (each {"args", "outcome", "effects", "seconds", "tests"}, values still pickled;
        "tests": the ids of every test that made this input, in the order they ran, None for a
        call made outside any test; see call_test_files), stats
        (n_seen, n_unpicklable, n_large, n_duplicate, n_errors, n_unloadable: pickled but not
        unpicklable in a fresh process, n_unstable: replayed differently, n_kept), reason (why
        no call was kept, else None).

    Raises:
        RuntimeError: if the checkout no longer matches the task.
        LookupError: if the task's function cannot be found in its file.
    """
    firstlineno, generator = function_info(task)
    rec = {"format": FORMAT, "task_id": task.task_id, "qualname": task.qualname, "file_path": task.file_path,
           "firstlineno": firstlineno, "module": None, "sys_path": [], "oracle_valid": False, "pass_check": None,
           "calls": [], "stats": empty_stats(), "reason": None}
    if generator:
        rec["reason"] = "generator function: its calls return iterators, not results (not supported)"
        return rec
    payload, why = run_recorder(task, firstlineno, record_timeout(task))
    if payload is None:
        rec["reason"] = why
        return rec
    rec["stats"].update({k: int(v) for k, v in payload["stats"].items() if k in rec["stats"]})
    rec["module"], rec["sys_path"] = payload["module"], payload["sys_path"]
    calls = decode_calls(payload["calls"])
    if not calls:
        rec["reason"] = ("no picklable call recorded" if payload["module"] else
                         "the tests never called the function" if payload["module_loaded"] else
                         "the tests never imported the task's file")
        return rec
    rows, _, _ = replay(task, task.target, rec, calls)
    if rows and rows[0]["status"] == "load_error":
        rec["stats"]["n_unstable"] = len(calls)
        rec["reason"] = f"the replay cannot load the function: {rows[0]['detail']}"
        return rec
    # A call is kept only if replaying it on the ORIGINAL code, in a fresh copy and process,
    # gives back what the tests saw: the same conditions a later check() has.
    rec["calls"] = [call for call, row in zip(calls, rows) if row["status"] == "agree"]
    unloadable = sum(1 for row in rows if row["status"] == "unloadable")
    rec["stats"].update(n_unloadable=unloadable, n_unstable=len(calls) - len(rec["calls"]) - unloadable,
                        n_kept=len(rec["calls"]))
    if not rec["calls"]:
        example = next((r.get("detail") for r in rows if r["status"] != "agree"), "the replay stopped")
        rec["reason"] = (f"no recorded call could be unpickled in a fresh process (e.g. {example})"
                         if unloadable == len(calls) else f"every recorded call was unstable (e.g. {example})")
        return rec
    # The validity test: an oracle that cannot tell B4's `pass` stub from the original (a function
    # whose only effect is a file or a global, inputs that never reach the code...) says nothing.
    stub_rows, timed_out, died = replay(task, reward.stub_body(task), rec, rec["calls"])
    agree, compared, mismatch = verdict(stub_rows, len(rec["calls"]), timed_out, died)
    rec["pass_check"] = {"agree": agree, "n_calls": compared, "mismatch": mismatch}
    rec["oracle_valid"] = agree is False
    return rec


def write_record(rec: dict, folder: Path = CALLS) -> Path:
    """Write a record atomically (a temporary file renamed: a killed run leaves no half file).

    Args:
        rec (dict): see record_calls.
        folder (Path): the calls folder.

    Returns:
        Path: the file written.
    """
    path = calls_path(rec["task_id"], folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rec, protocol=4))
    os.replace(tmp, path)
    return path


def load_record(task_id: str, folder: Path = CALLS) -> dict | None:
    """The record of a task, or None if there is none (or one of a version check() cannot use).

    Version 2 has no "tests" in its calls; check() needs none, so it is still read (the pilot's
    data/calls is version 2). main() records it again as version 3.

    The file holds only builtins (the arguments stay pickled bytes inside it), so loading it
    runs no repo code.

    Args:
        task_id (str): the task's id.
        folder (Path): the calls folder.

    Returns:
        dict | None: the record.
    """
    path = calls_path(task_id, folder)
    if not path.exists():
        return None
    rec = pickle.loads(path.read_bytes())
    return rec if rec.get("format") in READABLE else None


def record(task: Task, folder: Path = CALLS) -> dict:
    """Record a task's calls and write them to <folder>/<sha256(task_id)[:16]>.pkl.

    Args:
        task (Task): the task.
        folder (Path): the calls folder (default data/calls).

    Returns:
        dict: the record (see record_calls).

    Example:
        For the toy task `mean` (tests: mean([1, 2, 3]) == 2, mean([]) raises ValueError): 2 calls
        kept, one returning 2.0, one raising builtins.ValueError.
    """
    rec = record_calls(task)
    write_record(rec, folder)
    return rec


# ---------------------------------------------------------------- check


def verdict(rows: list[dict], n: int, timed_out: bool,
            died: str | None = None) -> tuple[bool | None, int, str | None]:
    """Turn a replay's rows into (agree, calls compared, first mismatch).

    Args:
        rows (list[dict]): replay rows (see replay).
        n (int): how many calls were sent.
        timed_out (bool): the whole replay was killed at its time limit.
        died (str | None): how the replay process ended when a signal ended it or its launcher
            (replay's third value); None = unknown (os._exit, an exception that ended it...).
            Set while every call agreed, it still means disagreement: the body signalled its
            parent (the launcher), and the replay could only finish because the kill came late.

    Returns:
        tuple[bool | None, int, str | None]: agree is None if no call could be compared.
    """
    if rows and rows[0]["status"] == "load_error":
        return False, 0, f"cannot load the function: {rows[0]['detail']}"
    compared = 0
    for i in range(n):
        if i >= len(rows):  # the process died, or was killed, during call i
            why = ("the replay hit its time limit" if timed_out else
                   f"the replay process died ({died or 'os._exit, a crash'})")
            return False, compared, f"call {i + 1}/{n}: {why}"
        if rows[i]["status"] == "unloadable":
            continue  # its arguments do not load here: says nothing about the body
        compared += 1
        if rows[i]["status"] != "agree":
            return False, compared, f"call {i + 1}/{n}: {rows[i]['detail']}"
    if died is not None:
        return False, compared, f"the replay process died after its last call ({died})"
    return (True if compared else None), compared, None


def check(task: Task, body: str, folder: Path = CALLS) -> dict:
    """Replay a task's recorded calls on the function with `body` in the hole.

    Args:
        task (Task): the task.
        body (str): the answer (as for reward.score; a missing final line break is added).
        folder (Path): the calls folder.

    Returns:
        dict: {"agree": bool | None, "n_calls": calls compared, "mismatch": the first difference
        (or why the replay failed), "reason": why agree is None, else None}.

    Example:
        For the toy task `log_call`, whose test never reads the result: check(task, "    pass\\n")
        gives agree False, mismatch "call 1/1: returned '[info] called x' in the original, None
        here", although reward.score gives `pass` 1.0.
    """
    rec = load_record(task.task_id, folder)
    if rec is None:
        return {"agree": None, "n_calls": 0, "mismatch": None, "reason": "not recorded (run oracle.py first)"}
    if not rec["calls"]:
        return {"agree": None, "n_calls": 0, "mismatch": None, "reason": rec["reason"]}
    try:
        rows, timed_out, died = replay(task, reward.normalize_body(body), rec, rec["calls"])
    except ValueError as e:  # the candidate file is not valid Python
        return {"agree": False, "n_calls": 0, "mismatch": f"the file does not parse: {e}", "reason": None}
    agree, compared, mismatch = verdict(rows, len(rec["calls"]), timed_out, died)
    return {"agree": agree, "n_calls": compared, "mismatch": mismatch,
            "reason": "no recorded call could be loaded" if agree is None else None}


# ---------------------------------------------------------------- command line


def validity(rec: dict | None) -> tuple[bool, str | None]:
    """Whether a task's oracle verdicts can be trusted, and if not, why.

    Args:
        rec (dict | None): the task's record (load_record), or None.

    Returns:
        tuple[bool, str | None]: (True, None) if the oracle disagrees with `pass`; otherwise
        (False, one of "not recorded", "no stable calls", "pass agrees", "pass check gave no verdict").
    """
    if rec is None:
        return False, "not recorded"
    if not rec["calls"]:
        return False, "no stable calls"
    if rec["oracle_valid"]:
        return True, None
    return False, "pass agrees" if (rec["pass_check"] or {}).get("agree") else "pass check gave no verdict"


def call_test_files(call: dict) -> list[str]:
    """The test files whose tests made a recorded call, sorted ([] if unknown).

    Args:
        call (dict): a call of a record; a version-2 record has no "tests" (unknown).

    Returns:
        list[str]: e.g. ["tests/test_a.py", "tests/test_b.py"] for a call made by
        "tests/test_a.py::test_x" and "tests/test_b.py::T::test_y".
    """
    return sorted({test.split("::")[0] for test in call.get("tests") or [] if test})


def file_split(rec: dict) -> dict:
    """How a record's calls spread over test files, for a reward / held-out split by file.

    Args:
        rec (dict): a record.

    Returns:
        dict: known (every call has its tests: a version-3 record), files (the distinct test
        files of its calls), own (file -> how many calls ONLY that file makes: the calls a split
        by file can put on one side without the other side seeing them).
    """
    calls = rec.get("calls") or []
    known = rec.get("format", 0) >= 3 and all("tests" in call for call in calls)
    own: Counter = Counter()
    for call in calls:
        if len(files := call_test_files(call)) == 1:
            own[files[0]] += 1
    files = sorted({f for call in calls for f in call_test_files(call)})
    return {"known": known, "files": files, "own": dict(own)}


def task_of(row: dict) -> Task:
    """The Task of a line of data/tasks.jsonl or data/exercises.jsonl (extra keys ignored)."""
    return Task(**{f.name: row[f.name] for f in fields(Task)})


def usable(row: dict) -> bool:
    """False for an exercise whose original code fails in the sandbox (nothing to compare with)."""
    return "quality" not in row or row["quality"].get("k_cov") is not None


def record_line(i: int, total: int, rec: dict) -> str:
    """One progress line: the calls kept and where the others went."""
    s = rec["stats"]
    detail = (f"seen {s['n_seen']}, duplicate {s['n_duplicate']}, unpicklable {s['n_unpicklable']}, "
              f"large {s['n_large']}, unloadable {s['n_unloadable']}, unstable {s['n_unstable']}")
    valid, why = validity(rec)
    state = "valid" if valid else f"NOT valid: {why}"
    tail = f"  ({rec['reason']})" if rec["reason"] else ""
    return f"[{i:>4}/{total}] {rec['task_id']}  kept {s['n_kept']}  {state}  ({detail}){tail}"


def summary_lines(records: list[dict]) -> list[str]:
    """What the calls folder holds for a set of tasks: coverage of the oracle, losses, reasons."""
    if not records:
        return ["  (no record yet)"]
    kept = [r["stats"]["n_kept"] for r in records]
    with_calls = [k for k in kept if k]
    totals = Counter()
    for r in records:
        totals.update(r["stats"])
    lines = [f"  {len(with_calls)}/{len(records)} tasks have at least one stable call "
             f"({100 * len(with_calls) / len(records):.0f} %)"]
    if with_calls:
        lines.append(f"  calls kept per such task: median {statistics.median(with_calls):g}, "
                     f"min {min(with_calls)}, max {max(with_calls)}")
    lines.append(f"  calls seen {totals['n_seen']}: duplicate {totals['n_duplicate']}, unpicklable "
                 f"{totals['n_unpicklable']}, large {totals['n_large']}, unloadable {totals['n_unloadable']}, "
                 f"unstable {totals['n_unstable']}, kept {totals['n_kept']}")
    reasons = Counter(r["reason"].split(":")[0] for r in records if r["reason"])
    for reason, k in reasons.most_common():
        lines.append(f"  no call: {k} x {reason}")
    verdicts = Counter(validity(r)[1] for r in records)
    lines.append(f"  oracle valid (it disagrees with `pass`): {verdicts.pop(None, 0)}/{len(records)} tasks"
                 + "".join(f"; {k} {why}" for why, k in verdicts.most_common()))
    valid = [r for r in records if validity(r)[0]]
    split = [file_split(r) for r in valid]
    known = [s for s in split if s["known"]]
    if known:  # version-3 records: each call knows the tests that made it
        two = sum(1 for s in known if len(s["files"]) >= 2)
        own = sum(1 for s in known if sum(1 for k in s["own"].values() if k) >= 2)
        lines.append(f"  test files (oracle-valid tasks whose calls know their tests: {len(known)}/{len(valid)}): "
                     f"{two} with calls from >= 2 test files, {own} with >= 2 files that each make a call "
                     "no other file makes (splittable into reward / held-out calls by file)")
    return lines


def main(argv: list[str] | None = None) -> None:
    """Record the calls of every (usable) exercise not recorded yet, then print a summary.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: if the task file does not exist.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=str(DATA / "exercises.jsonl"),
                   help="exercises (or tasks) to record (default data/exercises.jsonl)")
    p.add_argument("--calls-dir", default=str(CALLS), help="where the .pkl files go (default data/calls)")
    p.add_argument("--workers", type=int, default=4, help="tasks recorded at the same time (default 4)")
    p.add_argument("--limit", type=int, default=None, help="record at most this many tasks in this run")
    p.add_argument("--force", action="store_true", help="record again tasks that already have a file")
    p.add_argument("--summary-only", action="store_true", help="only summarize the existing records")
    args = p.parse_args(argv)
    path, folder = Path(args.tasks), Path(args.calls_dir)
    if not path.exists():
        sys.exit(f"error: {path.as_posix()} not found (run exercises.py first, from this folder)")
    rows = [r for r in read_jsonl(path) if usable(r)]
    tasks = sorted((task_of(r) for r in rows), key=lambda t: hashlib.sha256(t.task_id.encode("utf-8")).hexdigest())

    if not args.summary_only:
        todo = [t for t in tasks if args.force or (old := load_record(t.task_id, folder)) is None
                or old["format"] < FORMAT][:args.limit]
        print(f"{len(tasks)} usable tasks, {len(todo)} to record now, {args.workers} at a time", flush=True)
        t0, done, failed = time.monotonic(), 0, 0
        # Threads are enough: each job waits on its own subprocesses.
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(record, task, folder): task for task in todo}
            for future in as_completed(futures):
                try:
                    rec = future.result()
                except Exception as e:  # noqa: BLE001 - one broken task must not stop the others
                    failed += 1
                    print(f"[{done + failed:>4}/{len(todo)}] {futures[future].task_id}  ERROR {type(e).__name__}: {e}",
                          flush=True)
                    continue
                done += 1
                print(record_line(done + failed, len(todo), rec), flush=True)
        print(f"-> {done} records written to {folder.as_posix()}, {failed} failed (retried next run), "
              f"in {time.monotonic() - t0:.0f}s")
    records = [rec for t in tasks if (rec := load_record(t.task_id, folder)) is not None]
    print(f"\nsummary of {folder.as_posix()} for {path.as_posix()}:")
    for line in summary_lines(records):
        print(line)


if __name__ == "__main__":
    main()
