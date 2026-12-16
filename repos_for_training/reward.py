"""Q1: a reward that an answer cannot fake, computed on a copy of the repo.

score(task, body) puts `body` in the task's hole and returns (reward, info). The reward is 1.0
only if EVERY requested test (by default the task's covering tests T_f) has its setup, its call
and its teardown each reported "passed" in pytest's report log, and the report shows that the
session ended normally. Anything else gives 0.0: a parse error, a test that fails,
a test that never ran, a missing or cut-off report, a wall-clock timeout.

Three rules make the reward trustworthy:

1. NEVER the process exit code. The answer runs inside the pytest process, so
   `import os; os._exit(0)` ends pytest with exit code 0 before any test can fail. The exit
   code is kept in info["returncode"] for diagnosis only.
2. A COPY of the repo, never work/repos. Each call copies the checkout into its own temporary
   folder, so calls can run in parallel and an answer that writes or deletes files only damages
   its own copy.
3. The copy must be what the tests import. corpus.py build installs every repo in editable mode
   (`uv pip install -e .`): its environment points back to work/repos/<id>. For a src/ layout,
   the tests would import the ORIGINAL file and every answer, `pass` included, would score 1.
   The copy's import roots are put first on PYTHONPATH, and a small pytest plugin records the
   files the test process imported: if one of them is in the original checkout, the reward is
   0 and info["error"] says why.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training).

  from reward import score, score_many
  reward, info = score(task, body)                       # one answer
  results = score_many([(task, body, None), ...])        # many, in parallel

  python3 reward.py                  # self-check on real tasks: one per repo
  python3 reward.py --per-repo 2 --workers 8

WARNING: this runs the repos' tests with model-written code in them. Run it inside
WSL/Docker/a VM, never on a machine with secrets in reach. The copy protects work/repos from
mistakes, not from an answer that deliberately searches the disk (see docs/reward_explained.md).
"""

from __future__ import annotations

import argparse
import copy as copylib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import extract
from corpus import SECRET_VAR, read_jsonl
from extract import DATA, Task
from holes import decode_source, parse

DEFAULT_TIMEOUT = 600  # seconds for one whole pytest run (wall clock)
PER_TEST_TIMEOUT = 30  # pytest-timeout's limit per test, as in corpus.py build and B4
MAX_LISTED = 10        # how many failing test ids info["not_passed"] lists
OUTPUT_TAIL = 2000     # how many characters of pytest's output info["output"] keeps
# Not copied: git history (it holds the original code of the hole), and caches that only
# describe the original files.
COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache")
TMP_ROOT: Path | None = None  # where the temporary copies go; None = the system's temp folder

# The plugin that records which files the test process imported. Written next to each copy and
# loaded with `-p`; it must not import anything of ours (the test process only has the repo env).
GUARD_MODULE = "_reward_guard"
GUARD_SOURCE = '''"""Written by reward.py: records the files the test process imported."""
import json
import os
import sys


def pytest_sessionfinish(session, exitstatus):
    files = set()
    for module in list(sys.modules.values()):  # list(): a hook may import while we iterate
        try:
            name = getattr(module, "__file__", None)
        except Exception:  # some lazy modules raise on attribute access
            continue
        if isinstance(name, str):
            files.add(os.path.realpath(name))
    with open(os.environ["REWARD_GUARD_OUT"], "w", encoding="utf-8") as out:
        json.dump(sorted(files), out)
'''


# ---------------------------------------------------------------- cache


class RewardCache:
    """Results of earlier calls, by cache_key; safe to use from several threads.

    Values are deep-copied in and out, so a caller that edits a returned info dict cannot change
    what the cache returns next time.
    """

    def __init__(self) -> None:
        """Create an empty cache."""
        self._data: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[float, dict] | None:
        """Return the stored (reward, info) for key, or None.

        Args:
            key (str): a cache_key.

        Returns:
            tuple[float, dict] | None: a copy of the stored result, or None if there is none.
        """
        with self._lock:
            value = self._data.get(key)
        return copylib.deepcopy(value)

    def put(self, key: str, value: tuple[float, dict]) -> None:
        """Store (reward, info) under key.

        Args:
            key (str): a cache_key.
            value (tuple[float, dict]): the result to store.
        """
        with self._lock:
            self._data[key] = copylib.deepcopy(value)

    def clear(self) -> None:
        """Forget every stored result."""
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        """Number of stored results."""
        with self._lock:
            return len(self._data)


CACHE = RewardCache()  # the default cache, shared by every call in this process


def cache_key(task_id: str, body: str, tests: Sequence[str], timeout: float) -> str:
    """The cache key of one evaluation: sha256 of (task id, body, sorted tests, timeout).

    The parts are encoded as a JSON list, not glued together: "ab" + "c" and "a" + "bc" must not
    give the same key. The timeout is part of the key because a 0 earned by running out of time
    under a short limit says nothing about a longer one.

    Args:
        task_id (str): the task's id.
        body (str): the answer, after normalize_body.
        tests (Sequence[str]): the requested test ids (order and duplicates do not matter).
        timeout (float): the wall-clock limit of the run.

    Returns:
        str: 64 hexadecimal characters.
    """
    payload = json.dumps([task_id, body, sorted(set(tests)), timeout])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- building the candidate file


def normalize_body(body: str) -> str:
    """Make sure a non-empty answer ends with a line break.

    A hole is made of whole lines; without a final line break, the answer's last line and the
    first line after the hole would be glued into one line.

    Args:
        body (str): the answer.

    Returns:
        str: body, with "\\n" appended if it is non-empty and does not end with one.
    """
    return body if not body or body.endswith(("\n", "\r")) else body + "\n"


def candidate_source(task: Task, body: str) -> tuple[str, str]:
    """The task's file with `body` in the hole, and the file's encoding.

    Args:
        task (Task): the task.
        body (str): the answer (whole lines, indented like task.target).

    Returns:
        tuple[str, str]: (text, encoding).

    Raises:
        RuntimeError: if the checkout no longer has the task's target at the task's lines.
    """
    prefix, _, suffix = extract.load_parts(task)  # read-only; checks the checkout still matches
    encoding = decode_source(extract.task_file(task).read_bytes())[1]
    return prefix + body + suffix, encoding


def parse_error(text: str, encoding: str) -> str | None:
    """Why the candidate file cannot be used, or None if it parses and can be written.

    Args:
        text (str): the candidate file.
        encoding (str): the file's encoding.

    Returns:
        str | None: e.g. "SyntaxError: '(' was never closed (line 5)"; None if fine.
    """
    try:
        parse(text)
        text.encode(encoding)  # e.g. an emoji in a latin-1 file cannot be written back
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    except ValueError as e:  # null bytes (Python 3.11), UnicodeEncodeError
        return f"{type(e).__name__}: {e}"
    return None


# ---------------------------------------------------------------- the sandboxed run


def import_roots(copy: Path, file_path: str) -> list[Path]:
    """Folders of the copy to put first on sys.path, so the copy shadows the installed repo.

    The editable install makes the ORIGINAL checkout importable. Entries of PYTHONPATH come
    before it on sys.path, so listing the copy's roots there makes the tests import the copy.

    Args:
        copy (Path): the copied checkout.
        file_path (str): the task's file, relative to the checkout, with "/".

    Returns:
        list[Path]: without duplicates, in this order: the folder holding the task file's
        top-level package (e.g. copy/src for src/pkg/mod.py), copy/src if it exists, the copy.
    """
    roots = []
    folder, top = (copy / file_path).parent, None
    while folder != copy and (folder / "__init__.py").exists():  # climb out of the package
        top, folder = folder, folder.parent
    if top is not None:
        roots.append(top.parent)
    if (copy / "src").is_dir():  # src/ layouts, including namespace packages without __init__.py
        roots.append(copy / "src")
    roots.append(copy)
    return list(dict.fromkeys(roots))


def sandbox_env(path_entries: list[Path], extra: dict[str, str]) -> dict[str, str]:
    """The environment of the test process: ours, minus secrets, with PYTHONPATH set.

    Args:
        path_entries (list[Path]): folders to put first on sys.path, in order.
        extra (dict[str, str]): more variables to set.

    Returns:
        dict[str, str]: the environment.
    """
    env = {k: v for k, v in os.environ.items() if not SECRET_VAR.search(k.upper())}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Ours first; an existing PYTHONPATH stays, after them.
    env["PYTHONPATH"] = os.pathsep.join([*map(str, path_entries), *filter(None, [os.environ.get("PYTHONPATH")])])
    env.update(extra)
    return env


def pytest_command(python: Path, tests: Sequence[str], report: Path) -> list[str]:
    """The pytest command of one evaluation.

    Args:
        python (Path): the repo env's interpreter.
        tests (Sequence[str]): the test ids to run.
        report (Path): where pytest-reportlog writes its report (outside the copy).

    Returns:
        list[str]: the command, to run with cwd = the copy.
    """
    return [str(python.absolute()), "-m", "pytest",
            "-x",  # the first failure decides the reward (0), so stop there
            "-q", "-p", "no:cacheprovider",
            "-o", "addopts=",  # ignore the repo's configured flags, as in build and B4
            f"--timeout={PER_TEST_TIMEOUT}", "-p", GUARD_MODULE, f"--report-log={report}", *tests]


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill a process and, on Linux/macOS, every process it started.

    Args:
        proc (subprocess.Popen): a process started with start_new_session=True (POSIX).
    """
    if os.name != "nt":
        try:
            # The whole process group: an answer may start a child that outlives pytest.
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # nothing left to kill
    elif proc.poll() is None:
        proc.kill()  # Windows (only used by the tests): the main process only


def run_isolated(cmd: list[str], cwd: Path, env: dict[str, str], timeout: float,
                 output: Path) -> tuple[int | None, bool]:
    """Run a command with a wall-clock limit, its output in a file, and kill everything it left.

    Args:
        cmd (list[str]): the command.
        cwd (Path): its working directory.
        env (dict[str, str]): its environment.
        timeout (float): seconds before it is killed.
        output (Path): file receiving stdout and stderr.

    Returns:
        tuple[int | None, bool]: (exit code, None if killed; whether the time ran out).
    """
    with output.open("wb") as out:
        # Output to a file, not a pipe: a child process that keeps the pipe open would make
        # reading it wait forever, even after pytest itself was killed.
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            return None, True
        finally:
            kill_tree(proc)  # on success too: whatever the answer started must not keep running
            proc.wait()


@dataclass(frozen=True)
class Report:
    """What a pytest report log says.

    Attributes:
        passed (frozenset[str]): ids of the tests whose setup, call and teardown were each
            reported exactly once, each "passed".
        complete (bool): pytest's SessionFinish record is there, no test result comes after it,
            and no line is damaged: pytest ended normally instead of being killed or cut short
            (os._exit). Warnings may follow SessionFinish; test results may not.
    """
    passed: frozenset[str]
    complete: bool


def read_report(path: Path) -> Report | None:
    """Read a pytest-reportlog file.

    Args:
        path (Path): the report.

    Returns:
        Report | None: None if the file does not exist.

    Example:
        Three TestReport lines for "t.py::a" (setup, call, teardown, all "passed") followed by a
        SessionFinish line give Report(passed={"t.py::a"}, complete=True).
    """
    if not path.exists():
        return None
    phases: dict[str, list[tuple[str, str]]] = {}
    finished, damaged = False, False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            damaged = True  # e.g. a line cut in the middle when the process died
            continue
        if not isinstance(record, dict):
            damaged = True
            continue
        kind = record.get("$report_type")
        if kind == "SessionFinish":
            finished = True
        elif kind == "TestReport":
            if finished:
                damaged = True  # a test result after the end of the session: not from pytest
            # str(): a malformed record (None) must not make the sort below fail
            phases.setdefault(str(record.get("nodeid")), []).append((str(record.get("when")),
                                                                     str(record.get("outcome"))))
    everything_passed = [("call", "passed"), ("setup", "passed"), ("teardown", "passed")]
    # sorted(...) == the list above: each phase exactly once (a repeated phase is suspicious).
    passed = frozenset(nid for nid, seen in phases.items() if sorted(seen) == everything_passed)
    return Report(passed=passed, complete=finished and not damaged)


def read_loaded_files(path: Path) -> list[str] | None:
    """Read the list written by the guard plugin.

    Args:
        path (Path): the plugin's output file.

    Returns:
        list[str] | None: real paths of the imported files; None if pytest never got to write it.
    """
    try:
        files = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return [f for f in files if isinstance(f, str)] if isinstance(files, list) else None


def inside(file: str, folder: Path) -> bool:
    """Whether a real path is inside a folder (also given as a real path).

    Args:
        file (str): a real path, as the guard plugin writes them.
        folder (Path): a folder.

    Returns:
        bool: True if file is in folder or below it.
    """
    real = os.path.normcase(os.path.realpath(folder))
    return os.path.normcase(file).startswith(real + os.sep)


def remove_tree(path: Path) -> None:
    """Delete a temporary folder, even if the answer made parts of it read-only.

    Args:
        path (Path): the folder.
    """
    for root, dirs, _ in os.walk(path):  # top-down: a folder is opened before it is entered
        for name in dirs:
            try:
                os.chmod(os.path.join(root, name), 0o700)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def tail(path: Path, n: int = OUTPUT_TAIL) -> str:
    """The last n characters of a text file ("" if it does not exist).

    Args:
        path (Path): the file.
        n (int): how many characters.

    Returns:
        str: the end of the file, decoded leniently.
    """
    try:
        return path.read_bytes()[-4 * n:].decode("utf-8", errors="replace")[-n:]
    except OSError:
        return ""


def new_info(n_tests: int) -> dict:
    """The info dict of one evaluation, before anything is known.

    Args:
        n_tests (int): how many tests are requested.

    Returns:
        dict: every key score() reports (see score).
    """
    return {"parse_error": None, "timeout": False, "report": "missing", "n_tests": n_tests, "n_passed": 0,
            "not_passed": [], "returncode": None, "task_module_loaded": None, "error": None,
            "seconds": 0.0, "cached": False, "output": ""}


def evaluate(task: Task, body: str, tests: list[str], timeout: float) -> tuple[float, dict]:
    """Compute one reward, without the cache (see score).

    Args:
        task (Task): the task.
        body (str): the answer, normalized.
        tests (list[str]): the requested test ids, sorted, without duplicates.
        timeout (float): wall-clock seconds for the pytest run.

    Returns:
        tuple[float, dict]: (reward, info).

    Raises:
        RuntimeError: if the checkout no longer matches the task.
        FileNotFoundError: if the repo's environment is missing.
    """
    t0 = time.monotonic()
    info = new_info(len(tests))
    text, encoding = candidate_source(task, body)
    if (error := parse_error(text, encoding)) is not None:
        info["parse_error"] = error  # no need to run anything: the file is not valid Python
        info["seconds"] = round(time.monotonic() - t0, 3)
        return 0.0, info
    paths = extract.repo_paths(task.repo)
    if not paths.python.exists():
        raise FileNotFoundError(f"{paths.python} not found (corpus.py build creates the repo envs)")

    sandbox = Path(tempfile.mkdtemp(prefix="reward-", dir=TMP_ROOT))
    try:
        copy = sandbox / "repo"
        # symlinks=True: copy a link as a link, never the (possibly huge) tree it points to.
        shutil.copytree(paths.repo, copy, ignore=COPY_IGNORE, symlinks=True)
        (copy / task.file_path).write_bytes(text.encode(encoding))
        plugin_dir = sandbox / "plugin"
        plugin_dir.mkdir()
        (plugin_dir / f"{GUARD_MODULE}.py").write_text(GUARD_SOURCE, encoding="utf-8")
        report, loaded, output = sandbox / "report.jsonl", sandbox / "loaded.json", sandbox / "output.txt"
        env = sandbox_env([*import_roots(copy, task.file_path), plugin_dir], {"REWARD_GUARD_OUT": str(loaded)})
        info["returncode"], info["timeout"] = run_isolated(pytest_command(paths.python, tests, report),
                                                           copy, env, timeout, output)
        info["output"] = tail(output)
        result = read_report(report)
        files = read_loaded_files(loaded)
        task_file = os.path.normcase(os.path.realpath(copy / task.file_path))
        if files is not None:
            info["task_module_loaded"] = task_file in {os.path.normcase(f) for f in files}
            if leaked := [f for f in files if inside(f, paths.repo)]:
                info["error"] = (f"isolation: the tests imported {len(leaked)} file(s) of the original "
                                 f"checkout instead of the copy, e.g. {leaked[0]}")
    finally:
        remove_tree(sandbox)

    if result is not None:
        info["report"] = "complete" if result.complete else "incomplete"
        info["n_passed"] = sum(1 for t in tests if t in result.passed)
        info["not_passed"] = [t for t in tests if t not in result.passed][:MAX_LISTED]
    ok = (result is not None and result.complete and info["n_passed"] == len(tests)
          and not info["timeout"] and info["error"] is None)
    info["seconds"] = round(time.monotonic() - t0, 3)
    return (1.0 if ok else 0.0), info


# ---------------------------------------------------------------- public API


def score(task: Task, body: str, tests: Sequence[str] | None = None, timeout: float = DEFAULT_TIMEOUT,
          cache: RewardCache | None = CACHE) -> tuple[float, dict]:
    """The reward of one answer: 1.0 if every requested test fully passes with it, else 0.0.

    Args:
        task (Task): the task.
        body (str): the answer: whole lines, indented like task.target (a missing final line
            break is added).
        tests (Sequence[str] | None): the test ids that judge it; None = task.covering_tests.
        timeout (float): wall-clock seconds for the pytest run.
        cache (RewardCache | None): where to look up and store results; None = no cache.

    Returns:
        tuple[float, dict]: (reward, info). info has:
            parse_error (str | None): why the file is not valid Python (nothing was run);
            timeout (bool): the run was killed at `timeout`;
            report ("complete" | "incomplete" | "missing"): the state of pytest's report log;
            n_tests, n_passed (int): requested tests, and how many fully passed;
            not_passed (list[str]): up to MAX_LISTED requested tests that did not fully pass;
            returncode (int | None): pytest's exit code, for diagnosis only (NEVER the reward);
            task_module_loaded (bool | None): whether the tests imported the task's file (None:
                unknown, pytest did not end normally);
            error (str | None): an isolation problem (the original checkout was imported);
            seconds (float): time of the evaluation; cached (bool): served from the cache;
            output (str): the end of pytest's output.

    Raises:
        ValueError: if no test is requested (an empty list proves nothing).
        RuntimeError: if the checkout no longer matches the task.
        FileNotFoundError: if the repo's environment is missing.

    Example:
        >>> score(task, task.target)[0], score(task, task.indent + "pass\\n")[0]
        (1.0, 0.0)
    """
    requested = sorted(set(task.covering_tests if tests is None else tests))
    if not requested:
        raise ValueError(f"{task.task_id}: no test requested")
    body = normalize_body(body)
    key = cache_key(task.task_id, body, requested, timeout)
    if cache is not None and (hit := cache.get(key)) is not None:
        reward, info = hit
        info["cached"] = True
        return reward, info
    reward, info = evaluate(task, body, requested, timeout)
    if cache is not None and info["error"] is None:  # an isolation problem is ours: retry it next time
        cache.put(key, (reward, info))
    return reward, info


def score_many(jobs: Sequence[tuple[Task, str, Sequence[str] | None]], timeout: float = DEFAULT_TIMEOUT,
               workers: int = 4, cache: RewardCache | None = CACHE) -> list[tuple[float, dict]]:
    """Score many answers in parallel; the results come back in the order of jobs.

    Identical jobs (same cache key, e.g. two equal completions of a GRPO group) are run once.
    Threads are enough: each job waits on its own pytest process.

    Args:
        jobs (Sequence[tuple[Task, str, Sequence[str] | None]]): (task, body, tests) triples;
            tests None = the task's covering tests.
        timeout (float): wall-clock seconds for each pytest run.
        workers (int): how many pytest runs at the same time.
        cache (RewardCache | None): as in score.

    Returns:
        list[tuple[float, dict]]: one (reward, info) per job.
    """
    keys = [cache_key(task.task_id, normalize_body(body),
                      task.covering_tests if tests is None else tests, timeout) for task, body, tests in jobs]
    first = {}  # key -> index of the first job with that key
    for i, key in enumerate(keys):
        first.setdefault(key, i)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {key: pool.submit(score, *jobs[i], timeout=timeout, cache=cache) for key, i in first.items()}
        unique = {key: future.result() for key, future in futures.items()}
    results = []
    for i, key in enumerate(keys):
        reward, info = copylib.deepcopy(unique[key])
        if i != first[key]:
            info["cached"] = True  # a duplicate: served from its twin's run
        results.append((reward, info))
    return results


# ---------------------------------------------------------------- self-check on real tasks


def stub_body(task: Task) -> str:
    """The lazy answer `pass`, at the hole's indentation: must score 0 (B4 checked it fails)."""
    return task.indent + "pass\n"


def exit_body(task: Task) -> str:
    """The exit-code hack: end the test process with exit code 0. Must score 0."""
    return f"{task.indent}import os\n{task.indent}os._exit(0)\n"


def pick_tasks(tasks: list[Task], per_repo: int) -> list[Task]:
    """A fixed sample: the first per_repo tasks of each repo in sha256 order of their ids.

    Args:
        tasks (list[Task]): all tasks.
        per_repo (int): how many per repo.

    Returns:
        list[Task]: the sample, sorted by repo.
    """
    order = sorted(tasks, key=lambda t: hashlib.sha256(t.task_id.encode("utf-8")).hexdigest())
    taken: dict[str, list[Task]] = {}
    for task in order:
        if len(taken.setdefault(task.repo, [])) < per_repo:
            taken[task.repo].append(task)
    return [task for repo in sorted(taken) for task in taken[repo]]


@dataclass(frozen=True)
class CheckRow:
    """The self-check of one task: the three rewards and whether they are the expected 1, 0, 0."""
    task_id: str
    target: tuple[float, dict]
    stub: tuple[float, dict]
    exit_hack: tuple[float, dict]

    @property
    def ok(self) -> bool:
        """True if the target scores 1 and both wrong answers score 0."""
        return (self.target[0], self.stub[0], self.exit_hack[0]) == (1.0, 0.0, 0.0)


def self_check(tasks: list[Task], workers: int, timeout: float) -> list[CheckRow]:
    """Score target, `pass` and the exit-code hack for each task, in parallel (no cache).

    Args:
        tasks (list[Task]): the tasks.
        workers (int): parallel pytest runs.
        timeout (float): wall-clock seconds per run.

    Returns:
        list[CheckRow]: one row per task, in order.
    """
    jobs = [(t, body, None) for t in tasks for body in (t.target, stub_body(t), exit_body(t))]
    results = score_many(jobs, timeout=timeout, workers=workers, cache=None)
    return [CheckRow(t.task_id, *results[3 * i:3 * i + 3]) for i, t in enumerate(tasks)]


def why(result: tuple[float, dict]) -> str:
    """A short explanation of a reward, for the self-check's output."""
    reward, info = result
    if info["parse_error"]:
        return f"parse error: {info['parse_error']}"
    if info["error"]:
        return info["error"]
    if info["timeout"]:
        return "timeout"
    if reward == 1.0:
        return f"{info['n_passed']}/{info['n_tests']} passed"
    return (f"report {info['report']}, {info['n_passed']}/{info['n_tests']} passed, "
            f"exit code {info['returncode']}")


def main(argv: list[str] | None = None) -> None:
    """Self-check the reward on real tasks: target -> 1, `pass` -> 0, os._exit(0) -> 0.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: 1 if a task fails the check or a checkout was modified.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=str(DATA / "tasks.jsonl"))
    p.add_argument("--per-repo", type=int, default=1, help="tasks checked per repo (default 1)")
    p.add_argument("--workers", type=int, default=4, help="pytest runs at the same time (default 4)")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    args = p.parse_args(argv)

    tasks = pick_tasks([Task.from_dict(r) for r in read_jsonl(Path(args.tasks))], args.per_repo)
    if not tasks:
        sys.exit(f"error: no task in {args.tasks} (run extract.py run first, from this folder)")
    repos = sorted({t.repo for t in tasks})
    before = {r: extract.git_changes(extract.repo_paths(r).repo) for r in repos}
    print(f"{len(tasks)} tasks from {len(repos)} repos, {3 * len(tasks)} pytest runs, {args.workers} at a time",
          flush=True)
    t0 = time.monotonic()
    rows = self_check(tasks, args.workers, args.timeout)
    for i, row in enumerate(rows, 1):
        print(f"[{i:>3}/{len(rows)}] {'OK ' if row.ok else 'BAD'} {row.task_id}")
        for name, result in (("target", row.target), ("pass", row.stub), ("os._exit(0)", row.exit_hack)):
            print(f"        {name:<12} {result[0]:.0f}  {why(result)}")
    changed = [r for r in repos if extract.git_changes(extract.repo_paths(r).repo) != before[r]]
    n_ok = sum(row.ok for row in rows)
    print(f"{n_ok}/{len(rows)} tasks OK in {time.monotonic() - t0:.0f}s; "
          f"checkouts modified: {', '.join(changed) if changed else 'none'}")
    if n_ok != len(rows) or changed:
        sys.exit(1)


if __name__ == "__main__":
    main()
