"""Stage 2: turn the repos kept by corpus.py into "fill in the missing code" tasks.

Each subcommand works on ONE repo (--repo owner/name), so every step can be run and checked
on its own before the full pipeline exists:

  coverage  (B1) run the repo's tests with per-test line coverage -> work/cov/<id>.coverage,
            and print which of the stable tests (data/tests/<id>.json) were seen.
  holes     (B2) cut holes with one holes.py strategy in every non-test .py file, check them,
            filter them by length -> data/debug/<id>_holes.jsonl (kept ones and skip reasons).

  covering  (B3) for every hole kept by B2, T_f = the stable tests that execute at least one of
            its lines (from B1's coverage data) -> data/debug/<id>_covering.jsonl.

  verify    (B4) for covered holes, in a fixed pseudo-random order: T_f must pass on the real
            code and fail when the hole is replaced by `pass`; the file is always restored
            -> data/debug/<id>_verify.jsonl.

  run       (B5) the whole pipeline (B1-B4) on every repo not done yet -> data/tasks.jsonl (one
            Task per line) and data/extract_stats.jsonl (one funnel per repo). Resumable.
  check     rebuild one task's file from the task (target in the hole) and run its covering
            tests: they must pass; with the `pass` stub, they must fail.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training); every path
is relative to the CURRENT directory, never to this file's location:

  cd ~/repos_for_training && source .venv/bin/activate
  python3 /mnt/c/.../repos_for_training/extract.py coverage --repo he-yufeng/CoreCoder

WARNING: `coverage` runs the repo's tests, i.e. code downloaded from GitHub. Run it inside
WSL/Docker/a VM, never on a machine with secrets in reach (same rule as corpus.py build).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Shared with Stage 1 so that these rules live in one place: the RepoRecord format, the JSONL
# helpers, the 'owner/repo' -> 'owner__repo' id, which environment variables are secrets, and
# what a test file looks like.
import sandbox
from corpus import SECRET_VAR, TEST_PATH, RepoRecord, read_jsonl, repo_id
from holes import STRATEGIES, STUB, Hole, SourceInfo, check_invariants, decode_source, scan, split

DATA = Path("data")  # relative to the current directory, like corpus.py
WORK = Path("work")

# Suffixes pytest-cov appends to a test id in a coverage context, one per test phase.
CONTEXT_PHASES = ("|run", "|setup", "|teardown")


# ---------------------------------------------------------------- repo files and commands


@dataclass(frozen=True)
class RepoPaths:
    """Where everything about one repo lives, relative to the current directory.

    Attributes:
        rid (str): filesystem-safe id, e.g. "he-yufeng__CoreCoder".
        repo (Path): source at the pinned commit, work/repos/<id>.
        python (Path): the repo's own interpreter, work/envs/<id>/bin/python.
        tests (Path): stable passing test ids S, data/tests/<id>.json.
        coverage (Path): coverage data file written by B1, work/cov/<id>.coverage.
        coveragerc (Path): our coverage config for this repo, work/cov/<id>.coveragerc.
    """

    rid: str
    repo: Path
    python: Path
    tests: Path
    coverage: Path
    coveragerc: Path


def repo_paths(name: str) -> RepoPaths:
    """Compute the paths of one repo's files (nothing is read or created).

    Args:
        name (str): "owner/repo", as in data/repos.jsonl.

    Returns:
        RepoPaths: the paths, relative to the current directory.
    """
    rid = repo_id(name)
    env = WORK / "envs" / rid
    # Same layout as corpus.make_env: uv puts the interpreter in Scripts\ on Windows.
    python = env / "Scripts" / "python.exe" if os.name == "nt" else env / "bin" / "python"
    return RepoPaths(rid=rid, repo=WORK / "repos" / rid, python=python, tests=DATA / "tests" / f"{rid}.json",
                     coverage=WORK / "cov" / f"{rid}.coverage", coveragerc=WORK / "cov" / f"{rid}.coveragerc")


def load_record(name: str) -> RepoRecord:
    """Read one repo's RepoRecord from data/repos.jsonl.

    Args:
        name (str): "owner/repo".

    Returns:
        RepoRecord: the record corpus.py build wrote for it.

    Raises:
        LookupError: if the repo is not in data/repos.jsonl (not built, or rejected).
    """
    for row in read_jsonl(DATA / "repos.jsonl"):
        if row["name"] == name:
            return RepoRecord(**row)
    raise LookupError(f"{name} is not in {DATA / 'repos.jsonl'} (run corpus.py build first, from this folder)")


def load_stable_tests(paths: RepoPaths) -> frozenset[str]:
    """Read S, the ids of the tests that passed in every run of corpus.py build.

    Args:
        paths (RepoPaths): the repo's paths.

    Returns:
        frozenset[str]: pytest node ids, e.g. "tests/test_budget.py::test_x[0.0001]".
    """
    return frozenset(json.loads(paths.tests.read_text(encoding="utf-8")))


def run(cmd: list[str], cwd: Path | None = None, timeout: int = 600,
        extra_env: dict[str, str] | None = None,
        limits: sandbox.Limits = sandbox.NO_LIMITS) -> subprocess.CompletedProcess:
    """Run a command with secret-looking environment variables removed, and a time limit.

    Like corpus.run, plus extra_env (B1 needs COVERAGE_FILE) and resource limits. Through
    sandbox.run_captured: a launcher in its own session, the whole process group killed at the
    end (also at the time limit: subprocess.run only killed the command itself), and a decoding
    that never fails.

    Args:
        cmd (list[str]): the program and its arguments.
        cwd (Path | None): working directory; None = the current one.
        timeout (int): seconds before the command is killed.
        extra_env (dict[str, str] | None): variables to add to the (cleaned) environment.
        limits (sandbox.Limits): sandbox.LIMITS for runs of the repo's tests (third-party code,
            and B4's `pass` stub, which can make a test loop and eat the memory);
            sandbox.NO_LIMITS (the default) for git and uv.

    Returns:
        subprocess.CompletedProcess: with .returncode, .stdout and .stderr as text.

    Raises:
        subprocess.TimeoutExpired: if the command runs longer than timeout.
    """
    env = {k: v for k, v in os.environ.items() if not SECRET_VAR.search(k.upper())}
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # no __pycache__ written into the repo checkout
    env.update(extra_env or {})
    # UTF-8 with errors="replace": a test printing invalid UTF-8 must not crash the pipeline.
    return sandbox.run_captured(cmd, cwd, env, timeout, limits)


def git_changes(repo: Path) -> list[str]:
    """List the files a command left modified or created in a git checkout.

    Args:
        repo (Path): the checkout, e.g. work/repos/<id>.

    Returns:
        list[str]: `git status --porcelain` lines, e.g. " M pkg/mod.py"; [] if clean.
    """
    out = run(["git", "-C", str(repo), "status", "--porcelain"], timeout=60).stdout
    return [line for line in out.splitlines() if line.strip()]


# ---------------------------------------------------------------- B1: coverage


def coverage_version() -> str:
    """Return the version of coverage installed in the project env (the one running this).

    Returns:
        str: e.g. "7.18.0".

    Raises:
        RuntimeError: if coverage is not installed here.
    """
    try:
        import coverage  # imported here so the other subcommands work without it
    except ImportError as e:
        raise RuntimeError(f"coverage is not installed in this Python ({sys.executable}): activate the "
                           f"project venv (source .venv/bin/activate) or run .venv/bin/python") from e
    return coverage.__version__


def check_tools() -> None:
    """Stop at once, before touching any repo, if a tool the pipeline itself needs is missing.

    A missing tool is a problem with THIS environment, not with a repo: recorded per repo, it
    would mark every repo of the corpus as done with the same error (it happened: 126 repos run
    with the system Python, without coverage). The same lesson as corpus.py build and uv.

    Raises:
        RuntimeError: if coverage is not importable here, or git or uv is not on PATH.
    """
    coverage_version()
    missing = [tool for tool in ("git", "uv") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(f"not found on PATH: {', '.join(missing)}")


def install_coverage(paths: RepoPaths, version: str) -> None:
    """Install coverage==version and pytest-cov into the repo's env.

    The same coverage version as the project env, because the project env reads the data file
    the repo env writes, and the format can change between versions.

    Args:
        paths (RepoPaths): the repo's paths.
        version (str): coverage version to pin, e.g. "7.18.0".

    Raises:
        RuntimeError: if uv fails (the repo env is missing, or no compatible pytest-cov).
    """
    # uv venvs have no pip: install with `uv pip --python`, as corpus.py build does.
    r = run(["uv", "pip", "install", "--python", str(paths.python.absolute()), "--quiet",
             f"coverage=={version}", "pytest-cov"], timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"installing coverage into {paths.python} failed: {r.stderr[-500:]}")


def coverage_command(paths: RepoPaths) -> list[str]:
    """Build the pytest command that records which test executes which line.

    Args:
        paths (RepoPaths): the repo's paths.

    Returns:
        list[str]: the command, to run with cwd = paths.repo.
    """
    return [
        str(paths.python.absolute()), "-m", "pytest", "-q",
        "-p", "no:cacheprovider",  # no .pytest_cache written into the checkout
        "-o", "addopts=",  # ignore the repo's own pytest flags (as in corpus.py build)
        "--timeout=30",  # per-test limit (pytest-timeout, installed by corpus.py build)
        "--cov=.",  # measure every file under the repo folder
        "--cov-context=test",  # label each executed line with the test that ran it
        # Our own config, NOT the repo's: a repo config can enable plugins that are not
        # installed (e.g. covdefaults), or omit files, and then we would measure something else.
        f"--cov-config={paths.coveragerc.resolve()}",
        "--cov-report=",  # no terminal table: we read the data file instead
    ]


def run_coverage(paths: RepoPaths, timeout: int) -> tuple[int, float]:
    """Run the repo's whole test suite under coverage, writing paths.coverage.

    Args:
        paths (RepoPaths): the repo's paths.
        timeout (int): seconds before the run is killed.

    Returns:
        tuple[int, float]: pytest's exit code (0 = all passed, 1 = some failed: both are fine,
            only the stable tests S are used) and the wall time in seconds.

    Raises:
        RuntimeError: if the run times out or writes no coverage data.
    """
    paths.coverage.parent.mkdir(parents=True, exist_ok=True)
    paths.coverage.unlink(missing_ok=True)  # never read a stale file from an earlier run
    paths.coveragerc.write_text("[run]\n", encoding="utf-8")  # empty settings = coverage's defaults
    t0 = time.monotonic()
    try:
        r = run(coverage_command(paths), cwd=paths.repo, timeout=timeout,
                # Absolute, because the command runs inside the repo folder, not here.
                extra_env={"COVERAGE_FILE": str(paths.coverage.resolve())}, limits=sandbox.LIMITS)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"the test suite exceeded {timeout}s under coverage")
    seconds = time.monotonic() - t0
    if not paths.coverage.exists():
        raise RuntimeError(f"pytest exited with {r.returncode} and wrote no coverage data:\n"
                           f"{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.returncode, seconds


def strip_context(context: str) -> str | None:
    """Turn a pytest-cov context into a pytest test id.

    pytest-cov labels lines with "<test id>|run", "|setup" or "|teardown" (the test phase);
    lines executed outside any test (imports at collection time) have the empty context "".

    Args:
        context (str): one context from the coverage data.

    Returns:
        str | None: the test id, e.g. "tests/test_a.py::test_x[1|2]" (only the LAST "|phase"
            is removed, so a "|" inside parameters stays); None for the empty context.
    """
    if not context:
        return None
    for phase in CONTEXT_PHASES:
        if context.endswith(phase):
            return context[: -len(phase)]
    return context  # not a pytest-cov label: keep it whole rather than guess


@dataclass(frozen=True)
class CoverageMap:
    """Which stable tests execute which line, for one repo.

    Attributes:
        tests_by_line (dict[str, dict[int, frozenset[str]]]): file path relative to the repo
            (with "/") -> line number -> ids of the tests in S that executed that line. Lines
            no stable test executes are absent.
        n_files (int): measured files inside the repo.
        n_lines (int): executed lines in those files, by anything (tests or imports).
        contexts (frozenset[str]): every test id seen in the data, stable or not.
    """

    tests_by_line: dict[str, dict[int, frozenset[str]]]
    n_files: int
    n_lines: int
    contexts: frozenset[str]

    @property
    def n_lines_in_s(self) -> int:
        """Number of lines executed by at least one stable test."""
        return sum(len(lines) for lines in self.tests_by_line.values())


def load_coverage_map(coverage_file: Path, repo: Path, stable: frozenset[str]) -> CoverageMap:
    """Read a coverage data file into a CoverageMap.

    Args:
        coverage_file (Path): the data file written by run_coverage.
        repo (Path): the repo folder the tests ran in (measured paths are made relative to it).
        stable (frozenset[str]): S; only these tests are kept in tests_by_line.

    Returns:
        CoverageMap: see its attributes.

    Raises:
        RuntimeError: if coverage is not installed in this Python.
    """
    coverage_version()  # clear error message if coverage is missing
    import coverage

    data = coverage.CoverageData(basename=str(coverage_file))
    data.read()
    root = repo.resolve()
    tests_by_line: dict[str, dict[int, frozenset[str]]] = {}
    contexts: set[str] = set()
    n_files = n_lines = 0
    for measured in sorted(data.measured_files()):  # sorted: same order on every run
        try:
            rel = Path(measured).resolve().relative_to(root).as_posix()
        except ValueError:
            continue  # outside the repo (should not happen with --cov=.)
        by_line = data.contexts_by_lineno(measured)  # {line: [context, ...]}, executed lines only
        n_files += 1
        n_lines += len(by_line)
        file_map = {}
        for line, line_contexts in by_line.items():
            ids = {tid for tid in map(strip_context, line_contexts) if tid}
            contexts |= ids
            if ids & stable:
                file_map[line] = frozenset(ids & stable)
        if file_map:
            tests_by_line[rel] = file_map
    return CoverageMap(tests_by_line=tests_by_line, n_files=n_files, n_lines=n_lines,
                       contexts=frozenset(contexts))


def cmd_coverage(args: argparse.Namespace) -> None:
    """Subcommand `coverage` (B1): measure per-test coverage of one repo and print a summary.

    Args:
        args (argparse.Namespace): with .repo ("owner/repo") and .timeout (seconds).

    Raises:
        LookupError: if the repo is not in data/repos.jsonl.
        RuntimeError: if installing or running fails.
    """
    record = load_record(args.repo)
    paths = repo_paths(args.repo)
    stable = load_stable_tests(paths)
    version = coverage_version()
    print(f"{record.name} @ {record.commit_sha[:7]}: installing coverage=={version} and pytest-cov ...")
    install_coverage(paths, version)
    print(f"running {len(stable)} stable tests' suite under coverage (timeout {args.timeout}s) ...")
    exit_code, seconds = run_coverage(paths, args.timeout)
    cmap = load_coverage_map(paths.coverage, paths.repo, stable)
    seen_stable = cmap.contexts & stable
    print(f"pytest exit code {exit_code} in {seconds:.1f}s -> {paths.coverage}")
    print(f"  measured source files:   {cmap.n_files}")
    print(f"  covered lines:           {cmap.n_lines}  ({cmap.n_lines_in_s} executed by at least one stable test)")
    print(f"  distinct test contexts:  {len(cmap.contexts)}")
    print(f"  of which in S:           {len(seen_stable)} / {len(stable)} stable tests")
    if len(seen_stable) < len(stable):
        missing = sorted(stable - seen_stable)
        print(f"  warning: {len(missing)} stable tests left no coverage, e.g. {missing[:3]}")
    if changes := git_changes(paths.repo):
        print(f"  warning: the test run left {len(changes)} changes in {paths.repo}: {changes[:5]}")


# ---------------------------------------------------------------- B2: holes


@dataclass(frozen=True)
class Limits:
    """Length filter for holes (B2): targets outside these bounds are not turned into tasks.

    Attributes:
        min_lines (int): fewest lines in a hole (inclusive). Default 3.
        max_lines (int): most lines in a hole (inclusive). Default 40.
        max_chars (int): most characters in a target, indentation and line breaks included.
            Default 2000.
    """

    min_lines: int = 3
    max_lines: int = 40
    max_chars: int = 2000


@dataclass(frozen=True)
class FileHole:
    """A hole that passed every B2 filter: the unit the later steps (B3-B5) work on.

    Attributes:
        file (str): path of the source file relative to the repo, with "/".
        hole (Hole): where the gap is (holes.py).
        target (str): the text of the hole, i.e. what the model must write.
    """

    file: str
    hole: Hole
    target: str


@dataclass
class HolesResult:
    """Everything B2 found in one repo for one strategy.

    Attributes:
        kept (list[FileHole]): holes that passed the invariants and the length filter.
        records (list[dict]): one dict per line of data/debug/<id>_holes.jsonl: every file
            skipped, every function the strategy skipped, every hole (kept or not).
        skips (Counter): skip reason -> how many times it happened (B5's funnel statistics).
        n_py_files (int): .py files tracked by git in the repo.
        n_files (int): source files the strategy was run on (not test files, decodable, parsable).
        n_holes (int): holes the strategy proposed in them.
    """

    kept: list[FileHole] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    skips: Counter = field(default_factory=Counter)
    n_py_files: int = 0
    n_files: int = 0
    n_holes: int = 0


def list_python_files(repo: Path) -> list[str]:
    """List the .py files tracked by git in a checkout, sorted.

    Args:
        repo (Path): the checkout, e.g. work/repos/<id>.

    Returns:
        list[str]: paths relative to the repo, with "/", e.g. ["corecoder/agent.py", ...].

    Raises:
        RuntimeError: if git fails (not a git checkout).
    """
    # Tracked files only: exactly the pinned commit's sources, never build leftovers such as
    # the *.egg-info folder `pip install -e` creates. "*.py" matches at any depth in git.
    # -z: names separated by NUL and never quoted (git quotes unusual names otherwise).
    r = run(["git", "-C", str(repo), "ls-files", "-z", "--", "*.py"], timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"git ls-files failed in {repo}: {r.stderr[-300:]}")
    return sorted(name for name in r.stdout.split("\0") if name)


def file_skip_reason(repo: Path, rel: str) -> str | None:
    """Decide whether a .py file is excluded before even reading it.

    Args:
        repo (Path): the checkout.
        rel (str): the file's path relative to the repo, with "/".

    Returns:
        str | None: "file: setup.py", "file: conftest.py", "file: test file" or "file: symlink";
            None if the file is a source file to cut holes in.
    """
    name = rel.rsplit("/", 1)[-1]
    if name == "setup.py":
        return "file: setup.py"  # packaging script, not library code tests exercise
    if name == "conftest.py":
        return "file: conftest.py"  # pytest fixtures: part of the tests
    if TEST_PATH.search(rel):
        return "file: test file"  # tests/ or test/ folder, test_*.py, *_test.py (as in corpus.py)
    if (repo / rel).is_symlink():
        # A repo could link to a file outside itself (say ~/.ssh/id_rsa): reading it would copy
        # that file into data/debug/ and the tasks.
        return "file: symlink"
    return None


def length_skip(n_lines: int, n_chars: int, limits: Limits) -> str | None:
    """Apply the length filter to one hole.

    Args:
        n_lines (int): lines in the hole (end - start + 1).
        n_chars (int): characters in its target.
        limits (Limits): the bounds.

    Returns:
        str | None: "length: too short", "length: too long (lines)", "length: too long (chars)",
            or None if the hole fits.
    """
    if n_lines < limits.min_lines:
        return "length: too short"  # a 1-2 line gap is mostly guessable from its context
    if n_lines > limits.max_lines:
        return "length: too long (lines)"  # too much to write for a small model
    if n_chars > limits.max_chars:
        return "length: too long (chars)"  # long lines: the line count alone is not enough
    return None


def find_holes(paths: RepoPaths, strategy: str, limits: Limits) -> HolesResult:
    """Run one strategy on every source file of a repo and filter its holes (step B2).

    For each tracked .py file: skip test files, setup.py, conftest.py and symlinks; decode it
    exactly (decode_source) and parse it; run the strategy (holes.scan, which also returns the
    functions it skipped); check every hole with check_invariants; apply the length filter.

    Args:
        paths (RepoPaths): the repo's paths.
        strategy (str): a key of holes.STRATEGIES, e.g. "function_body".
        limits (Limits): the length filter.

    Returns:
        HolesResult: kept holes, debug records and counts. Files and holes are in sorted order.

    Raises:
        RuntimeError: if the repo is not a git checkout.
    """
    result = HolesResult()
    files = list_python_files(paths.repo)
    result.n_py_files = len(files)
    for rel in files:
        skip, detail, text = file_skip_reason(paths.repo, rel), None, ""
        if skip is None:
            try:
                text = decode_source((paths.repo / rel).read_bytes())[0]
            except (SyntaxError, UnicodeDecodeError) as e:  # broken coding cookie or bytes
                skip, detail = "file: undecodable", str(e)
        info = None
        if skip is None:
            info = SourceInfo(text)  # parsed once, shared by the strategy check of every hole
            if info.tree is None:  # e.g. syntax newer than this Python
                skip, detail = "file: not parsable", info.parse_error
        if skip is not None:
            result.records.append({"file": rel, "skip": skip, "detail": detail})
            result.skips[skip] += 1
            continue

        result.n_files += 1
        found, skipped_functions = scan(text, strategy)
        for s in skipped_functions:
            reason = f"strategy: {s.reason}"
            result.records.append({"file": rel, "qualname": s.qualname, "line": s.line, "skip": reason})
            result.skips[reason] += 1
        for hole in found:
            result.n_holes += 1
            target = split(text, hole)[1]
            n_lines, n_chars = hole.end - hole.start + 1, len(target)
            # Invariants first, on EVERY hole: a violation means a strategy bug, whatever the length.
            violations = check_invariants(text, hole, info)
            if violations:
                skip, detail = f"invariant: {violations[0].split(':')[0]}", "; ".join(violations)
            else:
                skip, detail = length_skip(n_lines, n_chars, limits), None
            result.records.append({"file": rel, **hole.to_dict(), "n_lines": n_lines, "n_chars": n_chars,
                                   "skip": skip, "detail": detail, "target": target})
            if skip is None:
                result.kept.append(FileHole(file=rel, hole=hole, target=target))
            else:
                result.skips[skip] += 1
    return result


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows to a JSONL file, replacing it (unlike corpus.append_jsonl, which appends).

    Args:
        path (Path): the output file; its folder is created if needed.
        rows (list[dict]): one JSON object per line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def cmd_holes(args: argparse.Namespace) -> None:
    """Subcommand `holes` (B2): cut and filter one strategy's holes in one repo, write the debug file.

    Args:
        args (argparse.Namespace): .repo, .strategy, .min_lines, .max_lines, .max_chars.

    Raises:
        LookupError: if the repo is not in data/repos.jsonl.
        RuntimeError: if the repo is not a git checkout.
    """
    record = load_record(args.repo)
    paths = repo_paths(args.repo)
    limits = Limits(min_lines=args.min_lines, max_lines=args.max_lines, max_chars=args.max_chars)
    result = find_holes(paths, args.strategy, limits)
    out = DATA / "debug" / f"{paths.rid}_holes.jsonl"
    write_jsonl(out, result.records)

    def total(prefix: str) -> int:
        return sum(n for reason, n in result.skips.items() if reason.startswith(prefix))

    print(f"{record.name} @ {record.commit_sha[:7]}, strategy {args.strategy}, "
          f"length {limits.min_lines}-{limits.max_lines} lines, <= {limits.max_chars} chars")
    print(f"  .py files tracked:     {result.n_py_files} -> {result.n_files} source files "
          f"({total('file:')} skipped)")
    print(f"  holes proposed:        {result.n_holes}  ({total('strategy:')} functions skipped by the strategy)")
    print(f"  invariant violations:  {total('invariant:')}")
    print(f"  length filter:         {total('length:')} removed -> {len(result.kept)} holes kept")
    for reason, n in sorted(result.skips.items()):  # sorted: same output on every run
        print(f"    {n:6}  {reason}")
    print(f"  -> {out}")
    if total("invariant:"):
        print("  WARNING: invariant violations mean a bug in the strategy; see 'detail' in the file above")


# ---------------------------------------------------------------- B3: covering

# Buckets of |T_f| for the histogram B3 prints: (label, smallest, largest).
T_F_BUCKETS = (("0", 0, 0), ("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-100", 21, 100),
               ("> 100", 101, 10**9))


@dataclass(frozen=True)
class CoveredHole:
    """A hole kept by B2 together with T_f, the stable tests that execute its lines.

    Attributes:
        fh (FileHole): the hole, its file and its target.
        tests (tuple[str, ...]): T_f, sorted so that it is the same on every run.
    """

    fh: FileHole
    tests: tuple[str, ...]


def covering_tests(cmap: CoverageMap, fh: FileHole) -> frozenset[str]:
    """Compute T_f: the stable tests that execute at least one line of a hole.

    Args:
        cmap (CoverageMap): B1's coverage map (already restricted to the stable tests S).
        fh (FileHole): the hole.

    Returns:
        frozenset[str]: the union of the tests recorded on lines start..end of the hole's file;
            empty if no stable test executes any of them.
    """
    by_line = cmap.tests_by_line.get(fh.file, {})  # {} if no stable test touches the file
    tests: set[str] = set()
    for line in range(fh.hole.start, fh.hole.end + 1):
        tests |= by_line.get(line, frozenset())
    return frozenset(tests)


def find_covered(cmap: CoverageMap, kept: list[FileHole]) -> tuple[list[CoveredHole], list[FileHole]]:
    """Split B2's holes into those some stable test executes and those none does (step B3).

    Args:
        cmap (CoverageMap): B1's coverage map.
        kept (list[FileHole]): the holes B2 kept.

    Returns:
        tuple[list[CoveredHole], list[FileHole]]: (covered holes with their T_f, uncovered
            holes), both in the order of `kept`.
    """
    covered, uncovered = [], []
    for fh in kept:
        tests = covering_tests(cmap, fh)
        if tests:
            covered.append(CoveredHole(fh=fh, tests=tuple(sorted(tests))))
        else:
            uncovered.append(fh)  # no test can tell a right answer from a wrong one
    return covered, uncovered


def min_median_max(values: list[int]) -> tuple[int, float, int] | None:
    """Summarise a list of counts.

    Args:
        values (list[int]): e.g. |T_f| of every hole.

    Returns:
        tuple[int, float, int] | None: (min, median, max); None for an empty list. The median
            is a float when the list has an even length (the mean of the two middle values).
    """
    if not values:
        return None
    return min(values), statistics.median(values), max(values)


def load_coverage_for(paths: RepoPaths, name: str) -> CoverageMap:
    """Load B1's coverage map for a repo, with a helpful error if B1 was not run.

    Args:
        paths (RepoPaths): the repo's paths.
        name (str): "owner/repo", for the error message.

    Returns:
        CoverageMap: restricted to the repo's stable tests S.

    Raises:
        RuntimeError: if work/cov/<id>.coverage does not exist.
    """
    if not paths.coverage.exists():
        raise RuntimeError(f"{paths.coverage} not found: run `extract.py coverage --repo {name}` first")
    return load_coverage_map(paths.coverage, paths.repo, load_stable_tests(paths))


def cmd_covering(args: argparse.Namespace) -> None:
    """Subcommand `covering` (B3): compute T_f for every hole B2 keeps and print its distribution.

    Args:
        args (argparse.Namespace): .repo, .strategy, .min_lines, .max_lines, .max_chars (as `holes`).

    Raises:
        LookupError: if the repo is not in data/repos.jsonl.
        RuntimeError: if B1's coverage file is missing or the repo is not a git checkout.
    """
    record = load_record(args.repo)
    paths = repo_paths(args.repo)
    cmap = load_coverage_for(paths, args.repo)
    limits = Limits(min_lines=args.min_lines, max_lines=args.max_lines, max_chars=args.max_chars)
    holes_result = find_holes(paths, args.strategy, limits)
    covered, uncovered = find_covered(cmap, holes_result.kept)

    rows = [{"file": c.fh.file, **c.fh.hole.to_dict(), "n_tests": len(c.tests), "tests": list(c.tests),
             "skip": None} for c in covered]
    rows += [{"file": fh.file, **fh.hole.to_dict(), "n_tests": 0, "tests": [],
              "skip": "coverage: no covering test"} for fh in uncovered]
    rows.sort(key=lambda r: (r["file"], r["start"], r["end"]))  # file order, as in the holes file
    out = DATA / "debug" / f"{paths.rid}_covering.jsonl"
    write_jsonl(out, rows)

    sizes = [r["n_tests"] for r in rows]
    print(f"{record.name} @ {record.commit_sha[:7]}, strategy {args.strategy}: "
          f"{len(holes_result.kept)} holes after B2")
    if stats := min_median_max(sizes):
        print(f"  |T_f| (stable tests covering a hole): min {stats[0]}, median {stats[1]}, max {stats[2]}")
    for label, low, high in T_F_BUCKETS:
        print(f"    |T_f| {label:>6}: {sum(low <= n <= high for n in sizes):5} holes")
    print(f"  holes with |T_f| = 0:  {len(uncovered)} (skipped: no stable test executes them)")
    print(f"  -> {len(covered)} covered holes")
    print(f"  -> {out}")


# ---------------------------------------------------------------- B4: verify


@dataclass(frozen=True)
class Verdict:
    """The outcome of verifying one covered hole (B4).

    Attributes:
        ch (CoveredHole): the hole and its T_f.
        task_id (str): "<id>:<file>:<qualname>@L<start>", the hole's future task id.
        orig_exit (int | None): pytest's exit code on the real code; None if not run (or timed out).
        stub_exit (int | None): pytest's exit code with the hole replaced by `pass`; None if not run.
        tests_runtime_s (float | None): wall time of the run on the real code, in seconds.
        seconds (float): wall time spent on this hole (both runs).
        reason (str | None): why it was rejected ("verify: ..."), or None if KEPT.
    """

    ch: CoveredHole
    task_id: str
    orig_exit: int | None
    stub_exit: int | None
    tests_runtime_s: float | None
    seconds: float
    reason: str | None

    @property
    def kept(self) -> bool:
        """True if the hole passed verification."""
        return self.reason is None


def task_id(rid: str, fh: FileHole) -> str:
    """Build a hole's task id: unique within the corpus and readable.

    Args:
        rid (str): the repo id, e.g. "he-yufeng__CoreCoder".
        fh (FileHole): the hole.

    Returns:
        str: e.g. "he-yufeng__CoreCoder:corecoder/agent.py:Agent.run@L42". The line makes it
            unique even when two functions share a qualname (a property getter and setter).
    """
    return f"{rid}:{fh.file}:{fh.hole.qualname}@L{fh.hole.start}"


def verify_order(rid: str, covered: list[CoveredHole]) -> list[CoveredHole]:
    """Order holes for verification: pseudo-random, but the same on every run and machine.

    Args:
        rid (str): the repo id.
        covered (list[CoveredHole]): the holes B3 kept.

    Returns:
        list[CoveredHole]: sorted by the sha256 of their task id. Unlike file order, this does not
            spend the --max-per-repo budget on the first few files; unlike random.shuffle, it is
            reproducible (and adding a hole elsewhere does not reorder the others).
    """
    return sorted(covered, key=lambda ch: hashlib.sha256(task_id(rid, ch.fh).encode("utf-8")).hexdigest())


def pytest_command(paths: RepoPaths, tests: tuple[str, ...]) -> list[str]:
    """Build the pytest command that runs a hole's covering tests.

    Args:
        paths (RepoPaths): the repo's paths.
        tests (tuple[str, ...]): the test ids to run (T_f).

    Returns:
        list[str]: the command, to run with cwd = paths.repo.
    """
    return [str(paths.python.absolute()), "-m", "pytest",
            "-x",  # stop at the first failure: one failing test is enough to reject the stub
            "-q", "-p", "no:cacheprovider", "-o", "addopts=", "--timeout=30", *tests]


def run_tests(paths: RepoPaths, tests: tuple[str, ...], timeout: int) -> tuple[int | None, float]:
    """Run a hole's covering tests once.

    Args:
        paths (RepoPaths): the repo's paths.
        tests (tuple[str, ...]): the test ids to run.
        timeout (int): seconds before the whole run is killed.

    Returns:
        tuple[int | None, float]: pytest's exit code (None if the run timed out) and the wall
            time in seconds.
    """
    t0 = time.monotonic()
    try:
        code = run(pytest_command(paths, tests), cwd=paths.repo, timeout=timeout, limits=sandbox.LIMITS).returncode
    except subprocess.TimeoutExpired:
        code = None
    return code, time.monotonic() - t0


def stub_source(text: str, hole: Hole) -> str:
    """Replace a hole by the lazy answer `<indent>pass`, the answer verify must see fail.

    Args:
        text (str): the file's text.
        hole (Hole): the hole.

    Returns:
        str: prefix + hole.indent + "pass\\n" + suffix.
    """
    prefix, _, suffix = split(text, hole)
    return prefix + hole.indent + STUB + suffix


def run_tests_with_text(paths: RepoPaths, rel: str, text: str, encoding: str, tests: tuple[str, ...],
                        timeout: int) -> tuple[int | None, float]:
    """Temporarily replace one repo file with `text`, run tests, and ALWAYS restore the file.

    The one place that writes into a repo checkout: verify (the `pass` stub), check and
    evaluate_answer (a task rebuilt with some answer) all go through it.

    Args:
        paths (RepoPaths): the repo's paths.
        rel (str): the file's path relative to the repo.
        text (str): the content to run the tests against.
        encoding (str): the file's encoding (from decode_source), used to write `text`.
        tests (tuple[str, ...]): the test ids to run.
        timeout (int): seconds before the run is killed.

    Returns:
        tuple[int | None, float]: pytest's exit code (None on timeout) and the wall time.

    Raises:
        RuntimeError: if the file could not be restored to its original bytes (never expected).
    """
    path = paths.repo / rel
    original = path.read_bytes()
    try:
        # Bytes, not text mode: encoding with the file's own encoding keeps its cookie/BOM, and
        # the original bytes come back exactly (the spec's "read/write with newline=''", made strict).
        path.write_bytes(text.encode(encoding))
        result = run_tests(paths, tests, timeout)
    finally:
        path.write_bytes(original)  # ALWAYS, even on Ctrl+C or an exception
    # Checked after the finally (raising inside it would hide the exception that got us there).
    if path.read_bytes() != original:
        raise RuntimeError(f"{path} could not be restored to its original content")
    return result


def verify_hole(paths: RepoPaths, rid: str, ch: CoveredHole, timeout: int) -> Verdict:
    """Verify one covered hole: T_f passes on the real code and fails on the `pass` stub.

    The stub is written into the repo checkout for the second run, and the original bytes are
    ALWAYS written back (finally), then checked.

    Args:
        paths (RepoPaths): the repo's paths.
        rid (str): the repo id (for the task id).
        ch (CoveredHole): the hole and its T_f.
        timeout (int): seconds per pytest run.

    Returns:
        Verdict: KEPT (reason None) or the rejection reason.

    Raises:
        RuntimeError: if the file could not be restored to its original bytes (never expected).
    """
    tid, t0 = task_id(rid, ch.fh), time.monotonic()

    def verdict(reason: str | None, orig: int | None = None, stub: int | None = None,
                runtime: float | None = None) -> Verdict:
        return Verdict(ch=ch, task_id=tid, orig_exit=orig, stub_exit=stub, tests_runtime_s=runtime,
                       seconds=time.monotonic() - t0, reason=reason)

    text, encoding = decode_source((paths.repo / ch.fh.file).read_bytes())
    if split(text, ch.fh.hole)[1] != ch.fh.target:
        return verdict("verify: file changed since B2")  # stale input: refuse to guess

    # a) The real code must pass every covering test, or the tests can't judge anything.
    orig, runtime = run_tests(paths, ch.tests, timeout)
    if orig is None:
        return verdict("verify: original timeout", runtime=runtime)
    if orig in (4, 5):  # 4: "not found" (usage error), 5: no tests collected
        return verdict("verify: invalid test ids", orig, runtime=runtime)
    if orig != 0:
        return verdict("verify: original fails", orig, runtime=runtime)

    # b) The lazy answer must make at least one covering test fail.
    stub, _ = run_tests_with_text(paths, ch.fh.file, stub_source(text, ch.fh.hole), encoding, ch.tests, timeout)
    if stub is None:
        return verdict("verify: stub timeout", orig, runtime=runtime)  # undecided: reject
    if stub == 0:
        return verdict("verify: tests don't check the result", orig, stub, runtime)
    if stub in (4, 5):
        return verdict("verify: invalid test ids", orig, stub, runtime)
    if stub not in (1, 2):  # 1: a test failed; 2: interrupted, e.g. the stub broke an import
        return verdict(f"verify: stub run error (exit {stub})", orig, stub, runtime)
    return verdict(None, orig, stub, runtime)


def verify_repo(paths: RepoPaths, rid: str, covered: list[CoveredHole], *, limit: int | None,
                max_per_repo: int, max_covering: int | None, timeout: int,
                report: Callable[[Verdict], None] = lambda v: None) -> list[Verdict]:
    """Verify a repo's covered holes in verify_order until enough are kept (step B4).

    Args:
        paths (RepoPaths): the repo's paths.
        rid (str): the repo id.
        covered (list[CoveredHole]): the holes B3 kept.
        limit (int | None): most holes to run tests for; None = no limit.
        max_per_repo (int): stop once this many holes are kept.
        max_covering (int | None): reject without running any hole with more covering tests than
            this (they are the slowest to verify); None = no cap.
        timeout (int): seconds per pytest run.
        report (Callable[[Verdict], None]): called with each verdict as soon as it is known
            (cmd_verify prints it), so progress shows during a long run.

    Returns:
        list[Verdict]: one per hole examined, in verification order.

    Raises:
        RuntimeError: if the checkout is not clean before starting, or not clean at the end
            (tests or an interrupted run left changes: fail loudly rather than build tasks on
            modified sources).
    """
    if changes := git_changes(paths.repo):
        raise RuntimeError(f"{paths.repo} is not clean before verify: {changes[:5]}. Restore it with "
                           f"`git -C {paths.repo} checkout -- . && git -C {paths.repo} clean -fd`")
    verdicts: list[Verdict] = []
    n_kept = n_run = 0
    for ch in verify_order(rid, covered):
        if n_kept >= max_per_repo or (limit is not None and n_run >= limit):
            break
        if max_covering is not None and len(ch.tests) > max_covering:
            v = Verdict(ch=ch, task_id=task_id(rid, ch.fh), orig_exit=None, stub_exit=None,
                        tests_runtime_s=None, seconds=0.0, reason="verify: too many covering tests")
        else:
            v = verify_hole(paths, rid, ch, timeout)
            n_run += 1
        n_kept += v.kept
        verdicts.append(v)
        report(v)
    if changes := git_changes(paths.repo):
        raise RuntimeError(f"{paths.repo} is NOT clean after verify: {changes[:5]}. The tests (or an "
                           f"interrupted run) modified the checkout; do not build tasks from it.")
    return verdicts


def verdict_line(v: Verdict) -> str:
    """Format one verdict as the line cmd_verify prints.

    Args:
        v (Verdict): the verdict.

    Returns:
        str: e.g. "mean                      |T_f|=   2  orig=0  stub=1     1.9s  KEPT".
    """
    def show(code: int | None) -> str:
        return "-" if code is None else str(code)

    status = "KEPT" if v.kept else f"REJECT ({v.reason.removeprefix('verify: ')})"
    return (f"{v.ch.fh.hole.qualname[:40]:40}  |T_f|={len(v.ch.tests):4}  orig={show(v.orig_exit)}  "
            f"stub={show(v.stub_exit)}  {v.seconds:6.1f}s  {status}")


def cmd_verify(args: argparse.Namespace) -> None:
    """Subcommand `verify` (B4): verify one repo's covered holes and print one line per hole.

    Args:
        args (argparse.Namespace): the `holes` options plus .limit, .max_per_repo,
            .max_covering and .timeout.

    Raises:
        LookupError: if the repo is not in data/repos.jsonl.
        RuntimeError: if B1 was not run, or the checkout is not clean before or after.
    """
    record = load_record(args.repo)
    paths = repo_paths(args.repo)
    cmap = load_coverage_for(paths, args.repo)
    limits = Limits(min_lines=args.min_lines, max_lines=args.max_lines, max_chars=args.max_chars)
    covered, _ = find_covered(cmap, find_holes(paths, args.strategy, limits).kept)
    print(f"{record.name} @ {record.commit_sha[:7]}, strategy {args.strategy}: {len(covered)} covered holes; "
          f"verifying up to {args.limit or 'all'} (stop at {args.max_per_repo} kept"
          f"{f', max {args.max_covering} covering tests' if args.max_covering else ''})")
    verdicts = verify_repo(paths, paths.rid, covered, limit=args.limit, max_per_repo=args.max_per_repo,
                           max_covering=args.max_covering, timeout=args.timeout,
                           report=lambda v: print("  " + verdict_line(v), flush=True))

    rows = [{"task_id": v.task_id, "file": v.ch.fh.file, **v.ch.fh.hole.to_dict(), "n_tests": len(v.ch.tests),
             "orig_exit": v.orig_exit, "stub_exit": v.stub_exit, "tests_runtime_s": v.tests_runtime_s,
             "seconds": round(v.seconds, 2), "kept": v.kept, "reason": v.reason} for v in verdicts]
    out = DATA / "debug" / f"{paths.rid}_verify.jsonl"
    write_jsonl(out, rows)
    reasons = Counter(v.reason for v in verdicts if not v.kept)
    print(f"  {sum(v.kept for v in verdicts)} kept / {len(verdicts)} examined "
          f"in {sum(v.seconds for v in verdicts):.0f}s")
    for reason, n in sorted(reasons.items()):
        print(f"    {n:4}  {reason}")
    print(f"  checkout clean after verify: yes ({paths.repo})")
    print(f"  -> {out}")


# ---------------------------------------------------------------- B5: run, check


@dataclass(frozen=True)
class Task:
    """One "fill in the missing code" task: one line of data/tasks.jsonl.

    Attributes:
        task_id (str): "<id>:<file>:<qualname>@L<start>", unique.
        repo (str): "owner/repo".
        split (str): "train" or "test", copied from the repo (a repo is never in both).
        strategy (str): the holes.py strategy that made the hole, e.g. "function_body".
        file_path (str): the file relative to the repo, with "/".
        qualname (str): the enclosing definition, e.g. "Agent.run".
        body_start (int): first line of the hole, 1-based.
        body_end (int): last line of the hole, 1-based, inclusive.
        indent (str): leading whitespace of the hole's first line.
        target (str): the hidden code, exactly as in the file (line endings included).
        covering_tests (list[str]): T_f, the stable tests that judge an answer, sorted.
        tests_runtime_s (float): wall time of covering_tests on the real code (B4).
        n_target_lines (int): body_end - body_start + 1.
    """

    task_id: str
    repo: str
    split: str
    strategy: str
    file_path: str
    qualname: str
    body_start: int
    body_end: int
    indent: str
    target: str
    covering_tests: list[str]
    tests_runtime_s: float
    n_target_lines: int

    def to_dict(self) -> dict:
        """Return the task as a plain dict, ready for json.dumps."""
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict) -> Task:
        """Rebuild a Task from a line of data/tasks.jsonl.

        Args:
            row (dict): a parsed JSON line.

        Returns:
            Task: the task.
        """
        return cls(**row)


def make_task(record: RepoRecord, strategy: str, v: Verdict) -> Task:
    """Turn a KEPT verdict into a Task.

    Args:
        record (RepoRecord): the repo's record (for its name and split).
        strategy (str): the strategy that made the hole.
        v (Verdict): a kept verdict (v.kept is True).

    Returns:
        Task: the task.
    """
    fh = v.ch.fh
    return Task(task_id=v.task_id, repo=record.name, split=record.split, strategy=strategy,
                file_path=fh.file, qualname=fh.hole.qualname, body_start=fh.hole.start, body_end=fh.hole.end,
                indent=fh.hole.indent, target=fh.target, covering_tests=list(v.ch.tests),
                tests_runtime_s=round(v.tests_runtime_s, 3), n_target_lines=fh.hole.end - fh.hole.start + 1)


def task_file(task: Task) -> Path:
    """Return the path of a task's source file in the repo checkout (relative to the current folder).

    Args:
        task (Task): the task.

    Returns:
        Path: work/repos/<id>/<file_path>.
    """
    return repo_paths(task.repo).repo / task.file_path


def load_parts(task: Task) -> tuple[str, str, str]:
    """Rebuild a task's (prefix, target, suffix) from the repo file at the pinned commit.

    The prompt is prefix + suffix; the expected answer is target. tasks.jsonl stores only the
    target and the location, so the file text is never duplicated per task.

    Args:
        task (Task): the task.

    Returns:
        tuple[str, str, str]: (prefix, target, suffix), with prefix + target + suffix == the file.

    Raises:
        RuntimeError: if the file no longer has the task's target at the task's lines (the
            checkout is not at the commit the task was made from).
    """
    text = decode_source(task_file(task).read_bytes())[0]
    hole = Hole(task.body_start, task.body_end, task.indent, task.strategy, task.qualname)
    prefix, target, suffix = split(text, hole)
    if target != task.target:
        raise RuntimeError(f"{task.task_id}: the file does not match the task (checkout moved?)")
    return prefix, target, suffix


def evaluate_answer(task: Task, answer: str, timeout: int = 600) -> tuple[int | None, float]:
    """Put an answer in a task's hole, run the task's covering tests, restore the file.

    Exit code 0 means every covering test passes with this answer. That is trustworthy for the
    two answers `check` runs (the original code and `pass`), NOT for a model's answer: an answer
    runs inside pytest, so `import os; os._exit(0)` ends it with exit code 0. The RL reward is
    reward.score, which reads per-test results on a copy of the repo.

    Args:
        task (Task): the task.
        answer (str): the code to put in the hole (whole lines, with their indentation and a final
            line break, like task.target).
        timeout (int): seconds before the test run is killed.

    Returns:
        tuple[int | None, float]: pytest's exit code (None on timeout) and the wall time.

    Raises:
        RuntimeError: if the file does not match the task, or could not be restored.
    """
    prefix, _, suffix = load_parts(task)
    encoding = decode_source(task_file(task).read_bytes())[1]
    return run_tests_with_text(repo_paths(task.repo), task.file_path, prefix + answer + suffix, encoding,
                               tuple(task.covering_tests), timeout)


@dataclass(frozen=True)
class RunOptions:
    """Settings of the `run` subcommand (B5), shared by every repo.

    Attributes:
        strategy (str): holes.py strategy.
        limits (Limits): B2 length filter.
        max_per_repo (int): B4: stop once this many holes are kept.
        max_covering (int | None): B4: reject holes with more covering tests (None = no cap).
        limit (int | None): B4: most holes to run tests for per repo (None = no limit).
        timeout (int): seconds per pytest run in B4.
        suite_timeout (int): seconds for the whole suite under coverage in B1.
        reuse_coverage (bool): skip B1 when work/cov/<id>.coverage already exists.
    """

    strategy: str = "function_body"
    limits: Limits = Limits()
    max_per_repo: int = 50
    max_covering: int | None = None
    limit: int | None = None
    timeout: int = 600
    suite_timeout: int = 900
    reuse_coverage: bool = False


def run_repo(record: RepoRecord, opts: RunOptions,
             report: Callable[[Verdict], None] = lambda v: None) -> tuple[list[Task], dict]:
    """Run B1-B4 on one repo and return its tasks and its funnel statistics.

    Args:
        record (RepoRecord): the repo.
        opts (RunOptions): the settings.
        report (Callable[[Verdict], None]): called with each B4 verdict as it is known.

    Returns:
        tuple[list[Task], dict]: the kept tasks, and the repo's line of data/extract_stats.jsonl:
            the funnel n_py_files >= n_files (source files), n_holes (proposed) >= n_length_ok
            (passed B2) >= n_covered (|T_f| > 0) >= n_verified (examined by B4) >= n_kept
            (tasks), plus every rejection reason counted, and the time taken.

    Raises:
        RuntimeError, LookupError, subprocess.TimeoutExpired: when a step fails (run_all records
            it as the repo's error).
    """
    t0 = time.monotonic()
    paths = repo_paths(record.name)
    stable = load_stable_tests(paths)
    if not (opts.reuse_coverage and paths.coverage.exists()):  # B1
        install_coverage(paths, coverage_version())
        run_coverage(paths, opts.suite_timeout)
    cmap = load_coverage_map(paths.coverage, paths.repo, stable)
    holes_result = find_holes(paths, opts.strategy, opts.limits)  # B2
    covered, uncovered = find_covered(cmap, holes_result.kept)  # B3
    verdicts = verify_repo(paths, paths.rid, covered, limit=opts.limit, max_per_repo=opts.max_per_repo,  # B4
                           max_covering=opts.max_covering, timeout=opts.timeout, report=report)
    tasks = [make_task(record, opts.strategy, v) for v in verdicts if v.kept]

    rejections = Counter(holes_result.skips)
    if uncovered:
        rejections["coverage: no covering test"] += len(uncovered)
    rejections.update(v.reason for v in verdicts if not v.kept)
    stats = {"repo": record.name, "commit_sha": record.commit_sha, "split": record.split,
             "strategy": opts.strategy, "n_py_files": holes_result.n_py_files, "n_files": holes_result.n_files,
             "n_holes": holes_result.n_holes, "n_length_ok": len(holes_result.kept), "n_covered": len(covered),
             "n_verified": len(verdicts), "n_kept": len(tasks), "rejections": dict(sorted(rejections.items())),
             "seconds": round(time.monotonic() - t0, 1), "error": None}
    return tasks, stats


def append_jsonl_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to a JSONL file (UTF-8, "\\n" line endings), creating it if needed.

    Args:
        path (Path): the file.
        rows (list[dict]): one JSON object per line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def cmd_run(args: argparse.Namespace) -> None:
    """Subcommand `run` (B5): the whole pipeline on every repo (or one) not done yet. Resumable.

    A (repo, strategy) pair is done once it has a line in data/extract_stats.jsonl. Tasks are
    appended to data/tasks.jsonl BEFORE that line, so an interrupted run can leave tasks of an
    unfinished repo; they are dropped at the next start, and the repo is redone.

    Args:
        args (argparse.Namespace): .repo (None = every repo), the hole options, .max_per_repo,
            .max_covering, .limit, .timeout, .suite_timeout, .reuse_coverage.

    Raises:
        LookupError: if --repo names a repo not in data/repos.jsonl.
        RuntimeError: if a tool is missing (check_tools); nothing is written then.
    """
    check_tools()  # before anything is read or written: an environment problem is not a repo's
    tasks_path, stats_path = DATA / "tasks.jsonl", DATA / "extract_stats.jsonl"
    done = {(row["repo"], row["strategy"]) for row in read_jsonl(stats_path)}
    existing = read_jsonl(tasks_path)
    finished = [row for row in existing if (row["repo"], row["strategy"]) in done]
    if len(finished) != len(existing):
        write_jsonl(tasks_path, finished)
        print(f"dropped {len(existing) - len(finished)} tasks left by an interrupted run")

    records = [RepoRecord(**row) for row in read_jsonl(DATA / "repos.jsonl")]
    if args.repo:
        records = [load_record(args.repo)]
    todo = [r for r in records if (r.name, args.strategy) not in done]
    opts = RunOptions(strategy=args.strategy,
                      limits=Limits(min_lines=args.min_lines, max_lines=args.max_lines, max_chars=args.max_chars),
                      max_per_repo=args.max_per_repo, max_covering=args.max_covering, limit=args.limit,
                      timeout=args.timeout, suite_timeout=args.suite_timeout, reuse_coverage=args.reuse_coverage)
    print(f"strategy {args.strategy}: {len(records) - len(todo)} repos already done, {len(todo)} to do")

    for i, record in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {record.name} ({record.split})", flush=True)
        try:
            tasks, stats = run_repo(record, opts, report=lambda v: print("    " + verdict_line(v), flush=True))
        except Exception as e:  # one broken repo must not stop the corpus; KeyboardInterrupt still does
            tasks = []
            stats = {"repo": record.name, "commit_sha": record.commit_sha, "split": record.split,
                     "strategy": args.strategy, "n_kept": 0, "error": f"{type(e).__name__}: {e}"[:500]}
        append_jsonl_rows(tasks_path, [t.to_dict() for t in tasks])  # tasks first, then the "done" line
        append_jsonl_rows(stats_path, [stats])
        if stats["error"]:
            print(f"    ERROR: {stats['error']}")
        else:
            print(f"    {stats['n_files']} files, {stats['n_holes']} holes, {stats['n_length_ok']} length ok, "
                  f"{stats['n_covered']} covered, {stats['n_verified']} verified, {stats['n_kept']} kept "
                  f"in {stats['seconds']:.0f}s")

    all_tasks = read_jsonl(tasks_path)
    by_split = Counter(row["split"] for row in all_tasks)
    print(f"-> {tasks_path}: {len(all_tasks)} tasks ({by_split['train']} train, {by_split['test']} test)")
    print(f"-> {stats_path}")


def cmd_check(args: argparse.Namespace) -> None:
    """Subcommand `check`: prove one task is consistent end to end.

    Rebuilds the task's file as prefix + task.target + suffix (load_parts) and runs its covering
    tests: they must pass. Then with the `pass` stub in the hole: they must fail. Prints the task.

    Args:
        args (argparse.Namespace): .task_id (None = the first task of data/tasks.jsonl), .timeout.

    Raises:
        LookupError: if there are no tasks, or none with that id.
        RuntimeError: if the check fails or the checkout is not clean afterwards.
    """
    rows = read_jsonl(DATA / "tasks.jsonl")
    if not rows:
        raise LookupError(f"no tasks in {DATA / 'tasks.jsonl'}: run `extract.py run` first")
    matches = [r for r in rows if args.task_id in (None, r["task_id"])]
    if not matches:
        raise LookupError(f"no task {args.task_id!r} in {DATA / 'tasks.jsonl'}")
    task = Task.from_dict(matches[0])
    prefix, target, suffix = load_parts(task)

    def tail(text: str, n: int) -> list[str]:
        return text.splitlines()[-n:]

    print(f"task {task.task_id} ({task.split}, {task.strategy}): lines {task.body_start}-{task.body_end} "
          f"of {task.file_path}, {len(task.covering_tests)} covering tests")
    print("  ...prompt before the hole:")
    for line in tail(prefix, 3):
        print(f"    | {line}")
    print("  target (hidden from the model):")
    for line in target.splitlines():
        print(f"    > {line}")
    print("  ...prompt after the hole:")
    for line in suffix.splitlines()[:3]:
        print(f"    | {line}")

    with_target, s1 = evaluate_answer(task, task.target, args.timeout)
    with_stub, s2 = evaluate_answer(task, task.indent + STUB, args.timeout)
    print(f"  rebuilt with the stored target: exit {with_target} in {s1:.1f}s  (must be 0)")
    print(f"  rebuilt with the `pass` stub:   exit {with_stub} in {s2:.1f}s  (must be 1 or 2)")
    if changes := git_changes(repo_paths(task.repo).repo):
        raise RuntimeError(f"the checkout is not clean after the check: {changes[:5]}")
    if with_target != 0 or with_stub not in (1, 2):
        raise RuntimeError("check FAILED: this task is not consistent")
    print("  check OK: the task rebuilds its file, its tests pass with the target and fail without it")


# ---------------------------------------------------------------- CLI


def main() -> None:
    """Parse the command line and run one subcommand; errors end with a message, not a traceback."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coverage", help="B1: per-test coverage of one repo -> work/cov/<id>.coverage")
    c.add_argument("--repo", required=True, help="owner/repo, as in data/repos.jsonl")
    c.add_argument("--timeout", type=int, default=900, help="seconds for the whole test suite")
    c.set_defaults(func=cmd_coverage)

    def add_hole_args(parser: argparse.ArgumentParser, repo_required: bool = True) -> None:
        """The options every step that cuts holes shares (B2 onwards)."""
        defaults = Limits()
        parser.add_argument("--repo", required=repo_required, default=None,
                            help="owner/repo, as in data/repos.jsonl")
        parser.add_argument("--strategy", default="function_body", choices=sorted(STRATEGIES))
        parser.add_argument("--min-lines", type=int, default=defaults.min_lines)
        parser.add_argument("--max-lines", type=int, default=defaults.max_lines)
        parser.add_argument("--max-chars", type=int, default=defaults.max_chars)

    def add_verify_args(parser: argparse.ArgumentParser) -> None:
        """The B4 options, shared by verify and run."""
        parser.add_argument("--limit", type=int, default=None, help="most holes to run tests for (default: no limit)")
        parser.add_argument("--max-per-repo", type=int, default=50, help="stop once this many holes are kept")
        parser.add_argument("--max-covering", type=int, default=None,
                            help="reject holes with more covering tests than this, without running them "
                                 "(default: no cap)")
        parser.add_argument("--timeout", type=int, default=600, help="seconds per pytest run")

    h = sub.add_parser("holes", help="B2: cut and filter holes in one repo -> data/debug/<id>_holes.jsonl")
    add_hole_args(h)
    h.set_defaults(func=cmd_holes)

    cv = sub.add_parser("covering", help="B3: T_f for every hole -> data/debug/<id>_covering.jsonl")
    add_hole_args(cv)
    cv.set_defaults(func=cmd_covering)

    v = sub.add_parser("verify", help="B4: run T_f on the real code and on a `pass` stub")
    add_hole_args(v)
    add_verify_args(v)
    v.set_defaults(func=cmd_verify)

    r = sub.add_parser("run", help="B5: the whole pipeline -> data/tasks.jsonl, data/extract_stats.jsonl")
    add_hole_args(r, repo_required=False)  # without --repo: every repo of data/repos.jsonl
    add_verify_args(r)
    r.add_argument("--suite-timeout", type=int, default=900, help="seconds for the test suite under coverage")
    r.add_argument("--reuse-coverage", action="store_true",
                   help="skip B1 for repos whose work/cov/<id>.coverage already exists")
    r.set_defaults(func=cmd_run)

    k = sub.add_parser("check", help="rebuild one task and run its tests (with the target, then the stub)")
    k.add_argument("--task-id", default=None, help="default: the first task of data/tasks.jsonl")
    k.add_argument("--timeout", type=int, default=600, help="seconds per pytest run")
    k.set_defaults(func=cmd_check)

    args = p.parse_args()
    try:
        args.func(args)
    except (LookupError, RuntimeError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
