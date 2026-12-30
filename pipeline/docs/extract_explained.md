# extract.py explained

> **Stage 2, from a built repo to verified tasks.** Per-test coverage, candidate holes, the tests
> that cover each hole, and the check that those tests fail when the hole holds only `pass`.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

`extract.py` is Stage 2 of the pipeline. Stage 1 (`corpus.py`) found repos whose tests run and
pinned them; `holes.py` (Part A) knows where gaps can go in a file. `extract.py` connects the two:
for each repo it finds which tests check which lines, cuts holes, keeps only the holes whose
code is really checked by tests, and writes the tasks.

It is the part that **runs code from GitHub** (each repo's own test suite), so it runs in WSL,
from `~/repos_for_training`. Every path is relative to the current directory, never to the
script's location, exactly like `corpus.py`.

**Inputs** (written by `corpus.py build`):

| path | content |
|---|---|
| `data/repos.jsonl` | one `RepoRecord` per line: name, url, commit_sha, python, install_steps, n_tests, split, ... |
| `work/repos/<id>/` | the source at the pinned commit (shallow git clone, installed with `pip -e`) |
| `work/envs/<id>/bin/python` | the repo's own uv venv |
| `data/tests/<id>.json` | S: the ids of the tests that passed in every run (stable) |

where `<id>` is `owner__repo` (`repo_id("he-yufeng/CoreCoder") == "he-yufeng__CoreCoder"`).

**Outputs:**

| path | content |
|---|---|
| `work/cov/<id>.coverage` | B1: coverage data, which test executed which line |
| `work/cov/<id>.coveragerc` | B1: the coverage config used for that run (empty settings) |
| `data/debug/<id>_holes.jsonl` | B2: one line per skipped file, skipped function and hole (kept or not, with the reason) |
| `data/debug/<id>_covering.jsonl` | B3: one line per hole kept by B2, with `T_f` (the stable tests that execute it) |
| `data/debug/<id>_verify.jsonl` | B4: one line per hole examined, with both exit codes, the time and KEPT or the reason |
| `data/tasks.jsonl` | B5: **the result**, one `Task` per line (the hole, its target, its covering tests, the repo's split) |
| `data/extract_stats.jsonl` | B5: one line per (repo, strategy): the funnel counts and every rejection reason, or the error |

The `debug/` files are for reading and understanding; `tasks.jsonl` and `extract_stats.jsonl`
are what the next stages use.

**Data flow:**

```
 data/repos.jsonl ----> load_record ----> RepoRecord
 data/tests/<id>.json -> load_stable_tests -> S (set of test ids)
                                                |
 work/envs/<id>/bin/python <-- install_coverage (coverage==<project version>, pytest-cov)
                                                |
 work/repos/<id>/ --> run_coverage (pytest --cov=. --cov-context=test)          [B1]
                          |
                          v
               work/cov/<id>.coverage --> load_coverage_map(.., S) --> CoverageMap
                                                                   (file -> line -> tests in S)
                                                                          |
 work/repos/<id>/ --> list_python_files (git ls-files) --> file_skip_reason  |   [B2]
                          --> decode_source, SourceInfo --> holes.scan(strategy)
                          --> check_invariants --> length_skip --> list[FileHole]
                          --> data/debug/<id>_holes.jsonl                    |
                                                                          v
 list[FileHole] + CoverageMap --> covering_tests (union over the hole's lines)    [B3]
                          --> find_covered --> list[CoveredHole] (hole + T_f), uncovered dropped
                          --> data/debug/<id>_covering.jsonl
                                                                          |
 list[CoveredHole] --> verify_order (sha256 of task id) --> for each hole:        [B4]
        a) run_tests(T_f) on the real code           -> must exit 0
        b) write stub_source (hole -> pass), run_tests -> must exit 1 or 2; ALWAYS restore
   --> list[Verdict] (KEPT or reason), git status must be clean
   --> data/debug/<id>_verify.jsonl
                                                                          |
                                                                          |
 run_repo = B1 + B2 + B3 + B4 for one repo --> list[Task] + funnel stats          [B5]
 cmd_run: every (repo, strategy) without a stats line yet (resumable)
   --> data/tasks.jsonl (tasks appended first) --> data/extract_stats.jsonl (then "done")

 check: Task --> load_parts (rebuild from the repo file) --> evaluate_answer(target) == 0
                                                         --> evaluate_answer(pass) in (1, 2)
```

## 2. Function by function

### Module constants

```python
DATA = Path("data")
WORK = Path("work")
CONTEXT_PHASES = ("|run", "|setup", "|teardown")
```

`DATA` and `WORK` are relative paths, so they resolve against the current directory (WSL:
`~/repos_for_training`). `CONTEXT_PHASES` are the suffixes pytest-cov adds to a test id in a
coverage context, one per phase of a test (see `strip_context`).

From `corpus.py` the module imports `SECRET_VAR` (the regex of secret-looking environment
variable names), `RepoRecord`, `read_jsonl` and `repo_id`, so that Stage 1 and Stage 2 share
one definition of each.

### `RepoPaths` (frozen dataclass) and `repo_paths`

**Purpose:** compute where everything about one repo lives, without reading or creating anything.

**Signature:** `repo_paths(name: str) -> RepoPaths`

| field | example for `he-yufeng/CoreCoder` |
|---|---|
| `rid` | `he-yufeng__CoreCoder` |
| `repo` | `work/repos/he-yufeng__CoreCoder` |
| `python` | `work/envs/he-yufeng__CoreCoder/bin/python` (`Scripts/python.exe` on Windows) |
| `tests` | `data/tests/he-yufeng__CoreCoder.json` |
| `coverage` | `work/cov/he-yufeng__CoreCoder.coverage` |
| `coveragerc` | `work/cov/he-yufeng__CoreCoder.coveragerc` |

**Why:** every subcommand needs the same paths; computing them in one place means a layout
change is one edit. The interpreter path follows `corpus.make_env` (uv's `Scripts\` on Windows,
`bin/` elsewhere).

**Tests:** `test_repo_paths_are_relative_to_the_current_directory`.

### `load_record`

**Purpose:** read one repo's `RepoRecord` from `data/repos.jsonl`.

**Signature:** `load_record(name: str) -> RepoRecord`; raises `LookupError` if the repo is not
in the file (never built, or rejected by `build`).

**Example:** `load_record("he-yufeng/CoreCoder").commit_sha == "2f4627da5c839dbeffc8f9876593e45cd1557f20"`.

**Logic:** scan `read_jsonl(DATA / "repos.jsonl")` for the row with that name and build
`RepoRecord(**row)`.

**Why `LookupError` with a hint:** the most likely cause is running from the wrong folder
(paths are relative), so the message says to run from the folder holding `data/`.

**Tests:** `test_load_record` (uses `monkeypatch.chdir` to show the file is found relative to
the current directory).

### `load_stable_tests`

**Purpose:** read S, the tests that passed in every run of `corpus.py build`.

**Signature:** `load_stable_tests(paths: RepoPaths) -> frozenset[str]`

**Example:** for CoreCoder, 587 ids such as
`"tests/test_budget.py::test_completed_response_can_reach_budget_but_next_call_stops[0.0001]"`.

**Why a frozenset:** the only operations are membership and intersection (`ids & stable`), and
it must not change.

### `run`

**Purpose:** run a command with secret-looking environment variables removed, and a time limit.

**Signature:**
`run(cmd: list[str], cwd: Path | None = None, timeout: int = 600, extra_env: dict[str, str] | None = None, limits: sandbox.Limits = sandbox.NO_LIMITS) -> subprocess.CompletedProcess`;
raises `subprocess.TimeoutExpired` after `timeout` seconds.

**Example:**

```python
>>> os.environ["MY_API_KEY"] = "s3cret"
>>> run([sys.executable, "-c", "import os; print(os.environ.get('MY_API_KEY'))"]).stdout
'None\n'
```

**Logic:**

1. Copy the environment, dropping every variable whose upper-cased name matches `SECRET_VAR`
   (`TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|CREDENTIAL`), e.g.
   `GITHUB_TOKEN`, `OPENAI_API_KEY`.
2. Set `PYTHONDONTWRITEBYTECODE=1` (no `__pycache__` folders written into the checkout), then add
   `extra_env`.
3. `sandbox.run_captured(cmd, cwd, env, timeout, limits)`: the same result as
   `subprocess.run(..., capture_output=True, text=True, encoding="utf-8", errors="replace",
   timeout=timeout)`, but the command runs under `sandbox.py`'s launcher, in its own session, and
   its whole process group is killed at the end (see `docs/sandbox_explained.md`). The runs of the
   repo's tests (B1's coverage run, B4's original and stub runs) pass `limits=sandbox.LIMITS`
   (4 GiB per process, 256 more processes, 1 GiB files); `git` and `uv` keep the default
   `NO_LIMITS`.

**Why:**

- **Secrets removed:** the repo's tests are untrusted code. Whatever they can read, they could
  send somewhere. The variables matter most because a token in the shell (like the
  `GITHUB_TOKEN` you set for `corpus.py search`) is inherited by every child process.
- **Not just `corpus.run`:** B1 needs to add `COVERAGE_FILE`, which `corpus.run` can't. The
  secret rule itself is shared (`SECRET_VAR` is imported from `corpus.py`).
- **`errors="replace"`:** a test printing bytes that are not UTF-8 would otherwise crash the
  whole pipeline while decoding its output.
- **Always a timeout:** a test that hangs must not block the pipeline forever.
- **Through the sandbox (2026-12-22):** `subprocess.run` killed only the command at its time
  limit; a process the tests had started lived on. And B4's `pass` stub can turn a test into an
  endless loop that fills the memory (a scoring run did exactly that and took WSL down). Now the
  whole group dies, and the memory limit stops the loop with `MemoryError`.

**Tests:** `test_run_removes_secrets_and_adds_extra_env`.

### `git_changes`

**Purpose:** list the files a command left modified or created in a git checkout.

**Signature:** `git_changes(repo: Path) -> list[str]`: `git status --porcelain` lines, e.g.
`" M pkg/mod.py"` or `"?? new.txt"`; `[]` if clean.

**Why:** the checkout must stay exactly at the pinned commit, since later steps read files from
it and `verify` (B4) temporarily writes stubs into it. Tests can leave files behind; B1 prints a
warning when they do, and B4 will fail loudly if the checkout is not clean.

**Tests:** `test_git_changes` (a fresh repo, then an untracked file).

### `coverage_version`

**Purpose:** return the version of coverage installed in the project env.

**Signature:** `coverage_version() -> str`, e.g. `"7.18.0"`; raises `RuntimeError` with
instructions if coverage is not installed.

**Why imported inside the function:** the other subcommands (B2...) do not need coverage, so
the module must import without it; and a missing package gives a clear "activate the project
venv" message instead of an `ImportError` traceback.

### `install_coverage`

**Purpose:** install `coverage==<project version>` and `pytest-cov` into the repo's env.

**Signature:** `install_coverage(paths: RepoPaths, version: str) -> None`; raises
`RuntimeError` if uv fails.

**Logic:** `uv pip install --python work/envs/<id>/bin/python --quiet coverage==<version> pytest-cov`.

**Why:**

- **The same coverage version as the project env:** the repo env *writes* the data file, the
  project env *reads* it, and the file format can change between coverage versions.
- **`uv pip --python`:** uv venvs have no pip; this is how `corpus.py build` installed
  everything into them.
- **pytest-cov unpinned:** it must be compatible with the repo's pytest, which differs per repo;
  uv picks a version that fits.

### `coverage_command`

**Purpose:** build the pytest command that records which test executes which line.

**Signature:** `coverage_command(paths: RepoPaths) -> list[str]`, run with `cwd = paths.repo`.

**Example** (CoreCoder, WSL):

```
/home/<you>/repos_for_training/work/envs/he-yufeng__CoreCoder/bin/python -m pytest -q
  -p no:cacheprovider -o addopts= --timeout=30 --cov=. --cov-context=test
  --cov-config=/home/<you>/repos_for_training/work/cov/he-yufeng__CoreCoder.coveragerc
  --cov-report=
```

**The flags:**

| flag | why |
|---|---|
| `-p no:cacheprovider` | no `.pytest_cache` written into the checkout |
| `-o addopts=` | ignore the repo's own pytest flags (they may need plugins we don't have), as in `corpus.py build` |
| `--timeout=30` | per-test limit (pytest-timeout), so one hanging test can't stall the run |
| `--cov=.` | measure every file under the repo folder |
| `--cov-context=test` | label each executed line with the test that executed it (the key feature) |
| `--cov-config=<ours>` | (addition to the spec) use our empty config, not the repo's |
| `--cov-report=` | (addition to the spec) no terminal table: we read the data file |

**Why our own config:** without `--cov-config`, coverage reads the repo's `.coveragerc`,
`setup.cfg`, `tox.ini` or `pyproject.toml`. A repo config can enable a plugin that is not
installed (e.g. `covdefaults`, common in modern projects), which crashes the run, or `omit`
files, which silently removes lines from the measurement. An explicit config file replaces all of
them, so every repo is measured the same way.

**Tests:** `test_coverage_command`.

### `run_coverage`

**Purpose:** run the repo's whole test suite under coverage, writing `work/cov/<id>.coverage`.

**Signature:** `run_coverage(paths: RepoPaths, timeout: int) -> tuple[int, float]`: pytest's
exit code and the wall time in seconds; raises `RuntimeError` on timeout or if no data file was
written.

**Logic:**

1. Create `work/cov/`, delete an old data file (never read stale data), write the config
   `"[run]\n"` (no settings = coverage's defaults).
2. Run `coverage_command(paths)` in the repo folder with `COVERAGE_FILE` set to the **absolute**
   path of the data file (the command's working directory is the repo, not ours).
3. Raise if the data file does not exist; otherwise return `(exit code, seconds)`.

**Why exit code 1 is fine:** 1 means "some tests failed". Only the stable tests S are used
later, and a test outside S failing (it was flaky in `build`) doesn't matter. What matters is
that the data file exists.

**Tests:** `test_run_coverage_on_minicalc` (end to end, see the example below).

### `strip_context`

**Purpose:** turn a pytest-cov context into a pytest test id.

**Signature:** `strip_context(context: str) -> str | None`

**Examples:**

| context | result |
|---|---|
| `"tests/test_a.py::test_x\|run"` | `"tests/test_a.py::test_x"` |
| `"tests/test_a.py::test_x\|setup"` | `"tests/test_a.py::test_x"` |
| `"tests/test_a.py::test_x[a\|b]\|run"` | `"tests/test_a.py::test_x[a\|b]"` |
| `""` | `None` |

**Logic:** `None` for the empty context; otherwise remove one trailing `|run`, `|setup` or
`|teardown` (the last `|` only); anything else is returned whole.

**Why:**

- **Phases merged:** a line executed during a test's setup (a fixture) or teardown is still code
  that test depends on, so all three phases count for that test.
- **The empty context:** lines executed outside any test, mainly module-level code (`def`,
  `import`, constants) run when pytest imports the test files during collection. No test can be
  credited for them.
- **Only the last `|`:** a parametrized test id can contain `|` in its parameters
  (`test_x[a|b]`); `split("|")[0]` would cut it in the wrong place.

**Tests:** `test_strip_context` (6 cases).

### `CoverageMap` (frozen dataclass) and `load_coverage_map`

**Purpose:** read a coverage data file into "which stable tests execute which line".

**Signature:**
`load_coverage_map(coverage_file: Path, repo: Path, stable: frozenset[str]) -> CoverageMap`

| field | type | meaning |
|---|---|---|
| `tests_by_line` | `dict[str, dict[int, frozenset[str]]]` | file (relative to the repo, `/`) -> line -> tests in S that executed it |
| `n_files` | `int` | measured files inside the repo |
| `n_lines` | `int` | executed lines, by anything (tests or imports) |
| `contexts` | `frozenset[str]` | every test id seen, stable or not |
| `n_lines_in_s` (property) | `int` | lines executed by at least one stable test |

**Example:** the toy repo of the worked example (`minicalc`), all 3 tests stable:

```python
>>> cmap.tests_by_line["minicalc/stats.py"]
{3: {test_mean, test_mean_empty},   # if not xs:
 4: {test_mean_empty},              # raise ValueError("empty list")
 5: {test_mean},                    # return sum(xs) / len(xs)
 8: {test_log}, 9: {test_log}, 10: {test_log}}   # body of log_call
```

(ids shortened; the real keys are `"tests/test_stats.py::test_mean"` etc.) Lines 1 and 6, the
`def` lines, run when the module is imported during collection, so their only context is the
empty one and they are absent.

**Logic:**

1. `data = coverage.CoverageData(basename=...)`, `data.read()`.
2. For each measured file, in sorted order: make its path relative to the repo (skip it if it is
   outside), then `data.contexts_by_lineno(file)` gives `{line: [context, ...]}` for every
   executed line.
3. For each line: `ids = {strip_context(c) for c in contexts}` minus `None`; add them to
   `contexts`; keep `ids & stable` in the map if it is not empty.

**Why:**

- **Only S in the map:** B3 computes `T_f`, the tests that cover a hole, and B4 runs them. A test
  outside S is flaky (it failed at least once in `build`), so it can't be trusted to judge a
  model's answer.
- **Paths relative to the repo:** `holes.py` and the tasks refer to files as `pkg/mod.py`;
  coverage stores absolute paths, which differ between machines.
- **Sorted files:** the same input gives the same map in the same order on every run.

**Tests:** `test_load_coverage_map_from_handmade_data` (a data file built with `set_context` and
`add_lines`: phases merged, `|` in a parameter, import-time lines, a test outside S, a file
outside the repo), `test_run_coverage_on_minicalc`.

### `cmd_coverage`

**Purpose:** the `coverage` subcommand (B1): measure per-test coverage of one repo and print a
summary.

**Signature:** `cmd_coverage(args: argparse.Namespace) -> None`, with `args.repo` and
`args.timeout` (default 900 s).

**Logic:** `load_record` -> `repo_paths` -> `load_stable_tests` -> `coverage_version` ->
`install_coverage` -> `run_coverage` -> `load_coverage_map`, then print:

```
he-yufeng/CoreCoder @ 2f4627d: installing coverage==7.18.0 and pytest-cov ...
running 587 stable tests' suite under coverage (timeout 900s) ...
pytest exit code 0 in <seconds>s -> work/cov/he-yufeng__CoreCoder.coverage
  measured source files:   <files under the repo that ran>
  covered lines:           <all executed lines>  (<lines run by a stable test> executed by at least one stable test)
  distinct test contexts:  <test ids seen>
  of which in S:           <seen and stable> / 587 stable tests
```

plus a warning listing a few stable tests that left no coverage, and a warning if the run left
changes in the checkout.

**Why print "of which in S":** it checks that the ids pytest-cov records are the same strings as
the ids `corpus.py build` recorded in `data/tests/<id>.json` (same pytest options, same folder).
If they did not match, every later step would find zero covering tests.

### B2: `holes`

B2 runs one `holes.py` strategy on every source file of a repo and keeps the holes worth
turning into tasks. Every exclusion is recorded with a reason from a fixed vocabulary, so B5 can
count them (the "funnel"):

| prefix | reasons | decided by |
|---|---|---|
| `file:` | `setup.py`, `conftest.py`, `test file`, `symlink`, `undecodable`, `not parsable` | `file_skip_reason`, `decode_source`, `SourceInfo` |
| `strategy:` | the strategy's own `Skip` reasons (`one-liner`, `trivial body`, `abstractmethod`, `body too short`, ...) | `holes.scan` |
| `invariant:` | a `check_invariants` code (`boundary`, `stub_parse`, ...): should never happen | `check_invariants` |
| `length:` | `too short`, `too long (lines)`, `too long (chars)` | `length_skip` |

Details that vary (an error message, every violation) go in a separate `detail` field, so the
`skip` field can be counted as is.

#### `Limits` (frozen dataclass)

**Purpose:** the length filter's bounds: `min_lines=3`, `max_lines=40` (both inclusive),
`max_chars=2000` (characters of the target, indentation and line breaks included). The
`holes` subcommand sets them from `--min-lines`, `--max-lines`, `--max-chars`.

**Why these filters:** a 1-2 line gap is usually guessable from its surroundings (and a
1-line `if n: n = 0` block teaches little); more than 40 lines, or a 40-line hole with very long
lines, is too much text for a small model to write in one go and too much to grade fairly.

#### `FileHole` (frozen dataclass)

**Purpose:** a hole that passed every B2 filter, the unit B3-B5 work on.

| field | type | example (minicalc) |
|---|---|---|
| `file` | `str` | `"minicalc/stats.py"` |
| `hole` | `Hole` | `Hole(3, 5, "    ", "function_body", "mean")` |
| `target` | `str` | `'    if not xs:\n        raise ValueError("empty list")\n    return sum(xs) / len(xs)\n'` |

#### `HolesResult` (dataclass)

**Purpose:** everything B2 found in one repo for one strategy: `kept` (list of `FileHole`),
`records` (the lines of the debug file), `skips` (a `Counter` of reasons), `n_py_files` (tracked
`.py` files), `n_files` (files the strategy ran on), `n_holes` (holes it proposed). Not frozen:
`find_holes` fills it in as it goes.

#### `list_python_files`

**Purpose:** list the `.py` files tracked by git in a checkout, sorted.

**Signature:** `list_python_files(repo: Path) -> list[str]`, paths relative to the repo with `/`;
raises `RuntimeError` if git fails.

**Logic:** `git -C <repo> ls-files -z -- "*.py"`, split on NUL characters, sorted.

**Why:**

- **Tracked files, not a folder walk:** exactly the files of the pinned commit. A folder walk
  would also find what `pip install -e` and the test runs leave behind (`*.egg-info`, build
  folders, generated files).
- **`-z`:** without it, git escapes unusual names (`"\303\251.py"` for `e-acute.py`, quotes
  around names with spaces); with it, names are raw and separated by NUL, which can't appear in a
  file name.
- **`"*.py"`** matches at any depth in git's pathspec syntax (`*` also matches `/`).

**Tests:** `test_list_python_files_tracked_only` (nested files, a space, a non-ASCII name, a
non-Python file, and a file created after `git add`).

#### `file_skip_reason`

**Purpose:** decide whether a `.py` file is excluded before reading it.

**Signature:** `file_skip_reason(repo: Path, rel: str) -> str | None`

**Examples:**

| `rel` | result |
|---|---|
| `corecoder/agent.py` | `None` (a source file) |
| `setup.py` | `"file: setup.py"` |
| `pkg/conftest.py` | `"file: conftest.py"` |
| `tests/helpers.py`, `pkg/test_mod.py`, `pkg/mod_test.py` | `"file: test file"` |
| `pkg/testing.py` | `None` (a module *named* testing is library code) |
| a symlink | `"file: symlink"` |

**Logic:** check the name (`setup.py`, `conftest.py`), then `corpus.TEST_PATH` (the same regex
Stage 1 used to decide a repo has tests: a `test/` or `tests/` folder, `test_*.py`, `*_test.py`),
then `is_symlink()`.

**Why each one:**

- **Test files:** the tests are what grades the model; a hole in a test would be graded by itself.
- **`conftest.py`:** pytest fixtures, part of the tests.
- **`setup.py`:** a packaging script; tests never exercise it.
- **Symlinks:** a repo can contain a link to a file outside itself (`link.py -> ~/.ssh/id_rsa`).
  Reading it would copy that file's content into `data/debug/` and then into the tasks. Git
  stores links as links, so a malicious repo can do this.

**Tests:** `test_file_skip_reason` (10 cases), `test_file_skip_reason_symlink` (skipped on
Windows without developer mode, where symlinks can't be created).

#### `length_skip`

**Purpose:** apply the length filter to one hole.

**Signature:** `length_skip(n_lines: int, n_chars: int, limits: Limits) -> str | None`

**Examples** (default limits): `(2, 10)` -> `"length: too short"`; `(3, 10)` -> `None`;
`(40, 2000)` -> `None`; `(41, 10)` -> `"length: too long (lines)"`; `(10, 2001)` ->
`"length: too long (chars)"`.

**Tests:** `test_length_skip` (the 5 boundary cases above).

#### `find_holes`

**Purpose:** run one strategy on every source file of a repo and filter its holes (step B2).

**Signature:** `find_holes(paths: RepoPaths, strategy: str, limits: Limits) -> HolesResult`;
raises `RuntimeError` if the repo is not a git checkout.

**Example** (the toy repo, `function_body`, default limits):

```python
>>> r = find_holes(paths, "function_body", Limits())
>>> r.n_py_files, r.n_files, r.n_holes
(3, 2, 2)              # minicalc/__init__.py, minicalc/stats.py; tests/test_stats.py skipped
>>> r.kept
[FileHole('minicalc/stats.py', Hole(3, 5, '    ', 'function_body', 'mean'), '    if not xs:\n...'),
 FileHole('minicalc/stats.py', Hole(8, 10, '    ', 'function_body', 'log_call'), '    msg = ...')]
>>> r.skips
Counter({'file: test file': 1})
```

On CoreCoder (`he-yufeng/CoreCoder`, checked read-only): 56 tracked `.py` files, 28 source
files (27 test files and 1 `conftest.py` skipped), 163 holes, 0 invariant violations, 127 kept
(24 too short, 11 too long in lines, 1 too long in characters; 1 abstract method skipped by the
strategy).

**Logic:** for each file of `list_python_files`:

1. `file_skip_reason`; otherwise `decode_source(read_bytes())` (catching `SyntaxError` and
   `UnicodeDecodeError` -> `"file: undecodable"`); otherwise `SourceInfo(text)` (no tree ->
   `"file: not parsable"`, e.g. syntax newer than the project's Python). A skipped file gives one
   record and the loop continues.
2. `holes.scan(text, strategy)`: the holes and the functions the strategy skipped (one record
   each, `"strategy: <reason>"`).
3. For each hole: `target = split(text, hole)[1]`; `check_invariants(text, hole, info)` with the
   file's shared `SourceInfo`; if there is a violation, skip `"invariant: <code of the first>"`
   with every violation in `detail`; otherwise `length_skip`. Kept holes become `FileHole`s.

**Why:**

- **Invariants on every hole, before the length filter:** a violation is a bug in the strategy
  whatever the hole's length; checking only the short ones would hide bugs in long holes. The
  spec asks for it ("re-run check_invariants on every hole"); on the stdlib it found 0, and
  `cmd_holes` prints a warning if a real repo ever shows one.
- **One `SourceInfo` per file:** the file is parsed once and the strategy re-run once for all
  its holes (see `holes.SourceInfo`).
- **Everything recorded:** the debug file answers "why is this function not a task?" without
  re-running anything; the counts feed B5's statistics.
- **The target stored in every hole record:** to read what the tasks would look like (and why a
  hole is too long) directly in the debug file.

**Tests:** `test_find_holes_on_minicalc`, `test_find_holes_length_filter_and_strategy_skips`
(`min_lines=4`, `max_chars=50`, strategy `tail`), `test_find_holes_reports_invariant_violations`
(a deliberately buggy strategy registered with `monkeypatch`: its hole cuts `def mean` in two,
giving `stub_parse` and `boundary`).

#### `write_jsonl`

**Purpose:** write rows to a JSONL file, **replacing** it (`corpus.append_jsonl` appends, which
suits a resumable search but would duplicate a debug file on every run).

**Signature:** `write_jsonl(path: Path, rows: list[dict]) -> None`; creates the folder.

**Why `newline="\n"`:** the same bytes on every system (Windows text mode would write `\r\n`).

#### `cmd_holes`

**Purpose:** the `holes` subcommand (B2): cut and filter one strategy's holes in one repo, write
the debug file, print a summary.

**Signature:** `cmd_holes(args: argparse.Namespace) -> None`, with `args.repo`, `args.strategy`
(any key of `holes.STRATEGIES`, default `function_body`), `args.min_lines`, `args.max_lines`,
`args.max_chars`.

**Output** (CoreCoder, `function_body`):

```
he-yufeng/CoreCoder @ 2f4627d, strategy function_body, length 3-40 lines, <= 2000 chars
  .py files tracked:     56 -> 28 source files (28 skipped)
  holes proposed:        163  (1 functions skipped by the strategy)
  invariant violations:  0
  length filter:         36 removed -> 127 holes kept
         1  file: conftest.py
        27  file: test file
         1  length: too long (chars)
        11  length: too long (lines)
        24  length: too short
         1  strategy: abstractmethod
  -> data/debug/he-yufeng__CoreCoder_holes.jsonl
```

**Debug file lines** (one JSON object per line):

```json
{"file": "corecoder/x.py", "start": 12, "end": 20, "indent": "    ", "kind": "function_body",
 "qualname": "Agent.run", "n_lines": 9, "n_chars": 312, "skip": null, "detail": null, "target": "..."}
{"file": "corecoder/y.py", "qualname": "Base.step", "line": 30, "skip": "strategy: abstractmethod"}
{"file": "tests/test_agent.py", "skip": "file: test file", "detail": null}
```

**Tests:** `test_cmd_holes_writes_the_debug_file` (a temporary `data/` + `work/` layout with
`monkeypatch.chdir`: the file's lines, the stored target and the printed summary).

### B3: `covering`

B3 answers, for every hole B2 kept: **which tests could tell a right answer from a wrong one?**
A test that never executes a line of the hole can't notice anything the model writes there. The
candidates are `T_f`, the stable tests that execute at least one line of the hole. B4 then checks
that they really do notice (by running them against the real code and against a `pass` stub).

#### `CoveredHole` (frozen dataclass)

**Purpose:** a hole kept by B2 together with its `T_f`.

| field | type | example (minicalc, `mean`) |
|---|---|---|
| `fh` | `FileHole` | `FileHole("minicalc/stats.py", Hole(3, 5, ...), target)` |
| `tests` | `tuple[str, ...]` | `("tests/test_stats.py::test_mean", "tests/test_stats.py::test_mean_empty")` |

**Why a sorted tuple:** B4 passes these ids to pytest and B5 writes them to `tasks.jsonl`; sorted,
they are identical on every run (a set has no stable order across processes).

#### `covering_tests`

**Purpose:** compute `T_f` for one hole.

**Signature:** `covering_tests(cmap: CoverageMap, fh: FileHole) -> frozenset[str]`

**Example** (a hand-made map: line 3 -> `{a}`, line 4 -> `{a, b}`, line 9 -> `{c}` in `pkg/m.py`):

| hole | `T_f` |
|---|---|
| lines 3-5 | `{a, b}` (line 5 has no test) |
| lines 5-8 | `{}` |
| lines 1-20 | `{a, b, c}` |
| lines 3-5 of another file | `{}` |

**Logic:** `by_line = cmap.tests_by_line.get(fh.file, {})`, then the union of
`by_line.get(line, frozenset())` for `line` in `start..end`.

**Why:**

- **The union over the hole's lines (spec B3):** a test that runs any line of the hole depends on
  that code; together they are every test that might see a change there.
- **Intersected with S** already in the map (`load_coverage_map` keeps only stable tests), so a
  flaky test never ends up in `T_f`.
- **Lines without an entry are simply skipped:** blank lines, comments, `else:` lines and the
  continuation lines of multi-line statements are not "executed lines" for coverage, which
  records a statement on its first line. A hole always contains at least one statement, whose
  first line is in the hole, so a hole executed by a test is never missed.

**Tests:** `test_covering_tests_is_the_union_over_the_hole_lines`.

#### `find_covered`

**Purpose:** split B2's holes into those some stable test executes and those none does.

**Signature:**
`find_covered(cmap: CoverageMap, kept: list[FileHole]) -> tuple[list[CoveredHole], list[FileHole]]`,
both lists in the order of `kept` (file order).

**Why drop holes with `|T_f| = 0`:** with no test executing the hole, every answer the model
writes, right, wrong or empty, passes the same tests: there is no reward signal to learn from.

**Tests:** `test_find_covered_splits_and_sorts`, `test_find_covered_on_minicalc` (a real coverage
run: `T_f(mean) = (test_mean, test_mean_empty)`, `T_f(log_call) = (test_log,)`).

#### `min_median_max`

**Purpose:** summarise a list of counts as `(min, median, max)`, or `None` for an empty list.

**Examples:** `[5, 0, 2]` -> `(0, 2, 5)`; `[1, 2, 3, 4]` -> `(1, 2.5, 4)` (an even length gives the
mean of the two middle values, `statistics.median`).

**Tests:** `test_min_median_max`.

#### `T_F_BUCKETS` (module constant) and `load_coverage_for`

`T_F_BUCKETS` are the histogram bins B3 prints: `0`, `1`, `2-5`, `6-20`, `21-100`, `> 100`.

`load_coverage_for(paths, name) -> CoverageMap` loads B1's data file restricted to S, and raises
`RuntimeError("... run `extract.py coverage --repo <name>` first")` if it does not exist: the
steps must run in order, and the message says which command is missing
(`test_cmd_covering_needs_b1_first`).

#### `cmd_covering`

**Purpose:** the `covering` subcommand (B3): compute `T_f` for every hole B2 keeps, write the
debug file, print the distribution.

**Signature:** `cmd_covering(args: argparse.Namespace) -> None`, with the same options as `holes`
(`--repo`, `--strategy`, `--min-lines`, `--max-lines`, `--max-chars`).

**Logic:** `load_coverage_for` (B1's data), `find_holes` (B2, re-run: it is pure and takes a second
or two, so no intermediate file has to be kept in sync), `find_covered`, then write one row per
hole and print.

**Output** (CoreCoder, `function_body`; numbers from a read-only preview):

```
he-yufeng/CoreCoder @ 2f4627d, strategy function_body: 127 holes after B2
  |T_f| (stable tests covering a hole): min 0, median 17, max 587
    |T_f|      0:     1 holes
    |T_f|      1:     8 holes
    |T_f|    2-5:    19 holes
    |T_f|   6-20:    38 holes
    |T_f| 21-100:    44 holes
    |T_f|  > 100:    17 holes
  holes with |T_f| = 0:  1 (skipped: no stable test executes them)
  -> 126 covered holes
  -> data/debug/he-yufeng__CoreCoder_covering.jsonl
```

**Reading it:** CoreCoder is well tested (126 of 127 holes covered). The `> 100` holes, up to all
587 stable tests, are code that nearly every test goes through (setup helpers, configuration
loading). They are fine tasks, but expensive to verify: B4 runs `T_f` twice per hole.

**Debug file lines:**

```json
{"file": "minicalc/stats.py", "start": 3, "end": 5, "indent": "    ", "kind": "function_body",
 "qualname": "mean", "n_tests": 2,
 "tests": ["tests/test_stats.py::test_mean", "tests/test_stats.py::test_mean_empty"], "skip": null}
```

and `"skip": "coverage: no covering test"` with `"n_tests": 0` for an uncovered hole.

**Tests:** `test_cmd_covering` (the toy layout with a real coverage run: rows, `min 1, median 1.5,
max 2`, 0 uncovered).

### B4: `verify`

B3 found tests that *execute* each hole. B4 checks that they *check* it: if the hole is replaced
by the laziest possible answer, `pass`, at least one of them must fail. Otherwise a model could
earn the full reward for writing nothing, and the task is useless (or worse: it teaches the model
that writing nothing works).

#### `Verdict` (frozen dataclass)

**Purpose:** the outcome of verifying one covered hole.

| field | type | example (minicalc, `mean`) |
|---|---|---|
| `ch` | `CoveredHole` | the hole and its `T_f` |
| `task_id` | `str` | `"toy__minicalc:minicalc/stats.py:mean@L3"` |
| `orig_exit` | `int \| None` | `0` (pytest's exit code on the real code; `None` if not run) |
| `stub_exit` | `int \| None` | `1` (exit code with the hole replaced by `pass`; `None` if not run) |
| `tests_runtime_s` | `float \| None` | wall time of the run on the real code, e.g. `0.9` |
| `seconds` | `float` | total time spent on this hole |
| `reason` | `str \| None` | `None` = KEPT, else a fixed `"verify: ..."` text |
| `kept` (property) | `bool` | `reason is None` |

**Rejection reasons:** `too many covering tests` (`--max-covering`), `file changed since B2`,
`original timeout`, `original fails`, `invalid test ids`, `stub timeout`,
`tests don't check the result`, `stub run error (exit N)`.

#### `task_id`

**Purpose:** build a hole's task id, unique within the corpus and readable.

**Signature:** `task_id(rid: str, fh: FileHole) -> str`

**Example:** `task_id("toy__minicalc", fh_mean) == "toy__minicalc:minicalc/stats.py:mean@L3"`.

**Why each part:** the repo id makes it unique across repos, the file and qualname make it
readable in logs, and `@L<start>` makes it unique even when two functions share a qualname (a
property getter and its setter are both `Temp.value`). This is the format of B5's `task_id`.

**Tests:** `test_task_id`.

#### `verify_order`

**Purpose:** order holes for verification, pseudo-randomly but identically on every run.

**Signature:** `verify_order(rid: str, covered: list[CoveredHole]) -> list[CoveredHole]`, sorted by
`hashlib.sha256(task_id).hexdigest()`.

**Why (spec B4):** verification stops after `--max-per-repo` kept holes. In file order, the
budget would go to the first few files of the repo (alphabetically `a*.py`), giving tasks from a
small corner of it. A sha256 order spreads the picks over every file like a shuffle, but it is
reproducible, and adding a hole somewhere does not reorder the others (each hole's key depends
only on its own id).

**Tests:** `test_verify_order_is_by_sha256_of_task_id` (sorted keys; input order irrelevant).

#### `pytest_command` and `run_tests`

**Purpose:** build and run the pytest command for a hole's covering tests.

**Signatures:** `pytest_command(paths, tests) -> list[str]`;
`run_tests(paths, tests, timeout) -> tuple[int | None, float]` (exit code, `None` on timeout, and
the wall time).

**The command:**
`<repo python> -m pytest -x -q -p no:cacheprovider -o addopts= --timeout=30 <T_f ids...>`, run in
the repo folder. Same options as `corpus.py build` and B1, so the test ids mean the same thing,
plus `-x`.

**Why `-x` (stop at the first failure):** for the stub run, one failing test is enough to know
the tests notice; stopping there makes the rejection-free case fast. For the run on the real
code, nothing fails, so every test of `T_f` runs anyway.

**Tests:** `test_pytest_command`; `run_tests` runs in every `verify_hole` test.

#### `stub_source`

**Purpose:** replace a hole by `<indent>pass`, the answer verify must see fail.

**Signature:** `stub_source(text: str, hole: Hole) -> str`

**Example:** for `mean` (lines 3-5), the file becomes

```python
def mean(xs):
    """Return the arithmetic mean of a non-empty list."""
    pass
def log_call(name, level="info"):
    ...
```

**Logic:** `prefix + hole.indent + holes.STUB + suffix`, with `holes.split`: the exact stub that
`check_invariants` (3) already proved parses.

**Tests:** `test_stub_source`.

#### `run_tests_with_text`

**Purpose:** temporarily replace one repo file with some text, run tests, and **always** restore
the file. The only function that writes into a repo checkout: `verify_hole` (the stub),
`evaluate_answer` and `check` (a task rebuilt with an answer) all go through it.

**Signature:**
`run_tests_with_text(paths, rel, text, encoding, tests, timeout) -> tuple[int | None, float]`
(exit code, `None` on timeout, and the wall time); raises `RuntimeError` if the file could not be
restored.

**Logic:**

1. `original = path.read_bytes()`.
2. `try`: `path.write_bytes(text.encode(encoding))`, then `run_tests(...)`.
3. `finally`: `path.write_bytes(original)`.
4. After the `try`/`finally`: if `path.read_bytes() != original`, raise.

**Why:**

- **One place:** writing into the checkout is the riskiest operation of the pipeline. With a single
  function, the `finally` and the check after it exist once and are tested once.
- **Bytes, not text with `newline=""`:** the spec asks to read and write with `newline=""` so
  line endings survive. Saving the raw bytes and writing them back is the same intent and also
  keeps what text mode could still change (a BOM, an encoding cookie). The new text is encoded with
  the file's own encoding, so a `latin-1` cookie stays true.
- **`finally`:** it runs even when the test run raises, or on Ctrl+C (`KeyboardInterrupt` goes
  through `finally` too). Only a hard kill (`kill -9`, closing the window) can skip it; then
  `verify_repo` refuses to start next time and prints the restore command.
- **The check after, not inside, the `finally`:** raising inside a `finally` would replace the
  exception that is already on its way (e.g. the `KeyboardInterrupt`), hiding the real cause.

**Tests:** `test_verify_hole_restores_the_file_even_if_the_run_is_interrupted`,
`test_verify_hole_keeps_encoding_and_crlf`, `test_load_parts_and_evaluate_answer`.

#### `verify_hole`

**Purpose:** verify one covered hole: `T_f` passes on the real code and fails on the stub.

**Signature:** `verify_hole(paths: RepoPaths, rid: str, ch: CoveredHole, timeout: int) -> Verdict`;
raises `RuntimeError` if the file could not be restored (never expected).

**Logic:**

1. Read the file's **bytes**, decode them (`decode_source`, which gives the encoding too), and
   check that the hole's text is still `ch.fh.target`; otherwise `"file changed since B2"`.
2. **a)** `run_tests(T_f)` on the real code: timeout -> `"original timeout"`; exit 4 or 5 ->
   `"invalid test ids"`; any other non-zero exit -> `"original fails"`. Its time is
   `tests_runtime_s`.
3. **b)** `run_tests_with_text(paths, file, stub_source(text, hole), encoding, T_f, timeout)`: the
   stub is written, `T_f` runs again, and the original bytes are always put back and checked.
4. Classify the stub's exit code:

| stub exit | meaning | verdict |
|---|---|---|
| 1 | a test failed | **KEPT** |
| 2 | interrupted, e.g. the stub broke an import | **KEPT** (the tests noticed) |
| 0 | every covering test still passes | `tests don't check the result` |
| 4, 5 | test ids not found / nothing collected | `invalid test ids` |
| other | internal error | `stub run error (exit N)` |
| timeout | undecided | `stub timeout` (rejected, to be safe) |

**Why:**

- **The real code first:** if the covering tests fail on the original code (an environment
  difference, a test that depends on order), they can't judge anything, and the stub run would be
  meaningless. Stopping early also saves the second run.
- **Writing and restoring the file** (bytes, `finally`, the check afterwards): see
  `run_tests_with_text`, which this step uses.
- **The `file changed since B2` check:** B4 re-runs B2 itself, so this can't happen inside one
  command, but it protects against a checkout modified between steps, or a future caller passing
  stale holes.

**Tests:** `test_verify_hole_keeps_mean_and_rejects_log_call` (the worked example, run for real:
`mean` 0/1 KEPT, `log_call` 0/0 REJECTED, file and checkout unchanged),
`test_verify_hole_invalid_test_ids`, `test_verify_hole_file_changed_since_b2`,
`test_verify_hole_original_fails`, `test_verify_hole_restores_the_file_even_if_the_run_is_interrupted`
(a fake test run that raises `KeyboardInterrupt` during the stub run: the stub was in place, then the
original is back), `test_verify_hole_keeps_encoding_and_crlf` (a `latin-1` file with `\r\n`: the
stub bytes are `latin-1` and the original comes back byte for byte).

#### `verify_repo`

**Purpose:** verify a repo's covered holes in `verify_order` until enough are kept.

**Signature:**
`verify_repo(paths, rid, covered, *, limit, max_per_repo, max_covering, timeout, report=...) -> list[Verdict]`

- `limit`: most holes to run tests for (`None` = all). Holes rejected by `max_covering` don't
  count, since nothing is run for them.
- `max_per_repo`: stop once this many are kept (default 50 in the CLI).
- `max_covering`: reject without running any hole with more covering tests (`None` = no cap).
- `report`: called with each verdict as soon as it is known (the CLI prints it, so a long run
  shows progress).
- raises `RuntimeError` if the checkout is dirty before starting or after finishing.

**Why the two git checks:**

- **Before:** a dirty checkout means an earlier run was killed in the middle of a stub (or
  someone edited a file). Verifying on top of it would test a modified repo. The error message
  gives the exact `git checkout -- . && git clean -fd` command.
- **After (spec: "fail loudly"):** `verify_hole` restores its own file, but the repo's tests may
  write files (caches, outputs) into the checkout. Tasks must be built from the pinned commit, so
  any change stops the pipeline instead of being silently included.

**Why `--max-covering` (your addition to the spec):** a hole covered by all 587 tests of
CoreCoder costs a full suite run (about 30 s) for step a). Capping skips the most expensive holes
when verifying many repos; it is off by default, so the spec's behaviour is unchanged.

**Tests:** `test_verify_repo_caps` (`max_covering=1` rejects `mean` without running it; `limit=1`
examines one hole; `max_per_repo=1` stops right after the first kept hole),
`test_verify_repo_requires_a_clean_checkout` (a stray file before; a test that writes a file during
the run).

#### `verdict_line`

**Purpose:** format one verdict as a printed line: qualname, `|T_f|`, both exit codes (`-` when
not run), seconds, and `KEPT` or `REJECT (<reason>)`.

**Example:** `mean      |T_f|=   2  orig=0  stub=1     1.9s  KEPT` and
`log_call  |T_f|=   1  orig=0  stub=0     1.8s  REJECT (tests don't check the result)`.

#### `cmd_verify`

**Purpose:** the `verify` subcommand (B4).

**Signature:** `cmd_verify(args)` with the `holes` options plus `--limit` (default: none),
`--max-per-repo` (50), `--max-covering` (default: none) and `--timeout` (600 s per pytest run).

**Logic:** B1's data (`load_coverage_for`), B2 (`find_holes`), B3 (`find_covered`), then
`verify_repo` printing each line as it goes, then `data/debug/<id>_verify.jsonl` and a summary.

**Output** (shape; CoreCoder's own numbers come from your run):

```
he-yufeng/CoreCoder @ 2f4627d, strategy function_body: 126 covered holes; verifying up to 10 (stop at 50 kept)
  Agent._run_tool                           |T_f|=  23  orig=0  stub=1     3.1s  KEPT
  ...
  7 kept / 10 examined in 41s
       2  verify: tests don't check the result
       1  verify: original fails
  checkout clean after verify: yes (work/repos/he-yufeng__CoreCoder)
  -> data/debug/he-yufeng__CoreCoder_verify.jsonl
```

**Tests:** `test_cmd_verify` (the toy layout, run for real: `mean` KEPT, `log_call` REJECTED, the
debug file and the summary line `1 kept / 2 examined`).

### B5: `run` and `check`

B5 chains B1-B4 for every repo and writes the result. `check` then proves, on one task, that the
result is consistent, using the same function the RL stage will use to score an answer.

#### `Task` (frozen dataclass)

**Purpose:** one task, one line of `data/tasks.jsonl` (the spec's field list).

| field | example (minicalc, `mean`) |
|---|---|
| `task_id` | `"toy__minicalc:minicalc/stats.py:mean@L3"` |
| `repo` | `"toy/minicalc"` |
| `split` | `"train"` (copied from the repo's `RepoRecord`) |
| `strategy` | `"function_body"` |
| `file_path` | `"minicalc/stats.py"` |
| `qualname` | `"mean"` |
| `body_start`, `body_end` | `3`, `5` |
| `indent` | `"    "` |
| `target` | `'    if not xs:\n        raise ValueError("empty list")\n    return sum(xs) / len(xs)\n'` |
| `covering_tests` | `["tests/test_stats.py::test_mean", "tests/test_stats.py::test_mean_empty"]` |
| `tests_runtime_s` | `0.6` (B4's run on the real code; machine dependent) |
| `n_target_lines` | `3` |

`to_dict()` gives the JSON object, `Task.from_dict(row)` rebuilds the task from a line.

**Why the split comes from the repo:** the train/test split is made per repo by `corpus.py`
(a hash of the repo name). If tasks of one repo were in both splits, the model could be tested on
code it saw during training, with the same helpers, names and style, which would make the test
score look better than it is.

**Why no prefix/suffix in the file:** they are the whole source file minus the target; storing
them would copy each file once per task. `load_parts` rebuilds them from the checkout.

**Tests:** `test_task_round_trip`.

#### `make_task`

**Purpose:** turn a KEPT verdict into a `Task`.

**Signature:** `make_task(record: RepoRecord, strategy: str, v: Verdict) -> Task`

**Logic:** copy the location and target from `v.ch.fh`, `covering_tests = list(v.ch.tests)`
(already sorted), `tests_runtime_s` rounded to milliseconds, `n_target_lines = end - start + 1`,
`split` from the record.

**Tests:** `test_make_task` (a real verdict on the toy repo; its record says `split="test"`, and the
task says so too).

#### `task_file` and `load_parts`

**Purpose:** `task_file(task)` is the task's file in the checkout,
`work/repos/<id>/<file_path>`. `load_parts(task)` rebuilds `(prefix, target, suffix)` from it.

**Signature:** `load_parts(task: Task) -> tuple[str, str, str]`; raises `RuntimeError` if the file
no longer has the task's target at the task's lines.

**Example:** for the `mean` task, `prefix + target + suffix` is exactly `minicalc/stats.py`; the
model's prompt is `prefix` and `suffix`, the expected answer `target`.

**Logic:** `decode_source` the file, `holes.split` it with a `Hole` built from the task's fields,
and compare the middle part with `task.target`.

**Why the comparison:** it is the guarantee that the task still describes the file. If the
checkout moved to another commit (or someone edited it), the lines may now hold other code, and a
silently wrong prompt would poison training.

**Tests:** `test_load_parts_and_evaluate_answer`, `test_load_parts_detects_a_moved_checkout`.

#### `evaluate_answer`

**Purpose:** put an answer in a task's hole, run the task's covering tests, restore the file. Exit
code 0 means every covering test passes.

**Not the RL reward:** the exit code is trustworthy for the two answers `check` runs (the original
code and `pass`), not for a model's answer. The answer runs inside pytest, so
`import os; os._exit(0)` ends pytest with exit code 0 before any test fails. The RL reward is
`reward.score` (see `docs/reward_explained.md`): per-test results from pytest's report log, on a
copy of the repo.

**Signature:** `evaluate_answer(task: Task, answer: str, timeout: int = 600) -> tuple[int | None, float]`

**Example** (the `mean` task):

| answer | exit code | why |
|---|---|---|
| the stored target | 0 | the original code |
| `"    pass\n"` | 1 | `mean` returns `None`: `test_mean` fails |
| `"    return 0\n"` | 1 | wrong result: `mean([1, 2, 3]) == 0` |
| `if len(xs) == 0: raise ValueError('no data')` / `return sum(xs) / len(xs)` | 0 | different text, same behaviour |

**Logic:** `load_parts(task)`, then `run_tests_with_text` with `prefix + answer + suffix`, the
file's encoding and `task.covering_tests`.

**Why it matters:** the last row is the point of the whole project. The reward checks
**behaviour**, not text: any correct implementation earns it, and the tests, chosen in B3 and
proved to notice a lazy answer in B4, are what decides.

**Tests:** `test_load_parts_and_evaluate_answer` (the four rows above, run for real, and the file
unchanged afterwards).

#### `RunOptions` (frozen dataclass)

**Purpose:** the `run` settings shared by every repo: `strategy`, `limits` (B2), `max_per_repo`,
`max_covering`, `limit`, `timeout` (B4), `suite_timeout` (B1) and `reuse_coverage` (skip B1 when
`work/cov/<id>.coverage` exists).

#### `run_repo`

**Purpose:** run B1-B4 on one repo; return its tasks and its funnel statistics.

**Signature:** `run_repo(record, opts, report=...) -> tuple[list[Task], dict]`; lets any failure
propagate (`cmd_run` records it).

**The funnel** (the stats line, spec B5), each count at most the one before:

| field | meaning | toy repo |
|---|---|---|
| `n_py_files` | `.py` files tracked by git | 3 |
| `n_files` | source files the strategy ran on | 2 |
| `n_holes` | holes the strategy proposed | 2 |
| `n_length_ok` | holes that passed B2 (invariants + length) | 2 |
| `n_covered` | holes with `\|T_f\| > 0` (B3) | 2 |
| `n_verified` | holes examined by B4 | 2 |
| `n_kept` | tasks written | 1 |

plus `rejections` (every reason with its count: here `{"file: test file": 1, "verify: tests don't
check the result": 1}`), `repo`, `commit_sha`, `split`, `strategy`, `seconds` and `error` (`None`).

**Why `n_verified` means "examined":** B4 stops once `max_per_repo` holes are kept, so "verified
and kept" would always equal `n_kept`. "Examined" shows how many holes it took to get them, i.e.
how strict the stub check is for that repo.

**Logic:** B1 (`install_coverage` + `run_coverage`, unless reusing an existing file), then
`load_coverage_map`, `find_holes`, `find_covered`, `verify_repo`, `make_task` for every kept
verdict, and the counts.

**Tests:** `test_run_repo_funnel`, `test_run_repo_measures_coverage_unless_reused`.

#### `append_jsonl_rows`

**Purpose:** append rows to a JSONL file (UTF-8, `"\n"`), creating it if needed. Used for the two
outputs, which grow repo by repo.

#### `cmd_run`

**Purpose:** the `run` subcommand (B5): the whole pipeline on every repo (or `--repo` only) not
done yet.

**Signature:** `cmd_run(args)` with the `holes` options (`--repo` optional here), the `verify`
options, `--suite-timeout` (900 s) and `--reuse-coverage`.

**Logic:**

1. `done` = the `(repo, strategy)` pairs with a line in `extract_stats.jsonl`.
2. Drop tasks of pairs not in `done` from `tasks.jsonl` (left by an interrupted run).
3. For each repo of `repos.jsonl` (or `--repo`) not done: `run_repo`, or on any exception a stats
   line with `"error"`. Append the tasks, **then** the stats line. Print one line per verdict and
   the funnel.
4. Print the totals per split.

**Why:**

- **Resumable** (spec): a corpus run can take hours; stopping and restarting must lose at most
  the repo in progress.
- **Per (repo, strategy)**, not per repo: so a second strategy can be run later into the same
  files (Part C compares strategies) without redoing or mixing up the first.
- **Tasks first, then the "done" line:** if the run is killed between the two, the repo has no
  stats line, so it is redone, and its partial tasks are dropped at step 2. The other order would
  leave a repo marked done with missing tasks.
- **One broken repo doesn't stop the corpus:** `except Exception` records it (like
  `corpus.py build`'s `rejected.jsonl`); delete its stats line to retry it. `KeyboardInterrupt` is
  not an `Exception`, so Ctrl+C still stops the run.
- **A checkout left dirty by tests is such an error:** `verify_repo` raises, so none of that repo's
  tasks are written.

**Tests:** `test_cmd_run_is_resumable` (a second run does nothing; an orphan task is dropped),
`test_cmd_run_records_a_broken_repo`.

#### `cmd_check`

**Purpose:** the final check of the spec: for one task, rebuild the file with the target in the
hole and run the covering tests: they must pass. It also runs the `pass` stub (must fail), shows
the task, and checks the checkout is clean afterwards.

**Signature:** `cmd_check(args)` with `--task-id` (default: the first task) and `--timeout`;
raises `LookupError` (no tasks, unknown id) or `RuntimeError` (the check fails).

**Output** (the toy task):

```
task toy__minicalc:minicalc/stats.py:mean@L3 (train, function_body): lines 3-5 of minicalc/stats.py, 2 covering tests
  ...prompt before the hole:
    | def mean(xs):
    |     """Return the arithmetic mean of a non-empty list."""
  target (hidden from the model):
    >     if not xs:
    >         raise ValueError("empty list")
    >     return sum(xs) / len(xs)
  ...prompt after the hole:
    | def log_call(name, level="info"):
    |     """Log a call and return the message."""
    |     msg = f"[{level}] called {name}"
  rebuilt with the stored target: exit 0 in 0.6s  (must be 0)
  rebuilt with the `pass` stub:   exit 1 in 0.6s  (must be 1 or 2)
  check OK: the task rebuilds its file, its tests pass with the target and fail without it
```

**Why it is a real check and not a tautology:** `prefix + target + suffix` is the original file
only if the task's location, indent and target are all right *and* the checkout is still at the
pinned commit (`load_parts` verifies it). Running the tests through `evaluate_answer` then
exercises the exact code path a reward computation will use.

**Tests:** `test_cmd_check`.

### `main`

**Purpose:** parse the command line and run one subcommand.

**Logic:** `argparse` with one subparser per step (`coverage`, `holes`, `covering`, `verify`,
`run`, `check`); `add_verify_args` declares the B4 options shared by `verify` and `run`.
`add_hole_args` declares the options shared by every step that cuts holes (`--repo`,
`--strategy`, `--min-lines`, `--max-lines`, `--max-chars`), so they can't differ between steps.
The strategy choices come from `holes.STRATEGIES`, so a new strategy is available here without
editing `extract.py`. `LookupError` and `RuntimeError` end the program with `error: <message>`
instead of a traceback, because they are expected failures (wrong folder, a step run before the
one it needs, a repo whose tests can't run), not bugs.

## 3. Worked example (toy repo `minicalc`)

Every value below is checked by a test in `tests/test_extract.py`, which builds this repo in a
temporary folder and runs the real pipeline on it (the repo's "env" is the Python running the
tests).

**The repo** (`docs/holes_explained.md` traces the holes part in more detail):

```
minicalc/__init__.py      (empty)
minicalc/stats.py
   1 def mean(xs):
   2     """Return the arithmetic mean of a non-empty list."""
   3     if not xs:
   4         raise ValueError("empty list")
   5     return sum(xs) / len(xs)
   6 def log_call(name, level="info"):
   7     """Log a call and return the message."""
   8     msg = f"[{level}] called {name}"
   9     print(msg)
  10     return msg
tests/test_stats.py
   test_mean:        assert mean([1, 2, 3]) == 2
   test_mean_empty:  with pytest.raises(ValueError): mean([])
   test_log:         log_call("x")            # asserts nothing
```

S (from `corpus.py build`) = the 3 tests, all stable.

**B1, coverage.** pytest runs with `--cov=. --cov-context=test`. Reading the data file
(`load_coverage_map`, contexts stripped of `|run`/`|setup`/`|teardown`) gives, for
`minicalc/stats.py`:

| line | code | tests in S that executed it |
|---|---|---|
| 1 | `def mean(xs):` | none (runs at import, empty context) |
| 3 | `if not xs:` | `test_mean`, `test_mean_empty` |
| 4 | `raise ValueError("empty list")` | `test_mean_empty` |
| 5 | `return sum(xs) / len(xs)` | `test_mean` |
| 6 | `def log_call(...)` | none (import) |
| 8, 9, 10 | body of `log_call` | `test_log` |

Contexts seen: the 3 test ids, all in S (`of which in S: 3 / 3`).

**B2, holes** (`function_body`): `git ls-files` lists 3 `.py` files; `tests/test_stats.py` is
skipped (`file: test file`); `minicalc/__init__.py` has no function. Two holes, both passing the
invariants and the length filter:

| hole | lines | n_lines | n_chars |
|---|---|---|---|
| `mean` | 3-5 | 3 | 83 |
| `log_call` | 8-10 | 3 | 67 |

**B3, covering.** `T_f` is the union over the hole's lines:

- `mean`, lines 3-5: `{test_mean, test_mean_empty} | {test_mean_empty} | {test_mean}` =
  `{test_mean, test_mean_empty}`;
- `log_call`, lines 8-10: `{test_log}`.

`|T_f|`: min 1, median 1.5, max 2; no hole with `|T_f| = 0`.

**B4, verify.** For each hole, `T_f` on the real code, then on the stub:

| hole | a) real code | b) `pass` stub | verdict |
|---|---|---|---|
| `mean` | exit 0 | exit 1: `mean` returns `None`, so `test_mean` fails (`None == 2` is false) | **KEPT** |
| `log_call` | exit 0 | exit 0: `test_log` calls `log_call("x")`, which now returns `None` silently, and asserts nothing | **REJECTED**: tests don't check the result |

That is the reason the verify step exists: `test_log` *executes* every line of `log_call`
(coverage says it covers the hole) but *checks* none of it. A model rewarded by `test_log` would
earn full marks for writing `pass`.

**B5, run.** One task is written:

```json
{"task_id": "toy__minicalc:minicalc/stats.py:mean@L3", "repo": "toy/minicalc", "split": "train",
 "strategy": "function_body", "file_path": "minicalc/stats.py", "qualname": "mean",
 "body_start": 3, "body_end": 5, "indent": "    ",
 "target": "    if not xs:\n        raise ValueError(\"empty list\")\n    return sum(xs) / len(xs)\n",
 "covering_tests": ["tests/test_stats.py::test_mean", "tests/test_stats.py::test_mean_empty"],
 "tests_runtime_s": 0.6, "n_target_lines": 3}
```

and the funnel: `n_py_files 3, n_files 2, n_holes 2, n_length_ok 2, n_covered 2, n_verified 2,
n_kept 1`, rejections `{"file: test file": 1, "verify: tests don't check the result": 1}`.

**Check.** `load_parts` rebuilds `prefix + target + suffix` = `minicalc/stats.py`; with the target
the 2 covering tests pass (exit 0), with `pass` they fail (exit 1); the checkout is unchanged.
`evaluate_answer` also gives exit 0 to a different but correct implementation of `mean`, and exit 1
to `return 0`.

## 4. Check your understanding

**Q1.** Coverage says `test_log` executes every line of `log_call`. Why is `log_call` still not a
task?
**A1.** Executing is not checking. With `log_call`'s body replaced by `pass`, `test_log` still
passes (B4, stub exit 0), because it asserts nothing about the result. A model rewarded by that
test would get full marks for writing nothing, so the hole is rejected ("tests don't check the
result").

**Q2.** Why does B1 pass `--cov-config` with our own (empty) file instead of letting coverage read
the repo's configuration?
**A2.** A repo's coverage configuration can enable a plugin that is not installed (e.g.
`covdefaults`), which crashes the run, or `omit` files, which silently removes lines from the
measurement. With an explicit config file coverage reads nothing else, so every repo is measured
the same way.

**Q3.** `verify_hole` writes the `pass` stub into the repo checkout. What guarantees the original
file comes back, and what happens if that guarantee is broken?
**A3.** `run_tests_with_text` saves the original bytes, writes the stub, runs the tests in a `try`
and writes the original bytes back in the `finally`, which runs even on an exception or Ctrl+C;
then it re-reads the file and raises if the bytes differ. Only a hard kill can skip the
`finally`; then the checkout is dirty, and `verify_repo` refuses to start (it checks
`git status --porcelain` before) and prints the restore command. At the end of a repo it checks
again and fails loudly, so no task is ever built from a modified checkout.

**Q4.** Why are holes verified in the order of the sha256 of their task id rather than in file
order?
**A4.** B4 stops after `--max-per-repo` kept holes. In file order, that budget would be spent on
the first few files, so the tasks would come from a small corner of the repo. The sha256 order
spreads them over the whole repo like a shuffle, yet it is identical on every run and machine,
and adding a hole elsewhere does not reorder the others.

**Q5.** `cmd_run` appends a repo's tasks before its line in `extract_stats.jsonl`. What would go
wrong with the opposite order, and what does the chosen order require at start-up?
**A5.** With stats first, a run killed between the two writes would leave the repo marked done
with its tasks missing, and a resumed run would never produce them. With tasks first, the repo is
not marked done, so it is redone; its partial tasks are then duplicates, which is why `cmd_run`
first drops the tasks of every `(repo, strategy)` that has no stats line.
